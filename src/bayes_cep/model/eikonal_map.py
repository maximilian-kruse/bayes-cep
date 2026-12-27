r"""Eikonal activation-time forward map for fiber-orientation inference.

Classes:
    EikonalSolverSettings: Settings for the eikonax forward solver, derivator, and tensor field.
    EikonalParameterToSolutionMap: `ls_bayesian` `ParameterToSolutionMap` wrapping eikonax.
"""

from dataclasses import dataclass
from typing import override

import numpy as np
import pyvista as pv
import scipy.sparse as sp
from eikonax import corefunctions, derivator, linalg, loops, preprocessing, solver, tensorfield
from ls_bayesian.posterior import interfaces
from numpy.typing import NDArray

from bayes_cep.mesh.interpolation import InterpolationStrategy
from bayes_cep.mesh.topology import get_triangle_connectivity
from bayes_cep.model.fiber_tensor import FiberTensorSettings
from bayes_cep.model.parametrization import FiberParametrization


# ==================================================================================================
@dataclass(frozen=True)
class EikonalSolverSettings:
    """Settings for the eikonax forward solver, derivator, and anisotropic tensor field.

    There are no defaults: the reference values are in `runs.shared.reference`.

    Attributes:
        initial_site_inds (tuple[int, ...]): Vertex indices of the pacing/activation sites, at
            least one. Every site is an activation of its own, with its own activation-time field.
        longitudinal_velocity (float): Conduction velocity along the fiber direction.
        transversal_velocity (float): Conduction velocity transverse to the fiber direction.
        solver_tolerance (float): Convergence tolerance for the forward solve.
        max_num_iterations (int): Maximum number of solver iterations.
        max_value (float): Initial/ceiling value for the solution vector.
        use_soft_update (bool): Whether to use a soft minmax approximation for differentiability
            of the solver/derivator updates.
        softminmax_order (int): Order of the soft minmax approximation used for differentiability.
        softminmax_cutoff (float): Cutoff distance for the soft minmax approximation.
    """

    initial_site_inds: tuple[int, ...]
    longitudinal_velocity: float
    transversal_velocity: float
    solver_tolerance: float
    max_num_iterations: int
    max_value: float
    use_soft_update: bool
    softminmax_order: int
    softminmax_cutoff: float

    def __post_init__(self) -> None:
        """Check that there is a site to start from."""
        if not self.initial_site_inds:
            raise ValueError(f"At least one initial site is needed, got {self.initial_site_inds}.")


# For every initial site, the adjoint system and the parameter Jacobian of its solution
type SiteDerivatives = tuple[tuple[derivator.DerivativeSolver, sp.coo_array], ...]


# ==================================================================================================
class _DerivativeCache:
    """Caches the eikonax derivative structures (all sites) of the most recent parameter vectors.

    Repeated gradient evaluations at exactly the same parameter vector (e.g. a gradient requested
    twice by the caller, or Jacobian products of a Gauss-Newton product) reuse the adjoint system
    instead of assembling it again. A few entries are kept, least recently used first out, so a
    line search that evaluates gradients at trial points does not evict the structures of the
    iterate. The match is exact (`np.array_equal` on a private copy): a tolerance would let a nearby
    parameter vector, such as an MCMC proposal with a small step width, reuse the adjoint of
    another state, and storing the caller's array itself would let an in-place update of that
    array look like a hit.
    """

    CAPACITY = 3

    def __init__(self) -> None:
        self._entries: list[tuple[np.ndarray, SiteDerivatives]] = []  # most recently used last

    def get(self, parameter_vector: np.ndarray) -> SiteDerivatives | None:
        """Return the cached derivative structures if they belong to exactly `parameter_vector`."""
        for index, (cached_vector, site_derivatives) in enumerate(self._entries):
            if np.array_equal(parameter_vector, cached_vector):
                self._entries.append(self._entries.pop(index))
                return site_derivatives
        return None

    def set(self, parameter_vector: np.ndarray, site_derivatives: SiteDerivatives) -> None:
        """Cache the derivative structures for (a copy of) `parameter_vector`."""
        self._entries.append((np.array(parameter_vector, copy=True), site_derivatives))
        del self._entries[: -self.CAPACITY]


# ==================================================================================================
class EikonalParameterToSolutionMap(interfaces.ParameterToSolutionMap):
    r"""Eikonal activation-time forward map $u = F(m)$ for a per-vertex fiber parameter.

    With $K$ initial sites the same fiber field is activated $K$ times, independently. The solution
    stacks the activation-time fields site by site, $u = [u_1; \dots; u_K]$ with
    $u_k = F_k(m)$ per vertex, so it has $K V$ entries and vertex $i$ under site $k$ (both counted
    from zero) is entry $kV + i$. One site is the case $K = 1$.

    Wraps `eikonax`'s differentiable eikonal solver as an `ls_bayesian` `ParameterToSolutionMap`:
    the parameter $m$ holds `parametrization.num_components` values per mesh vertex (a fiber angle,
    or the doubled-angle vector), interpolated to per-simplex values and turned into an anisotropic
    conductivity tensor by the tensor field of the parametrization before each forward solve.
    Gradients are computed via eikonax's discrete adjoint, Jacobian-vector products via the
    matching forward triangular solve. Hessian-vector products of the map are not implemented (a
    Gauss-Newton Hessian only needs the two first-order products).
    """

    def __init__(
        self,
        pv_mesh: pv.UnstructuredGrid,
        basis_vectors: np.ndarray[tuple[int, int, int], np.dtype[np.float64]],
        settings: EikonalSolverSettings,
        interpolation_strategy: InterpolationStrategy,
        parametrization: FiberParametrization,
    ) -> None:
        r"""Build the eikonax solver/derivator and the vertex-to-simplex fiber tensor field.

        Args:
            pv_mesh (pv.UnstructuredGrid): Triangular surface mesh, vertex order matching the
                parameter vectors this map is called with.
            basis_vectors (np.ndarray): Local tangent-plane basis vectors per simplex, shape
                `(num_simplices, 3, 2)`; `basis_vectors[..., 0]`/`basis_vectors[..., 1]` are the
                two basis vectors a fiber angle is measured against.
            settings (EikonalSolverSettings): Forward solver and tensor field settings.
            interpolation_strategy (InterpolationStrategy): Strategy for interpolating the
                vertex-based parameter onto simplices.
            parametrization (FiberParametrization): What the parameter is; it supplies the tensor
                field and the number of components. The prior of the posterior must come from the
                same parametrization (`bayes_cep.model.builder.build_log_posterior` does this).
        """
        self._parametrization = parametrization
        self._num_vertices = pv_mesh.n_points
        vertices = pv_mesh.points
        # eikonax (jax, single precision) takes 32-bit indices; pyvista 0.49 gives 64-bit ones.
        simplices = get_triangle_connectivity(pv_mesh).astype(np.int32)
        vertex_to_simplex_matrix = interpolation_strategy.assemble_matrix(vertices, simplices)
        # The components are stacked, so every component is interpolated with the same matrix.
        self._vertex_to_simplex_matrix = sp.kron(
            sp.identity(parametrization.num_components), vertex_to_simplex_matrix, format="csr"
        )

        self._tensor_field = self._build_tensor_field(basis_vectors, settings, parametrization)
        # eikonax fixes the initial sites of a solver (and of its derivator) at construction
        mesh_data = preprocessing.MeshData(vertices, simplices)
        self._solvers = tuple(
            self._build_solver(mesh_data, settings, site) for site in settings.initial_site_inds
        )
        self._derivators = tuple(derivator.PartialDerivator(s) for s in self._solvers)
        self._cache = _DerivativeCache()

    @staticmethod
    def _build_tensor_field(
        basis_vectors: np.ndarray[tuple[int, int, int], np.dtype[np.float64]],
        settings: EikonalSolverSettings,
        parametrization: FiberParametrization,
    ) -> tensorfield.TensorField:
        """The per-simplex fiber tensor field with the same conduction velocities everywhere."""
        num_simplices = basis_vectors.shape[0]
        fiber_tensor_settings = FiberTensorSettings(
            basis_vectors_one=basis_vectors[..., 0],
            basis_vectors_two=basis_vectors[..., 1],
            longitudinal_velocities=settings.longitudinal_velocity * np.ones(num_simplices),
            transversal_velocities=settings.transversal_velocity * np.ones(num_simplices),
        )
        return parametrization.build_tensor_field(fiber_tensor_settings)

    @property
    def parametrization(self) -> FiberParametrization:
        """What the parameter vector of this map is."""
        return self._parametrization

    @staticmethod
    def _build_solver(
        mesh_data: preprocessing.MeshData, settings: EikonalSolverSettings, initial_site_ind: int
    ) -> solver.Solver:
        """The eikonax solver of one initial site with the configured update rule."""
        update_rule: corefunctions.AbstractUpdateRule = (
            corefunctions.SoftUpdateRule(
                order=settings.softminmax_order, cutoff=settings.softminmax_cutoff
            )
            if settings.use_soft_update
            else corefunctions.HardUpdateRule()
        )
        solver_data = solver.SolverData(
            loop=loops.JittedWhileLoop(
                max_num_iterations=settings.max_num_iterations, tolerance=settings.solver_tolerance
            ),
            max_value=settings.max_value,
            update_rule=update_rule,
        )
        return solver.Solver(
            mesh_data,
            solver_data,
            preprocessing.InitialSites(inds=(initial_site_ind,), values=(0,)),
        )

    @override
    def evaluate_forward(self, parameter_vector: NDArray[np.float64]) -> NDArray[np.float64]:
        """Solve the eikonal equation from every site for the activation times $u = F(m)$.

        Returns:
            np.ndarray: Shape `(num_sites * num_vertices,)`, site by site, float64.

        Raises:
            ValueError: If the parameter vector does not have `num_components * num_vertices`
                entries.
        """
        self._parametrization.check_parameter_vector(parameter_vector, self._num_vertices)
        tensor_field_instance = self._tensor_field.assemble_field(
            self._vertex_to_simplex_matrix @ parameter_vector
        )
        return np.concatenate(
            [
                np.asarray(site_solver.run(tensor_field_instance).values, dtype=np.float64)
                for site_solver in self._solvers
            ]
        )

    @override
    def evaluate_gradient(
        self,
        solution_vector: NDArray[np.float64],
        parameter_vector: NDArray[np.float64],
        adjoint_vector: NDArray[np.float64],
    ) -> NDArray[np.float64]:
        r"""Apply the transposed Jacobian $(\nabla_m F(m))^T v$ via eikonax's discrete adjoint."""
        site_derivatives = self._get_derivative_structures(solution_vector, parameter_vector)
        # One adjoint solve per site; the sites share the parameter, so their gradients add up
        gradient_on_cells = sum(
            derivative_solver.solve_backward(site_adjoint).T @ sparse_partial_parameter
            for (derivative_solver, sparse_partial_parameter), site_adjoint in zip(
                site_derivatives, np.split(adjoint_vector, len(self._solvers)), strict=True
            )
        )
        return gradient_on_cells @ self._vertex_to_simplex_matrix

    @override
    def evaluate_jacobian_vector_product(
        self,
        solution_vector: NDArray[np.float64],
        parameter_vector: NDArray[np.float64],
        direction_vector: NDArray[np.float64],
    ) -> NDArray[np.float64]:
        r"""Apply the Jacobian $\nabla_m F(m)\,\hat m = (I - G_u)^{-1} G_m S \hat m$.

        Here $S$ is the vertex-to-simplex matrix, $G_m$ the partial derivative of the eikonal
        update with respect to the vertex parameter and $G_u$ the one with respect to the solution.
        `DerivativeSolver` factorizes $\bar A = P (I - G_u)^T P^T$ (block triangular, $P$ the
        causal ordering permutation) for the adjoint solve. The forward solve uses
        $(I - G_u)^{-1} = P^T \bar A^{-T} P$ with the same factorization.
        Shares the cached derivative structures with `evaluate_gradient`.

        Args:
            solution_vector (np.ndarray): Solution $u = F(m)$, shape `(num_sites * num_vertices,)`.
            parameter_vector (np.ndarray): Parameter $m$, shape `(num_components * num_vertices,)`.
            direction_vector (np.ndarray): Direction $\hat m$, same shape.

        Returns:
            np.ndarray: Jacobian-vector product, shape `(num_sites * num_vertices,)`, float64.
        """
        site_derivatives = self._get_derivative_structures(solution_vector, parameter_vector)
        direction_on_cells = self._vertex_to_simplex_matrix @ direction_vector
        return np.concatenate(
            [
                np.asarray(
                    derivative_solver.solve_forward(sparse_partial_parameter @ direction_on_cells),
                    dtype=np.float64,
                )
                for derivative_solver, sparse_partial_parameter in site_derivatives
            ]
        )

    @override
    def evaluate_hessian_vector_product(
        self,
        solution_vector: NDArray[np.float64],
        parameter_vector: NDArray[np.float64],
        direction_vector: NDArray[np.float64],
        adjoint_vector: NDArray[np.float64],
        gradient_vector: NDArray[np.float64],
    ) -> NDArray[np.float64]:
        """Not implemented: second-order terms are not needed for MAP or a Gauss-Newton Hessian."""
        raise NotImplementedError(
            "EikonalParameterToSolutionMap does not support Hessian-vector products."
        )

    def _get_derivative_structures(
        self,
        solution_vector: NDArray[np.float64],
        parameter_vector: NDArray[np.float64],
    ) -> SiteDerivatives:
        """Build (or fetch cached) adjoint solvers and parameter Jacobians of all sites."""
        cached = self._cache.get(parameter_vector)
        if cached is not None:
            return cached
        parameter_vector_on_cells = self._vertex_to_simplex_matrix @ parameter_vector
        tensor_field_instance = self._tensor_field.assemble_field(parameter_vector_on_cells)
        tensor_partial_parameter = self._tensor_field.assemble_jacobian(parameter_vector_on_cells)
        site_derivatives = []
        for site_derivator, site_solution in zip(
            self._derivators, np.split(solution_vector, len(self._solvers)), strict=True
        ):
            output_partial_solution, output_partial_tensor = (
                site_derivator.compute_partial_derivatives(site_solution, tensor_field_instance)
            )
            output_partial_parameter = linalg.contract_derivative_tensors(
                output_partial_tensor, tensor_partial_parameter
            )
            sparse_partial_solution = linalg.convert_to_scipy_sparse(output_partial_solution)
            site_derivatives.append(
                (
                    derivator.DerivativeSolver(sparse_partial_solution),
                    linalg.convert_to_scipy_sparse(output_partial_parameter),
                )
            )
        self._cache.set(parameter_vector, tuple(site_derivatives))
        return tuple(site_derivatives)

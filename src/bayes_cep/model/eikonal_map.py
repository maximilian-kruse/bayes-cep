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

from bayes_cep.mesh.interpolation import InterpolationStrategy
from bayes_cep.mesh.topology import get_triangle_connectivity
from bayes_cep.model.fiber_tensor import FiberTensor, FiberTensorSettings


# ==================================================================================================
@dataclass(frozen=True)
class EikonalSolverSettings:
    """Settings for the eikonax forward solver, derivator, and anisotropic tensor field.

    There are no defaults: the reference values are in `single_runs.reference`.

    Attributes:
        initial_site_ind (int): Vertex index of the (single) pacing/activation site.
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

    initial_site_ind: int
    longitudinal_velocity: float
    transversal_velocity: float
    solver_tolerance: float
    max_num_iterations: int
    max_value: float
    use_soft_update: bool
    softminmax_order: int
    softminmax_cutoff: float


# ==================================================================================================
class _DerivativeCache:
    """Caches the eikonax derivative structures for the most recently used parameter vectors.

    Repeated gradient evaluations at exactly the same parameter vector (e.g. a gradient requested
    twice by the caller, or many Jacobian products of a Newton-CG solve) reuse the adjoint system
    instead of assembling it again. A few entries are kept, least recently used first out, so a
    line search that evaluates gradients at trial points does not evict the structures of the
    iterate. The match is exact (`np.array_equal` on a private copy): a tolerance would let a nearby
    parameter vector, such as an MCMC proposal with a small step width, reuse the adjoint of
    another state, and storing the caller's array itself would let an in-place update of that
    array look like a hit.
    """

    CAPACITY = 3

    def __init__(self) -> None:
        self._entries: list[
            tuple[np.ndarray, derivator.DerivativeSolver, sp.coo_array]
        ] = []  # most recently used last

    def get(
        self, parameter_vector: np.ndarray
    ) -> tuple[derivator.DerivativeSolver, sp.coo_array] | None:
        """Return the cached derivative structures if they belong to exactly `parameter_vector`."""
        for index, (cached_vector, derivative_solver, sparse_partial_parameter) in enumerate(
            self._entries
        ):
            if np.array_equal(parameter_vector, cached_vector):
                self._entries.append(self._entries.pop(index))
                return derivative_solver, sparse_partial_parameter
        return None

    def set(
        self,
        parameter_vector: np.ndarray,
        derivative_solver: derivator.DerivativeSolver,
        sparse_partial_parameter: sp.coo_array,
    ) -> None:
        """Cache the derivative structures for (a copy of) `parameter_vector`."""
        self._entries.append(
            (np.array(parameter_vector, copy=True), derivative_solver, sparse_partial_parameter)
        )
        del self._entries[: -self.CAPACITY]


# ==================================================================================================
class EikonalParameterToSolutionMap(interfaces.ParameterToSolutionMap):
    r"""Eikonal activation-time forward map $u = F(m)$ for a per-vertex fiber-angle parameter.

    Wraps `eikonax`'s differentiable eikonal solver as an `ls_bayesian` `ParameterToSolutionMap`:
    the parameter $m$ is a fiber-orientation angle per mesh vertex, interpolated to a per-simplex
    anisotropic conductivity tensor via `FiberTensor` before each forward solve. Gradients are
    computed via eikonax's discrete adjoint, Jacobian-vector products via the matching forward
    triangular solve. Hessian-vector products of the map are not implemented (a Gauss-Newton
    Hessian only needs the two first-order products).
    """

    # ----------------------------------------------------------------------------------------------
    def __init__(
        self,
        pv_mesh: pv.UnstructuredGrid,
        basis_vectors: np.ndarray[tuple[int, int, int], np.dtype[np.float64]],
        settings: EikonalSolverSettings,
        interpolation_strategy: InterpolationStrategy,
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
        """
        vertices = pv_mesh.points
        # eikonax (jax, single precision) takes 32-bit indices; pyvista 0.49 gives 64-bit ones.
        simplices = get_triangle_connectivity(pv_mesh).astype(np.int32)
        self._vertex_to_simplex_matrix = interpolation_strategy.assemble_matrix(vertices, simplices)
        self._used_vertex_mask = self._find_used_vertices(self._vertex_to_simplex_matrix)

        num_simplices = simplices.shape[0]
        fiber_tensor_settings = FiberTensorSettings(
            dimension=3,
            basis_vectors_one=basis_vectors[..., 0],
            basis_vectors_two=basis_vectors[..., 1],
            longitudinal_velocities=settings.longitudinal_velocity * np.ones(num_simplices),
            transversal_velocities=settings.transversal_velocity * np.ones(num_simplices),
        )
        self._tensor_field = tensorfield.TensorField(
            num_simplices=num_simplices,
            vector_to_simplices_map=tensorfield.LinearScalarMap(),
            simplex_tensor=FiberTensor(fiber_tensor_settings),
        )

        mesh_data = preprocessing.MeshData(vertices, simplices)
        initial_sites = preprocessing.InitialSites(inds=(settings.initial_site_ind,), values=(0,))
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
        self._solver = solver.Solver(mesh_data, solver_data, initial_sites)
        self._derivator = derivator.PartialDerivator(self._solver)
        self._cache = _DerivativeCache()

    # ----------------------------------------------------------------------------------------------
    @property
    def used_vertex_mask(self) -> np.ndarray[tuple[int], np.dtype[np.bool_]]:
        """Vertices that enter the forward model, shape `(num_vertices,)`; a copy.

        The data misfit does not depend on the others, they are determined by the prior alone.
        Statistics of an inference (errors, variances, effective sample sizes) are computed on
        these vertices only.
        """
        return self._used_vertex_mask.copy()

    # ----------------------------------------------------------------------------------------------
    @staticmethod
    def _find_used_vertices(
        vertex_to_simplex_matrix: sp.coo_array,
    ) -> np.ndarray[tuple[int], np.dtype[np.bool_]]:
        """Mark the vertices whose value enters at least one simplex.

        The forward model depends on a vertex parameter only through the per-simplex values
        $y = Mx$, so a vertex whose column of the interpolation matrix $M$ is zero never changes
        the data misfit. With the nearest-neighbor strategy these are the vertices that are nearest
        to the centroid of no triangle; with the linear strategy only vertices without a triangle.
        """
        return np.asarray(abs(vertex_to_simplex_matrix).sum(axis=0)).ravel() > 0.0

    # ----------------------------------------------------------------------------------------------
    @override
    def evaluate_forward(
        self, parameter_vector: np.ndarray[tuple[int], np.dtype[np.float64]]
    ) -> np.ndarray[tuple[int], np.dtype[np.float64]]:
        """Solve the eikonal equation for the activation-time field $u = F(m)$."""
        tensor_field_instance = self._tensor_field.assemble_field(
            self._vertex_to_simplex_matrix @ parameter_vector
        )
        solution = self._solver.run(tensor_field_instance)
        return np.asarray(solution.values, dtype=np.float64)

    # ----------------------------------------------------------------------------------------------
    @override
    def evaluate_gradient(
        self,
        solution_vector: np.ndarray[tuple[int], np.dtype[np.float64]],
        parameter_vector: np.ndarray[tuple[int], np.dtype[np.float64]],
        adjoint_vector: np.ndarray[tuple[int], np.dtype[np.float64]],
    ) -> np.ndarray[tuple[int], np.dtype[np.float64]]:
        r"""Apply the transposed Jacobian $(\nabla_m F(m))^T v$ via eikonax's discrete adjoint."""
        derivative_solver, sparse_partial_parameter = self._get_derivative_structures(
            solution_vector, parameter_vector
        )
        adjoint_solution = derivative_solver.solve_backward(adjoint_vector)
        return adjoint_solution.T @ sparse_partial_parameter @ self._vertex_to_simplex_matrix

    # ----------------------------------------------------------------------------------------------
    @override
    def evaluate_jacobian_vector_product(
        self,
        solution_vector: np.ndarray[tuple[int], np.dtype[np.float64]],
        parameter_vector: np.ndarray[tuple[int], np.dtype[np.float64]],
        direction_vector: np.ndarray[tuple[int], np.dtype[np.float64]],
    ) -> np.ndarray[tuple[int], np.dtype[np.float64]]:
        r"""Apply the Jacobian $\nabla_m F(m)\,\hat m = (I - G_u)^{-1} G_m S \hat m$.

        Here $S$ is the vertex-to-simplex matrix, $G_m$ the partial derivative of the eikonal
        update with respect to the vertex parameter and $G_u$ the one with respect to the solution.
        `DerivativeSolver` factorizes $\bar A = P (I - G_u)^T P^T$ (block triangular, $P$ the
        causal ordering permutation) for the adjoint solve. The forward solve uses
        $(I - G_u)^{-1} = P^T \bar A^{-T} P$ with the same factorization.
        Shares the cached derivative structures with `evaluate_gradient`.

        Args:
            solution_vector (np.ndarray): Solution $u = F(m)$, shape `(num_vertices,)`.
            parameter_vector (np.ndarray): Parameter $m$, shape `(num_vertices,)`.
            direction_vector (np.ndarray): Direction $\hat m$, shape `(num_vertices,)`.

        Returns:
            np.ndarray: Jacobian-vector product, shape `(num_vertices,)`, float64.
        """
        derivative_solver, sparse_partial_parameter = self._get_derivative_structures(
            solution_vector, parameter_vector
        )
        right_hand_side = sparse_partial_parameter @ (
            self._vertex_to_simplex_matrix @ direction_vector
        )
        return np.asarray(derivative_solver.solve_forward(right_hand_side), dtype=np.float64)

    # ----------------------------------------------------------------------------------------------
    @override
    def evaluate_hessian_vector_product(
        self,
        solution_vector: np.ndarray[tuple[int], np.dtype[np.float64]],
        parameter_vector: np.ndarray[tuple[int], np.dtype[np.float64]],
        direction_vector: np.ndarray[tuple[int], np.dtype[np.float64]],
        adjoint_vector: np.ndarray[tuple[int], np.dtype[np.float64]],
        gradient_vector: np.ndarray[tuple[int], np.dtype[np.float64]],
    ) -> np.ndarray[tuple[int], np.dtype[np.float64]]:
        """Not implemented: second-order terms are not needed for MAP or a Gauss-Newton Hessian."""
        raise NotImplementedError(
            "EikonalParameterToSolutionMap does not support Hessian-vector products."
        )

    # ----------------------------------------------------------------------------------------------
    def _get_derivative_structures(
        self,
        solution_vector: np.ndarray[tuple[int], np.dtype[np.float64]],
        parameter_vector: np.ndarray[tuple[int], np.dtype[np.float64]],
    ) -> tuple[derivator.DerivativeSolver, sp.coo_array]:
        """Build (or fetch cached) adjoint solver and parameter-Jacobian for `parameter_vector`."""
        cached = self._cache.get(parameter_vector)
        if cached is not None:
            return cached
        parameter_vector_on_cells = self._vertex_to_simplex_matrix @ parameter_vector
        tensor_field_instance = self._tensor_field.assemble_field(parameter_vector_on_cells)
        output_partial_solution, output_partial_tensor = (
            self._derivator.compute_partial_derivatives(solution_vector, tensor_field_instance)
        )
        tensor_partial_parameter = self._tensor_field.assemble_jacobian(parameter_vector_on_cells)
        output_partial_parameter = linalg.contract_derivative_tensors(
            output_partial_tensor, tensor_partial_parameter
        )
        sparse_partial_solution = linalg.convert_to_scipy_sparse(output_partial_solution)
        sparse_partial_parameter = linalg.convert_to_scipy_sparse(output_partial_parameter)
        derivative_solver = derivator.DerivativeSolver(sparse_partial_solution)
        self._cache.set(parameter_vector, derivative_solver, sparse_partial_parameter)
        return derivative_solver, sparse_partial_parameter

"""The wiring of the model: the pieces of the posterior agree with each other.

The eikonal solver, the derivator and the SPDE prior are tested in their own libraries. What is
tested here is how `bayes_cep` joins them: the interpolation from vertices to simplices, the
adjoint and the forward product of the map, the cache of the derivative structures and the
assembled `LogPosterior`. The forward map runs in single precision, so the finite-difference checks
use a step of `1e-2`, far above its resolution, and a relative tolerance of `1e-3`, which is the
truncation error of the central difference at that step.
"""

import jax.numpy as jnp
import numpy as np
import pytest
import pyvista as pv

from bayes_cep.mesh.interpolation import LinearInterpolationStrategy
from bayes_cep.mesh.io import create_dolfinx_mesh
from bayes_cep.model.builder import PosteriorSettings, build_log_posterior
from bayes_cep.model.eikonal_map import (
    EikonalParameterToSolutionMap,
    EikonalSolverSettings,
    _DerivativeCache,
)
from bayes_cep.model.fiber_tensor import FiberTensor, FiberTensorSettings
from bayes_cep.model.likelihood import LikelihoodSettings
from bayes_cep.model.prior import PriorParameters, build_fiber_angle_prior
from tests.helpers import build_flat_basis_vectors

FINITE_DIFFERENCE_STEP = 1e-2
FINITE_DIFFERENCE_RELATIVE_TOLERANCE = 1e-3
LONGITUDINAL_VELOCITY = 1.5
TRANSVERSAL_VELOCITY = 1.0


@pytest.fixture(scope="module")
def eikonal_settings() -> EikonalSolverSettings:
    return EikonalSolverSettings(
        initial_site_ind=12,
        longitudinal_velocity=LONGITUDINAL_VELOCITY,
        transversal_velocity=TRANSVERSAL_VELOCITY,
        solver_tolerance=1e-6,
        max_num_iterations=1000,
        max_value=1000.0,
        use_soft_update=True,
        softminmax_order=20,
        softminmax_cutoff=0.01,
    )


@pytest.fixture(scope="module")
def forward_map(
    square_mesh: pv.UnstructuredGrid, eikonal_settings: EikonalSolverSettings
) -> EikonalParameterToSolutionMap:
    return EikonalParameterToSolutionMap(
        square_mesh,
        build_flat_basis_vectors(square_mesh.n_cells),
        eikonal_settings,
        LinearInterpolationStrategy(),
    )


# ==================================================================================================
def _fiber_tensor(num_simplices: int) -> FiberTensor:
    basis = build_flat_basis_vectors(num_simplices)
    return FiberTensor(
        FiberTensorSettings(
            basis_vectors_one=basis[..., 0],
            basis_vectors_two=basis[..., 1],
            longitudinal_velocities=np.full(num_simplices, LONGITUDINAL_VELOCITY),
            transversal_velocities=np.full(num_simplices, TRANSVERSAL_VELOCITY),
        )
    )


def test_fiber_tensor_has_the_velocities_along_and_across_the_fiber() -> None:
    angle = 0.7
    tensor = np.asarray(_fiber_tensor(1).assemble(jnp.array(0), jnp.array([angle])))

    fiber = np.array([np.cos(angle), np.sin(angle), 0.0])
    across = np.array([-np.sin(angle), np.cos(angle), 0.0])
    np.testing.assert_allclose(fiber @ tensor @ fiber, 1 / LONGITUDINAL_VELOCITY**2, rtol=1e-5)
    np.testing.assert_allclose(across @ tensor @ across, 1 / TRANSVERSAL_VELOCITY**2, rtol=1e-5)
    np.testing.assert_allclose(fiber @ tensor @ across, 0.0, atol=1e-6)


def test_fiber_tensor_is_the_same_for_angles_a_half_turn_apart() -> None:
    tensor = _fiber_tensor(1)

    np.testing.assert_allclose(
        np.asarray(tensor.assemble(jnp.array(0), jnp.array([0.4 + np.pi]))),
        np.asarray(tensor.assemble(jnp.array(0), jnp.array([0.4]))),
        atol=1e-6,
    )


# ==================================================================================================
def test_cache_returns_the_structures_of_exactly_equal_parameters_only() -> None:
    cache = _DerivativeCache()
    parameters = np.array([0.1, 0.2])
    cache.set(parameters, "solver", "partial")  # type: ignore[arg-type]

    assert cache.get(parameters.copy()) == ("solver", "partial")
    assert cache.get(parameters + 1e-12) is None


def test_cache_does_not_see_an_in_place_change_of_the_stored_parameters() -> None:
    cache = _DerivativeCache()
    parameters = np.array([0.1, 0.2])
    cache.set(parameters, "solver", "partial")  # type: ignore[arg-type]
    parameters[0] = 0.5

    assert cache.get(parameters) is None


def test_cache_drops_the_least_recently_used_entry() -> None:
    cache = _DerivativeCache()
    vectors = [np.array([float(index)]) for index in range(_DerivativeCache.CAPACITY + 1)]
    for vector in vectors[: _DerivativeCache.CAPACITY]:
        cache.set(vector, "solver", "partial")  # type: ignore[arg-type]
    cache.get(vectors[0])  # the oldest entry becomes the newest
    cache.set(vectors[-1], "solver", "partial")  # type: ignore[arg-type]

    assert cache.get(vectors[0]) is not None
    assert cache.get(vectors[1]) is None


# ==================================================================================================
def test_forward_map_is_zero_at_the_pacing_site_and_increases_away_from_it(
    forward_map: EikonalParameterToSolutionMap, square_mesh: pv.UnstructuredGrid
) -> None:
    activation = forward_map.evaluate_forward(np.full(square_mesh.n_points, 0.5))

    assert activation[12] == 0.0
    assert activation.argmin() == 12
    assert (activation[np.arange(square_mesh.n_points) != 12] > 0.0).all()


def test_jacobian_vector_product_is_the_transpose_of_the_gradient(
    forward_map: EikonalParameterToSolutionMap,
    square_mesh: pv.UnstructuredGrid,
    rng: np.random.Generator,
) -> None:
    """The forward and the adjoint solve share one cached factorization."""
    parameter = rng.uniform(0.2, 1.0, square_mesh.n_points)
    solution = forward_map.evaluate_forward(parameter)
    direction, adjoint = rng.normal(size=(2, square_mesh.n_points))

    product = forward_map.evaluate_jacobian_vector_product(solution, parameter, direction)
    gradient = forward_map.evaluate_gradient(solution, parameter, adjoint)

    np.testing.assert_allclose(adjoint @ product, direction @ gradient, rtol=1e-5)


def test_gradient_of_the_forward_map_matches_finite_differences(
    forward_map: EikonalParameterToSolutionMap,
    square_mesh: pv.UnstructuredGrid,
    rng: np.random.Generator,
) -> None:
    parameter = rng.uniform(0.2, 1.0, square_mesh.n_points)
    solution = forward_map.evaluate_forward(parameter)
    direction, adjoint = rng.normal(size=(2, square_mesh.n_points))
    step = FINITE_DIFFERENCE_STEP

    gradient = forward_map.evaluate_gradient(solution, parameter, adjoint)

    finite_difference = (
        adjoint @ forward_map.evaluate_forward(parameter + step * direction)
        - adjoint @ forward_map.evaluate_forward(parameter - step * direction)
    ) / (2 * step)
    np.testing.assert_allclose(
        direction @ gradient, finite_difference, rtol=FINITE_DIFFERENCE_RELATIVE_TOLERANCE
    )


def test_hessian_vector_product_of_the_map_is_not_implemented(
    forward_map: EikonalParameterToSolutionMap,
) -> None:
    with pytest.raises(NotImplementedError):
        forward_map.evaluate_hessian_vector_product(*(np.zeros(25),) * 5)


# ==================================================================================================
@pytest.fixture(scope="module")
def log_posterior(square_mesh: pv.UnstructuredGrid, eikonal_settings: EikonalSolverSettings):
    num_vertices = square_mesh.n_points
    rng = np.random.default_rng(1)
    forward_map = EikonalParameterToSolutionMap(
        square_mesh,
        build_flat_basis_vectors(square_mesh.n_cells),
        eikonal_settings,
        LinearInterpolationStrategy(),
    )
    observed = np.arange(0, num_vertices, 2)
    data = forward_map.evaluate_forward(np.full(num_vertices, 0.8))[observed]
    settings = PosteriorSettings(
        mesh=square_mesh,
        basis_vectors=build_flat_basis_vectors(square_mesh.n_cells),
        prior_mean_vector=np.full(num_vertices, 0.5),
        prior_parameters=PriorParameters(kappa=1.0, tau=1.0, seed=0),
        eikonal_settings=eikonal_settings,
        likelihood_settings=LikelihoodSettings(
            observed_vertex_indices=observed,
            data_vector=data + 0.01 * rng.normal(size=observed.size),
            noise_variance=1e-2,
        ),
    )
    return build_log_posterior(settings, LinearInterpolationStrategy())


def test_prior_returns_its_mean_in_the_vertex_order_of_the_mesh(
    square_mesh: pv.UnstructuredGrid,
) -> None:
    mean = np.linspace(-0.5, 0.5, square_mesh.n_points)

    prior = build_fiber_angle_prior(
        create_dolfinx_mesh(square_mesh), mean, PriorParameters(1.0, 1.0, 0)
    )

    np.testing.assert_allclose(prior.mean_vector, mean)
    assert prior.evaluate_cost(mean) == 0.0


def test_posterior_cost_is_the_sum_of_the_likelihood_and_the_prior_cost(
    log_posterior, square_mesh: pv.UnstructuredGrid
) -> None:
    parameter = np.full(square_mesh.n_points, 0.6)

    np.testing.assert_allclose(
        log_posterior.evaluate_cost(parameter),
        log_posterior.evaluate_likelihood_cost(parameter)
        + log_posterior.evaluate_prior_cost(parameter),
    )


def test_posterior_gradient_matches_finite_differences(
    log_posterior, square_mesh: pv.UnstructuredGrid, rng: np.random.Generator
) -> None:
    parameter = rng.uniform(0.3, 0.9, square_mesh.n_points)
    direction = rng.normal(size=square_mesh.n_points)
    step = FINITE_DIFFERENCE_STEP

    gradient = log_posterior.evaluate_gradient(parameter)

    finite_difference = (
        log_posterior.evaluate_cost(parameter + step * direction)
        - log_posterior.evaluate_cost(parameter - step * direction)
    ) / (2 * step)
    np.testing.assert_allclose(
        direction @ gradient, finite_difference, rtol=FINITE_DIFFERENCE_RELATIVE_TOLERANCE
    )

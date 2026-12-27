"""The wiring of the model: the pieces of the posterior agree with each other.

The eikonal solver, the derivator and the SPDE prior are tested in their own libraries. What is
tested here is how `bayes_cep` joins them: the cache of the derivative structures,
the forward and the adjoint product of the map, and the assembled `LogPosterior`. The tests that
take the `parametrization` fixture run once for each parametrization. The forward map
runs in single precision, so the finite-difference checks use a step of `1e-2`, far above its
resolution, and a relative tolerance of `1e-3`, which is the truncation error of the central
difference at that step. The posterior check is only a wiring check of the sum of prior and
likelihood: the likelihood is a small part of its gradient, so the check of the adjoint itself is
the one on the forward map.
"""

from dataclasses import replace
from typing import Any

import numpy as np
import pytest
import pyvista as pv
from ls_bayesian.posterior.posterior import LogPosterior
from numpy.typing import NDArray

from bayes_cep.mesh.interpolation import LinearInterpolationStrategy
from bayes_cep.mesh.io import create_dolfinx_mesh
from bayes_cep.model.eikonal_map import (
    EikonalParameterToSolutionMap,
    EikonalSolverSettings,
    _DerivativeCache,
)
from bayes_cep.model.likelihood import LikelihoodSettings, build_activation_time_likelihood
from bayes_cep.model.parametrization import FiberParametrization
from bayes_cep.model.prior import PriorParameters, build_fiber_angle_prior
from tests.helpers import TWO_SITES, build_flat_basis_vectors, draw_smooth_parameter

FINITE_DIFFERENCE_STEP = 1e-2
FINITE_DIFFERENCE_RELATIVE_TOLERANCE = 1e-3
STAND_IN: Any = object()  # the cache stores whatever it is given; no solver is needed to test it


# ==================================================================================================
def test_cache_returns_the_structures_of_exactly_equal_parameters_only() -> None:
    cache = _DerivativeCache()
    parameters = np.array([0.1, 0.2])
    cache.set(parameters, STAND_IN)

    assert cache.get(parameters.copy()) is STAND_IN
    assert cache.get(parameters + 1e-12) is None


def test_cache_does_not_see_an_in_place_change_of_the_stored_parameters() -> None:
    cache = _DerivativeCache()
    parameters = np.array([0.1, 0.2])
    cache.set(parameters, STAND_IN)
    parameters[0] = 0.5

    assert cache.get(parameters) is None


def test_cache_drops_the_least_recently_used_entry() -> None:
    cache = _DerivativeCache()
    vectors = [np.array([float(index)]) for index in range(_DerivativeCache.CAPACITY + 1)]
    for vector in vectors[: _DerivativeCache.CAPACITY]:
        cache.set(vector, STAND_IN)
    cache.get(vectors[0])  # the oldest entry becomes the newest
    cache.set(vectors[-1], STAND_IN)

    assert cache.get(vectors[0]) is not None
    assert cache.get(vectors[1]) is None


# ==================================================================================================
def test_jacobian_vector_product_is_the_transpose_of_the_gradient(
    forward_map: EikonalParameterToSolutionMap,
    parametrization: FiberParametrization,
    square_mesh: pv.UnstructuredGrid,
    rng: np.random.Generator,
) -> None:
    """The forward and the adjoint solve share one cached factorization."""
    parameter = draw_smooth_parameter(parametrization, square_mesh.n_points, rng)
    solution = forward_map.evaluate_forward(parameter)
    direction = rng.normal(size=parameter.size)
    adjoint = rng.normal(size=square_mesh.n_points)

    product = forward_map.evaluate_jacobian_vector_product(solution, parameter, direction)
    gradient = forward_map.evaluate_gradient(solution, parameter, adjoint)

    np.testing.assert_allclose(adjoint @ product, direction @ gradient, rtol=1e-5)


def test_gradient_of_the_forward_map_matches_finite_differences(
    forward_map: EikonalParameterToSolutionMap,
    parametrization: FiberParametrization,
    square_mesh: pv.UnstructuredGrid,
    rng: np.random.Generator,
) -> None:
    parameter = draw_smooth_parameter(parametrization, square_mesh.n_points, rng)
    solution = forward_map.evaluate_forward(parameter)
    direction = rng.normal(size=parameter.size)
    adjoint = rng.normal(size=square_mesh.n_points)
    step = FINITE_DIFFERENCE_STEP

    gradient = forward_map.evaluate_gradient(solution, parameter, adjoint)

    finite_difference = (
        adjoint @ forward_map.evaluate_forward(parameter + step * direction)
        - adjoint @ forward_map.evaluate_forward(parameter - step * direction)
    ) / (2 * step)
    np.testing.assert_allclose(
        direction @ gradient, finite_difference, rtol=FINITE_DIFFERENCE_RELATIVE_TOLERANCE
    )


# ==================================================================================================
def test_prior_returns_its_mean_in_the_vertex_order_of_the_mesh(
    square_mesh: pv.UnstructuredGrid,
) -> None:
    mean = np.linspace(-0.5, 0.5, square_mesh.n_points)

    prior = build_fiber_angle_prior(
        create_dolfinx_mesh(square_mesh), mean, PriorParameters(1.0, 1.0, 0)
    )

    np.testing.assert_allclose(prior.mean_vector, mean)
    assert prior.evaluate_cost(mean) == 0.0


def test_posterior_gradient_matches_finite_differences(
    log_posterior: LogPosterior,
    parametrization: FiberParametrization,
    square_mesh: pv.UnstructuredGrid,
    rng: np.random.Generator,
) -> None:
    parameter = draw_smooth_parameter(parametrization, square_mesh.n_points, rng)
    direction = rng.normal(size=parameter.size)
    step = FINITE_DIFFERENCE_STEP

    gradient = log_posterior.evaluate_gradient(parameter)

    finite_difference = (
        log_posterior.evaluate_cost(parameter + step * direction)
        - log_posterior.evaluate_cost(parameter - step * direction)
    ) / (2 * step)
    np.testing.assert_allclose(
        direction @ gradient, finite_difference, rtol=FINITE_DIFFERENCE_RELATIVE_TOLERANCE
    )


# ==================================================================================================
def test_likelihood_is_zero_at_the_data_and_weights_the_residuals_by_the_noise_variance() -> None:
    """Observed vertices only: `J = 1/2 sum r^2 / sigma^2` over the residuals `r` at them."""
    settings = LikelihoodSettings(
        observed_site_indices=np.array([0, 0]),
        observed_vertex_indices=np.array([1, 3]),
        data_vector=np.array([2.0, 4.0]),
        noise_variance=0.25,
    )
    likelihood = build_activation_time_likelihood(settings, num_vertices=5, num_sites=1)
    solution = np.array([9.0, 2.0, 9.0, 4.0, 9.0])  # equal to the data where it is observed

    shifted = solution + np.array([5.0, 0.5, 5.0, -1.0, 5.0])

    assert likelihood.evaluate_cost(solution) == 0.0
    np.testing.assert_allclose(
        likelihood.evaluate_cost(shifted), 0.5 * (0.5**2 + (-1.0) ** 2) / 0.25, rtol=1e-12
    )


def test_likelihood_reads_each_observation_in_the_block_of_its_site() -> None:
    """Vertex `i` under site `k` is entry `k * V + i`; a vertex may be observed under every site."""
    settings = LikelihoodSettings(
        observed_site_indices=np.array([0, 1]),
        observed_vertex_indices=np.array([3, 3]),
        data_vector=np.array([2.0, 4.0]),
        noise_variance=0.25,
    )
    likelihood = build_activation_time_likelihood(settings, num_vertices=5, num_sites=2)
    solution = np.zeros(10)
    solution[[3, 8]] = [2.0, 4.0]

    assert likelihood.evaluate_cost(solution) == 0.0


@pytest.mark.parametrize(
    ("sites", "vertices", "data"),
    [
        ([0, 0], [1, 1], [2.0, 4.0]),  # the same observation twice
        ([0, 0], [1, 3], [2.0]),  # data of the wrong length
        ([0], [1, 3], [2.0, 4.0]),  # not one site per vertex
        ([0, 2], [1, 3], [2.0, 4.0]),  # no such site
        ([0, 0], [1, 5], [2.0, 4.0]),  # no such vertex, although entry 5 exists with two sites
    ],
)
def test_likelihood_rejects_inconsistent_observations(
    sites: list[int], vertices: list[int], data: list[float]
) -> None:
    settings = LikelihoodSettings(np.array(sites), np.array(vertices), np.array(data), 0.25)

    with pytest.raises(ValueError):
        build_activation_time_likelihood(settings, num_vertices=5, num_sites=2)


# ==================================================================================================
def test_every_site_block_is_the_solution_of_that_site_alone(
    square_mesh: pv.UnstructuredGrid,
    eikonal_settings: EikonalSolverSettings,
    parametrization: FiberParametrization,
    smooth_parameter: NDArray[np.float64],
) -> None:
    def solve(sites: tuple[int, ...]) -> NDArray[np.float64]:
        return EikonalParameterToSolutionMap(
            square_mesh,
            build_flat_basis_vectors(square_mesh.n_cells),
            replace(eikonal_settings, initial_site_inds=sites),
            LinearInterpolationStrategy(),
            parametrization,
        ).evaluate_forward(smooth_parameter)

    stacked = solve(TWO_SITES)

    np.testing.assert_array_equal(stacked, np.concatenate([solve((s,)) for s in TWO_SITES]))


def test_two_site_jacobian_products_are_transposes_of_each_other(
    two_site_forward_map: EikonalParameterToSolutionMap,
    smooth_parameter: NDArray[np.float64],
    rng: np.random.Generator,
) -> None:
    solution = two_site_forward_map.evaluate_forward(smooth_parameter)
    direction = rng.normal(size=smooth_parameter.shape)
    adjoint = rng.normal(size=solution.shape)

    product = two_site_forward_map.evaluate_jacobian_vector_product(
        solution, smooth_parameter, direction
    )
    gradient = two_site_forward_map.evaluate_gradient(solution, smooth_parameter, adjoint)

    np.testing.assert_allclose(adjoint @ product, gradient @ direction, rtol=1e-5)


def test_two_site_gradient_matches_finite_differences(
    two_site_forward_map: EikonalParameterToSolutionMap,
    smooth_parameter: NDArray[np.float64],
    rng: np.random.Generator,
) -> None:
    solution = two_site_forward_map.evaluate_forward(smooth_parameter)
    direction = rng.normal(size=smooth_parameter.shape)
    direction /= np.linalg.norm(direction)
    adjoint = rng.normal(size=solution.shape)

    gradient = two_site_forward_map.evaluate_gradient(solution, smooth_parameter, adjoint)
    step = 1e-2
    finite_difference = (
        adjoint @ two_site_forward_map.evaluate_forward(smooth_parameter + step * direction)
        - adjoint @ two_site_forward_map.evaluate_forward(smooth_parameter - step * direction)
    ) / (2 * step)

    np.testing.assert_allclose(
        direction @ gradient, finite_difference, rtol=FINITE_DIFFERENCE_RELATIVE_TOLERANCE
    )

"""The prior of the doubled-angle vector: two independent angle priors on one stacked vector.

The angle prior is the SPDE prior of `ls_bayesian` and is tested there. What is tested here is what
`bayes_cep` adds for the vector: the block structure (nothing mixes the two components), the seeds
of the components, how a stacked mean is split, and the length of the prior mean.
"""

from dataclasses import replace

import numpy as np
import pytest
import pyvista as pv

from bayes_cep.mesh.io import create_dolfinx_mesh
from bayes_cep.model.parametrization import DoubledAngleVectorParametrization
from bayes_cep.model.prior import (
    FiberVectorPrior,
    PriorParameters,
    build_fiber_angle_prior,
    compute_component_seeds,
)

PRIOR_PARAMETERS = PriorParameters(kappa=1.0, tau=1.0, seed=3)
DOUBLE_PRECISION_RELATIVE_TOLERANCE = 1e-10


# ==================================================================================================
@pytest.mark.parametrize("mean_length", [0.0, 0.4, 1.5])
def test_the_prior_mean_of_the_doubled_angle_vector_has_the_mean_length(
    mean_length: float,
) -> None:
    mean_angles = np.array([0.1, 0.5, -0.4])
    parametrization = DoubledAngleVectorParametrization(
        mean_length=mean_length, smoothing_length=0.1
    )

    mean_vector = parametrization.compute_prior_mean_vector(mean_angles)

    np.testing.assert_allclose(
        mean_vector,
        mean_length * np.concatenate([np.cos(2 * mean_angles), np.sin(2 * mean_angles)]),
        atol=1e-15,
    )


@pytest.mark.parametrize("mean_length", [-0.1, np.nan, np.inf])
def test_the_mean_length_must_be_finite_and_not_negative(mean_length: float) -> None:
    with pytest.raises(ValueError, match="mean_length"):
        DoubledAngleVectorParametrization(mean_length=mean_length, smoothing_length=0.1)


def test_the_two_components_of_the_doubled_angle_prior_are_independent_seeded_copies(
    square_mesh: pv.UnstructuredGrid,
) -> None:
    """The components have the two derived seeds: equal seeds would copy one into the other."""
    dolfinx_mesh = create_dolfinx_mesh(square_mesh)
    zeros = np.zeros(square_mesh.n_points)

    prior = DoubledAngleVectorParametrization(mean_length=0.0, smoothing_length=0.1).build_prior(
        dolfinx_mesh, np.zeros(2 * square_mesh.n_points), PRIOR_PARAMETERS
    )
    sample = prior.generate_sample()

    first_seed, second_seed = compute_component_seeds(PRIOR_PARAMETERS.seed)
    first = build_fiber_angle_prior(
        dolfinx_mesh, zeros, replace(PRIOR_PARAMETERS, seed=first_seed)
    ).generate_sample()
    second = build_fiber_angle_prior(
        dolfinx_mesh, zeros, replace(PRIOR_PARAMETERS, seed=second_seed)
    ).generate_sample()
    np.testing.assert_allclose(sample[: square_mesh.n_points], first)
    np.testing.assert_allclose(sample[square_mesh.n_points :], second)
    assert not np.allclose(first, second)


def test_the_seeds_of_different_priors_never_share_a_component() -> None:
    """With the seeds `s` and `s + 1` the replicate `s + 1` would repeat a component of `s`."""
    seeds = [compute_component_seeds(seed) for seed in range(50)]

    flat = [component for pair in seeds for component in pair]
    assert len(set(flat)) == len(flat)
    assert all(first != second for first, second in seeds)
    assert seeds == [compute_component_seeds(seed) for seed in range(50)]


def test_doubled_angle_prior_splits_a_mean_between_its_components(
    square_mesh: pv.UnstructuredGrid, rng: np.random.Generator
) -> None:
    mean = rng.normal(size=2 * square_mesh.n_points)

    prior = DoubledAngleVectorParametrization(mean_length=1.0, smoothing_length=0.1).build_prior(
        create_dolfinx_mesh(square_mesh), mean, PRIOR_PARAMETERS
    )

    np.testing.assert_allclose(prior.mean_vector, mean)


def test_prior_rejects_a_mean_of_the_wrong_size(square_mesh: pv.UnstructuredGrid) -> None:
    with pytest.raises(ValueError, match="stacked mean of two components"):
        DoubledAngleVectorParametrization(mean_length=1.0, smoothing_length=0.1).build_prior(
            create_dolfinx_mesh(square_mesh),
            np.zeros(2 * square_mesh.n_points + 1),
            PRIOR_PARAMETERS,
        )


@pytest.fixture(scope="module")
def vector_prior(square_mesh: pv.UnstructuredGrid) -> FiberVectorPrior:
    mean = np.random.default_rng(5).normal(size=2 * square_mesh.n_points)
    prior = DoubledAngleVectorParametrization(mean_length=1.0, smoothing_length=0.1).build_prior(
        create_dolfinx_mesh(square_mesh), mean, PRIOR_PARAMETERS
    )
    assert isinstance(prior, FiberVectorPrior)
    return prior


def test_vector_prior_cost_is_the_sum_of_the_component_costs(
    vector_prior: FiberVectorPrior, square_mesh: pv.UnstructuredGrid, rng: np.random.Generator
) -> None:
    n = square_mesh.n_points
    parameter = vector_prior.mean_vector + rng.normal(size=2 * n)
    first, second = vector_prior._first, vector_prior._second

    expected = first.evaluate_cost(parameter[:n]) + second.evaluate_cost(parameter[n:])

    np.testing.assert_allclose(
        vector_prior.evaluate_cost(parameter), expected, rtol=DOUBLE_PRECISION_RELATIVE_TOLERANCE
    )


def test_vector_prior_operators_do_not_mix_the_blocks(
    vector_prior: FiberVectorPrior, square_mesh: pv.UnstructuredGrid, rng: np.random.Generator
) -> None:
    n = square_mesh.n_points
    vector = np.concatenate([rng.normal(size=n), np.zeros(n)])  # only the first block

    for operator in (
        vector_prior.apply_precision_operator,
        vector_prior.apply_covariance_operator,
        vector_prior.evaluate_hessian_vector_product,
    ):
        np.testing.assert_array_equal(operator(vector)[n:], 0.0)


def test_vector_prior_gradient_is_the_precision_applied_to_the_deviation_from_the_mean(
    vector_prior: FiberVectorPrior, square_mesh: pv.UnstructuredGrid, rng: np.random.Generator
) -> None:
    parameter = vector_prior.mean_vector + rng.normal(size=2 * square_mesh.n_points)

    np.testing.assert_allclose(
        vector_prior.evaluate_gradient(parameter),
        vector_prior.apply_precision_operator(parameter - vector_prior.mean_vector),
        rtol=1e-8,
    )


def test_vector_prior_factorization_takes_and_returns_the_sizes_of_its_interfaces(
    vector_prior: FiberVectorPrior, square_mesh: pv.UnstructuredGrid, rng: np.random.Generator
) -> None:
    random_vector = rng.normal(size=vector_prior.random_vector_size)

    factorized = vector_prior.apply_covariance_factorization(random_vector)

    assert factorized.shape == (2 * square_mesh.n_points,)


def test_vector_prior_rejects_a_vector_of_the_wrong_size(vector_prior: FiberVectorPrior) -> None:
    with pytest.raises(ValueError, match="shape"):
        vector_prior.evaluate_cost(np.zeros(3))

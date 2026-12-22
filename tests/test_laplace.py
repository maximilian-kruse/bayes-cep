"""The Laplace approximation: the low-rank update of the prior covariance at the MAP estimate.

The eigensolver and the low-rank Gaussian are tested in `ls_bayesian`. What is tested here is how
`LaplaceBuilder` joins them: the Gauss-Newton products of the posterior and the prior operators go
into the eigenproblem, and the Gaussian is centered at the estimate. The tests run once for each
parametrization. The Gauss-Newton products come from the single-precision forward map, so the
consistency checks use a relative tolerance of `1e-3`.
"""

import numpy as np
import pytest
from ls_bayesian.lowrank.eigensolvers import (
    RandomizedDoublePassSettings,
    RandomizedDoublePassSolver,
)
from ls_bayesian.posterior.posterior import LogPosterior

from bayes_cep.laplace.builder import LaplaceApproximation, LaplaceBuilder, LaplaceSettings
from tests.helpers import (
    LAPLACE_NUM_EIGENVALUES,
    build_laplace_settings,
)

SINGLE_PRECISION_RELATIVE_TOLERANCE = 1e-3


# ==================================================================================================
@pytest.mark.parametrize(
    ("num_eigenvalues", "minimum_eigenvalue"), [(0, 1.0), (-2, 1.0), (3, -0.1)]
)
def test_settings_need_a_rank_and_a_non_negative_threshold(
    num_eigenvalues: int, minimum_eigenvalue: float
) -> None:
    solver = RandomizedDoublePassSolver(RandomizedDoublePassSettings(oversampling=5, seed=0))

    with pytest.raises(ValueError, match="num_eigenvalues|minimum_eigenvalue"):
        LaplaceSettings(solver, num_eigenvalues, minimum_eigenvalue)


def test_the_approximation_is_centered_at_the_estimate_and_has_the_rank_asked_for(
    laplace_approximation: LaplaceApproximation,
    smooth_parameter: np.ndarray,
) -> None:
    result, estimate = laplace_approximation, smooth_parameter

    np.testing.assert_array_equal(result.gaussian.mean, estimate)
    eigenvalues = result.eigenpairs.eigenvalues
    assert 1 <= eigenvalues.size <= LAPLACE_NUM_EIGENVALUES
    assert np.all(np.diff(eigenvalues) <= 0.0)
    assert np.all(eigenvalues > 1e-6)


def test_the_approximation_has_a_smaller_covariance_than_the_prior(
    laplace_approximation: LaplaceApproximation,
    smooth_parameter: np.ndarray,
    log_posterior: LogPosterior,
    rng: np.random.Generator,
) -> None:
    """The data only removes variance: `v . Gamma v <= v . C v`, the update is `- V D V^T`."""
    result = laplace_approximation
    prior = log_posterior.prior

    for direction in rng.normal(size=(5, prior.mean_vector.size)):
        posterior_variance = direction @ result.gaussian.apply_covariance_operator(direction)
        prior_variance = direction @ prior.apply_covariance_operator(direction)

        assert posterior_variance <= prior_variance * (1 + 1e-9)
    assert posterior_variance < prior_variance


def test_the_precision_of_the_approximation_inverts_its_covariance(
    laplace_approximation: LaplaceApproximation,
    smooth_parameter: np.ndarray,
    log_posterior: LogPosterior,
    rng: np.random.Generator,
) -> None:
    result = laplace_approximation
    vector = rng.normal(size=log_posterior.prior.mean_vector.size)

    covariance_applied = result.gaussian.apply_covariance_operator(vector)

    np.testing.assert_allclose(
        result.gaussian.apply_precision_operator(covariance_applied),
        vector,
        rtol=SINGLE_PRECISION_RELATIVE_TOLERANCE,
        atol=SINGLE_PRECISION_RELATIVE_TOLERANCE,
    )


def test_a_threshold_above_every_eigenvalue_is_an_error(
    log_posterior: LogPosterior, smooth_parameter: np.ndarray
) -> None:
    estimate = smooth_parameter

    with pytest.raises(ValueError, match="minimum_eigenvalue"):
        LaplaceBuilder(build_laplace_settings(minimum_eigenvalue=1e12), log_posterior).build(
            estimate
        )


def test_an_estimate_of_the_wrong_shape_is_an_error(log_posterior: LogPosterior) -> None:
    with pytest.raises(ValueError, match="MAP estimate has shape"):
        LaplaceBuilder(build_laplace_settings(), log_posterior).build(np.zeros(3))

"""The MCMC wiring: the measures of the posterior, the settings and the sampler builder.

The algorithms, the storage and the diagnostics' own mathematics are tested in `ls_bayesian`. What
is tested here is what `bayes_cep` adds: the likelihood potential as the target, the Laplace
approximation as a measure, the validation of the settings and what the builder assembles. No chain
is run. The tests run once for each parametrization.
"""

from collections.abc import Callable
from pathlib import Path

import numpy as np
import pytest
from ls_bayesian.mcmc.measures import GaussianMeasure
from ls_bayesian.posterior.posterior import LogPosterior

from bayes_cep.laplace.builder import LaplaceApproximation
from bayes_cep.mcmc.builder import (
    AlgorithmSettings,
    HmcSettings,
    MalaSettings,
    MCMCBuilder,
    PcnSettings,
)
from bayes_cep.mcmc.measures import LikelihoodTargetMeasure, LowRankGaussianMeasure

NUM_FIXED_OUTPUTS = 2  # the running acceptance rate and the mean of the state


# ==================================================================================================
def test_the_target_measure_is_the_likelihood_part_of_the_posterior(
    log_posterior: LogPosterior, smooth_parameter: np.ndarray
) -> None:
    """Not the prior: the prior is the reference measure, relative to which the target is."""
    state = smooth_parameter

    target = LikelihoodTargetMeasure(log_posterior)

    assert target.evaluate_potential(state) == log_posterior.evaluate_likelihood_cost(state)
    np.testing.assert_array_equal(
        target.evaluate_gradient(state), log_posterior.evaluate_likelihood_gradient(state)
    )


def test_the_gaussian_measure_of_an_approximation_is_the_approximation(
    laplace_approximation: LaplaceApproximation, rng: np.random.Generator
) -> None:
    gaussian = laplace_approximation.gaussian
    measure = LowRankGaussianMeasure(gaussian)
    vector = rng.normal(size=gaussian.mean.size)

    assert isinstance(measure, GaussianMeasure)
    np.testing.assert_array_equal(measure.mean, gaussian.mean)
    assert measure.random_vector_size == gaussian.random_vector_size
    np.testing.assert_array_equal(
        measure.apply_covariance_operator(vector), gaussian.apply_covariance_operator(vector)
    )
    np.testing.assert_array_equal(
        measure.apply_precision_operator(vector), gaussian.apply_precision_operator(vector)
    )
    assert measure.evaluate_negative_log_density(vector) == gaussian.evaluate_cost(vector)


# ==================================================================================================
@pytest.mark.parametrize(
    ("build", "message"),
    [
        (lambda: PcnSettings(step_width=1.0), "step_width"),
        (lambda: PcnSettings(step_width=0.0), "step_width"),
        (lambda: MalaSettings(step_width=0.0), "step_width"),
        (lambda: HmcSettings(step_width=-1.0, num_steps=3, jitter=0.1), "step_width"),
        (lambda: MalaSettings(step_width=0.1, tracked_components=(2, -1)), "tracked_components"),
    ],
)
def test_invalid_settings_are_rejected(build: Callable[[], object], message: str) -> None:
    with pytest.raises(ValueError, match=message):
        build()


# ==================================================================================================
def _build_settings(kind: str, tracked: tuple[int, ...]) -> AlgorithmSettings:
    return {
        "pcn": PcnSettings(step_width=0.1, tracked_components=tracked),
        "mala": MalaSettings(step_width=0.1, tracked_components=tracked),
        "hmc": HmcSettings(step_width=0.1, tracked_components=tracked, num_steps=3, jitter=0.1),
    }[kind]


@pytest.mark.parametrize("kind", ["pcn", "mala", "hmc"])
def test_the_builder_assembles_a_sampler_with_the_outputs_of_the_tracked_components(
    kind: str,
    log_posterior: LogPosterior,
    laplace_approximation: LaplaceApproximation,
    tmp_path: Path,
) -> None:
    """With the approximation as proposal or preconditioner, which every algorithm takes."""
    measure = LowRankGaussianMeasure(laplace_approximation.gaussian)

    built = MCMCBuilder(
        _build_settings(kind, tracked=(0, 3)), log_posterior, tmp_path, approximation=measure
    ).build()

    assert len(built.outputs) == NUM_FIXED_OUTPUTS + 2 * 2


def test_a_tracked_component_must_be_inside_the_parameter(
    log_posterior: LogPosterior, tmp_path: Path
) -> None:
    size = log_posterior.prior.mean_vector.size

    with pytest.raises(ValueError, match="out of range"):
        MCMCBuilder(_build_settings("pcn", tracked=(size,)), log_posterior, tmp_path).build()
    MCMCBuilder(_build_settings("pcn", tracked=(size - 1,)), log_posterior, tmp_path).build()

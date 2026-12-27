"""The axial wrappers of the chain diagnostics and the pooling of chains.

The estimators themselves (effective sample size, R-hat) are those of `ls_bayesian`; what is
tested is that the wrappers feed them the sine and cosine of the deviation about the pooled axial
mean, in blocks, and take the worse of the two, and that the pooling of chains is consistent.
"""

from collections.abc import Callable

import numpy as np
import pytest

from bayes_cep.mcmc.diagnostics import (
    ChainMoments,
    compute_axial_credible_interval,
    compute_axial_effective_sample_size,
    compute_axial_r_hat,
    pool_chain_moments,
)
from bayes_cep.statistics.axial_statistics import compute_axial_mean_and_std, wrap_axial_angles

NUM_SAMPLES = 400
NUM_VERTICES = 7


def _angle_chain(rng: np.random.Generator, mean: float = 0.3) -> np.ndarray:
    return mean + 0.1 * rng.normal(size=(NUM_SAMPLES, NUM_VERTICES))


def _moments_of(chain: np.ndarray) -> ChainMoments:
    mean, std = compute_axial_mean_and_std(chain)
    return ChainMoments(
        num_samples=chain.shape[0],
        axial_mean=mean,
        axial_variance=std**2,
        effective_sample_size=np.ones(chain.shape[1]),
    )


def test_effective_sample_size_does_not_see_the_branch(rng: np.random.Generator) -> None:
    chains = [_angle_chain(rng), _angle_chain(rng)]
    flipped = [c + np.pi * rng.integers(0, 2, size=c.shape) for c in chains]

    np.testing.assert_allclose(
        compute_axial_effective_sample_size(flipped),
        compute_axial_effective_sample_size(chains),
        rtol=1e-8,
    )


@pytest.mark.parametrize("diagnostic", [compute_axial_effective_sample_size, compute_axial_r_hat])
def test_diagnostics_do_not_depend_on_the_vertex_block_size(
    rng: np.random.Generator, diagnostic: Callable[..., np.ndarray]
) -> None:
    chains = [_angle_chain(rng), _angle_chain(rng, mean=0.4)]

    np.testing.assert_allclose(
        diagnostic(chains, burn_in=10, vertex_block_size=2),
        diagnostic(chains, burn_in=10, vertex_block_size=64),
    )


def test_r_hat_separates_agreeing_from_shifted_chains(rng: np.random.Generator) -> None:
    agreeing = compute_axial_r_hat([_angle_chain(rng), _angle_chain(rng)])
    shifted = compute_axial_r_hat([_angle_chain(rng), _angle_chain(rng, mean=0.6)])

    assert agreeing.max() < 1.05
    assert shifted.min() > 1.5


def test_r_hat_sees_chains_that_agree_in_the_sine_of_the_deviation(
    rng: np.random.Generator,
) -> None:
    # The pooled axial mean is zero, and the last two chains have the same sine of the doubled
    # deviation (30 and 60 degrees) and differ only in its cosine
    def chain(degrees: float) -> np.ndarray:
        return np.radians(degrees) + 0.01 * rng.normal(size=(NUM_SAMPLES, NUM_VERTICES))

    r_hat = compute_axial_r_hat([chain(-45.0), chain(-45.0), chain(30.0), chain(60.0)])
    only_the_alike = compute_axial_r_hat([chain(30.0), chain(60.0)])

    assert r_hat.min() > 1.5
    assert only_the_alike.min() > 1.5


def test_credible_interval_is_the_quantile_interval_of_the_thinned_samples(
    rng: np.random.Generator,
) -> None:
    chains = [_angle_chain(rng), _angle_chain(rng)]
    burn_in, thinning = 20, 3
    pooled_mean = np.full(NUM_VERTICES, 0.3)

    lower, upper = compute_axial_credible_interval(
        chains, burn_in, pooled_mean, thinning, level=0.9, block_size=37
    )

    kept = np.concatenate([c[burn_in::thinning] for c in chains])
    deviation = wrap_axial_angles(kept - pooled_mean).astype(np.float32)
    expected = np.quantile(deviation, [0.05, 0.95], axis=0)
    np.testing.assert_allclose(lower, pooled_mean + expected[0], atol=1e-6)
    np.testing.assert_allclose(upper, pooled_mean + expected[1], atol=1e-6)


def test_credible_interval_rejects_invalid_arguments(rng: np.random.Generator) -> None:
    with pytest.raises(ValueError, match="level"):
        compute_axial_credible_interval([_angle_chain(rng)], 0, np.zeros(NUM_VERTICES), 1, 1.5, 10)


def test_pooling_the_halves_of_a_chain_gives_the_moments_of_the_chain(
    rng: np.random.Generator,
) -> None:
    chain = _angle_chain(rng)
    first, second = chain[: NUM_SAMPLES // 2], chain[NUM_SAMPLES // 2 :]

    pooled = pool_chain_moments([_moments_of(first), _moments_of(second)])

    whole = _moments_of(chain)
    np.testing.assert_allclose(pooled.axial_mean, whole.axial_mean, atol=1e-12)
    np.testing.assert_allclose(pooled.axial_variance, whole.axial_variance, atol=1e-12)


def test_pooling_one_chain_returns_it_without_an_r_hat(rng: np.random.Generator) -> None:
    moments = _moments_of(_angle_chain(rng))

    pooled = pool_chain_moments([moments])

    np.testing.assert_allclose(pooled.axial_mean, moments.axial_mean, atol=1e-12)
    assert np.isnan(pooled.rhat_between_within).all()

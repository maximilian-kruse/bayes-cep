"""Coverage of the truth by a posterior standard deviation, on Gaussian errors of known width."""

import numpy as np
import pytest

from bayes_cep.statistics.axial_statistics import wrap_axial_angles
from bayes_cep.statistics.posterior_calibration import (
    compute_calibration_curve,
    compute_coverage,
    compute_standardized_axial_error,
)
from runs.shared.posterior_summary import PosteriorSummary, compute_calibration_metrics

NUM_VERTICES = 200_000
# The coverage of N vertices has the standard error sqrt(p (1 - p) / N) <= 0.0012 here; 0.01 is
# about eight of them, so that the seeded draw cannot fail it by chance.
COVERAGE_TOLERANCE = 0.01
GAUSSIAN_COVERAGE_AT_ONE_SIGMA = 0.6827
GAUSSIAN_COVERAGE_AT_TWO_SIGMA = 0.9545


def _gaussian_errors(rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
    """Errors of a calibrated posterior: standard deviations that vary, errors drawn from them."""
    std = rng.uniform(0.02, 0.2, size=NUM_VERTICES)
    return std * rng.normal(size=NUM_VERTICES), std


def test_a_calibrated_gaussian_posterior_has_the_gaussian_coverage(
    rng: np.random.Generator,
) -> None:
    error, std = _gaussian_errors(rng)

    coverage = compute_coverage(error, std)

    assert coverage[0] == pytest.approx(GAUSSIAN_COVERAGE_AT_ONE_SIGMA, abs=COVERAGE_TOLERANCE)
    assert coverage[1] == pytest.approx(GAUSSIAN_COVERAGE_AT_TWO_SIGMA, abs=COVERAGE_TOLERANCE)


def test_too_small_a_standard_deviation_lowers_the_coverage(rng: np.random.Generator) -> None:
    error, std = _gaussian_errors(rng)

    overconfident = compute_coverage(error, 0.5 * std)
    underconfident = compute_coverage(error, 2.0 * std)

    # At half the width, one sigma covers |Z| <= 0.5; at twice the width, |Z| <= 2
    assert overconfident[0] == pytest.approx(0.3829, abs=COVERAGE_TOLERANCE)
    assert underconfident[0] == pytest.approx(
        GAUSSIAN_COVERAGE_AT_TWO_SIGMA, abs=COVERAGE_TOLERANCE
    )


def test_the_calibration_curve_of_a_calibrated_posterior_is_the_diagonal(
    rng: np.random.Generator,
) -> None:
    error, std = _gaussian_errors(rng)
    levels = np.linspace(0.1, 0.9, 9)

    observed = compute_calibration_curve(error, std, levels)

    np.testing.assert_allclose(observed, levels, atol=COVERAGE_TOLERANCE)


def test_the_coverage_does_not_see_the_branch_of_the_error(rng: np.random.Generator) -> None:
    error = 0.1 * rng.normal(size=1000)
    std = np.full(1000, 0.1)

    np.testing.assert_array_equal(
        compute_coverage(wrap_axial_angles(error + np.pi), std), compute_coverage(error, std)
    )


def test_a_zero_standard_deviation_covers_only_a_zero_error() -> None:
    error = np.array([0.0, 0.1])
    std = np.zeros(2)

    np.testing.assert_array_equal(compute_coverage(error, std, (1.0,)), [0.5])
    np.testing.assert_array_equal(compute_standardized_axial_error(error, std), [0.0, np.inf])


def test_invalid_input_is_rejected() -> None:
    with pytest.raises(ValueError, match="same length"):
        compute_coverage(np.zeros(3), np.ones(4))
    with pytest.raises(ValueError, match="negative"):
        compute_coverage(np.zeros(3), -np.ones(3))
    with pytest.raises(ValueError, match="levels"):
        compute_calibration_curve(np.zeros(3), np.ones(3), np.array([1.0]))


def test_the_calibration_metrics_split_observed_and_unobserved_vertices() -> None:
    truth = np.zeros(4)
    summary = PosteriorSummary(
        axial_mean=np.array([0.0, 0.5, 0.0, 0.0]), axial_std=np.array([1.0, 1.0, 1.0, 1.0])
    )

    metrics = compute_calibration_metrics(summary, truth, np.array([0, 1]))

    # Errors 0, 0.5, 0, 0 against a standard deviation of 1: all covered, also over the
    # unobserved vertices 2 and 3
    assert metrics["coverage_1sigma"] == 1.0
    assert metrics["coverage_1sigma_unobserved"] == 1.0
    assert metrics["standardized_error_median"] == 0.0
    # An error of three standard deviations at an observed vertex is not covered by 2 sigma
    summary_off = PosteriorSummary(
        axial_mean=np.array([0.3, 0.0, 0.0, 0.0]), axial_std=np.full(4, 0.1)
    )
    off = compute_calibration_metrics(summary_off, truth, np.array([0, 1]))
    assert off["coverage_2sigma"] == 0.75
    assert off["coverage_2sigma_unobserved"] == 1.0

r"""Error metrics of an axial fiber-angle estimate against a reference field.

All metrics work on the signed axial difference $\Delta \in (-\pi/2, \pi/2]$ of two fields (see
`axial_statistics.compute_axial_data_diff`), so that a shift by $\pi$ is no error. Angular errors
are reported in degrees. The functions take the difference per simplex, the resolution of the
piecewise-constant fields the forward model works with.

Constants:
    ERROR_PERCENTILES: Percentiles of the absolute error that are reported.
    ERROR_THRESHOLDS_DEGREES: Thresholds of the fractions of simplices with a smaller error.
    RANDOM_ORIENTATION_MEAN_ERROR_DEGREES: Mean absolute error of a uniformly random orientation.

Functions:
    compute_absolute_axial_error_degrees: Absolute error in degrees, within its bounds.
    compute_axial_error_metrics: Scalar summary of the absolute axial error.
    compute_empirical_cdf: Sorted values and the fraction of values up to each of them.
    compute_skill_score: Improvement of an error over the error of a baseline.
"""

import numpy as np
from numpy.typing import NDArray

ERROR_PERCENTILES = (90, 95, 99)
ERROR_THRESHOLDS_DEGREES = (5, 10, 20)
# The mean absolute axial error of a fiber orientation drawn uniformly at random: the absolute axial
# difference of two independent uniform angles is uniform on [0, pi/2], with mean pi/4.
RANDOM_ORIENTATION_MEAN_ERROR_DEGREES = 45.0


def compute_absolute_axial_error_degrees(
    axial_difference: NDArray[np.floating],
) -> NDArray[np.float64]:
    """The absolute axial error in degrees, in `[0, 90]`.

    The axial difference is at most $\\pi/2$ in magnitude up to rounding, so the clipping only
    removes rounding (e.g. of a single-precision difference), which would otherwise leave a
    violin of the distribution beyond its bounds.

    Args:
        axial_difference (np.ndarray): Signed axial difference in radians, any shape.

    Returns:
        np.ndarray: The absolute error in degrees, same shape, float64.
    """
    return np.clip(np.degrees(np.abs(axial_difference.astype(np.float64))), 0.0, 90.0)


def compute_axial_error_metrics(
    axial_difference: NDArray[np.float64],
) -> dict[str, float]:
    r"""Summarize an axial difference field by scalar metrics, angles in degrees.

    The keys are `error_mean_deg`, `error_median_deg`, `error_p<q>_deg` for the percentiles in
    `ERROR_PERCENTILES`, `error_max_deg`, `fraction_below_<t>_deg` for the thresholds in
    `ERROR_THRESHOLDS_DEGREES`, and `axial_concentration`: the mean of $\cos(2\Delta)$, which is
    one for a perfect match and zero for random orientations. It is bounded, so that a few
    perpendicular simplices cannot dominate it.

    Args:
        axial_difference (np.ndarray): Signed axial difference in radians, shape
            `(num_simplices,)`.

    Returns:
        dict[str, float]: The metrics.
    """
    absolute_error_degrees = np.degrees(np.abs(axial_difference))
    metrics = {
        "error_mean_deg": float(absolute_error_degrees.mean()),
        "error_median_deg": float(np.median(absolute_error_degrees)),
    }
    for percentile in ERROR_PERCENTILES:
        metrics[f"error_p{percentile}_deg"] = float(
            np.percentile(absolute_error_degrees, percentile)
        )
    metrics["error_max_deg"] = float(absolute_error_degrees.max())
    for threshold in ERROR_THRESHOLDS_DEGREES:
        metrics[f"fraction_below_{threshold}_deg"] = float(
            np.mean(absolute_error_degrees < threshold)
        )
    metrics["axial_concentration"] = float(np.mean(np.cos(2.0 * axial_difference)))
    return metrics


def compute_skill_score(error: float, baseline_error: float) -> float:
    r"""Compute $1 - \text{error}/\text{baseline error}$: one for no error, zero for no gain.

    Args:
        error (float): Error of the estimate.
        baseline_error (float): Error of the baseline, e.g. of the prior mean.

    Returns:
        float: The skill score; negative if the estimate is worse than the baseline.

    Raises:
        ValueError: If `baseline_error` is not positive.
    """
    if baseline_error <= 0.0:
        raise ValueError(f"The baseline error must be positive, got {baseline_error}.")
    return 1.0 - error / baseline_error


def compute_empirical_cdf(
    values: NDArray[np.float64],
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """The empirical cumulative distribution function of a sample.

    For an error sample, the fraction at a given error is the share of simplices whose error is at
    most that value; a curve that rises early is better.

    Args:
        values (np.ndarray): Sample, shape `(num_values,)`.

    Returns:
        tuple[np.ndarray, np.ndarray]: The sorted values and, for each of them, the fraction of the
            sample that is at most that value (`1 / num_values` up to `1`), both of shape
            `(num_values,)`.
    """
    sorted_values = np.sort(values)
    fractions = np.arange(1, sorted_values.size + 1, dtype=np.float64) / sorted_values.size
    return sorted_values, fractions

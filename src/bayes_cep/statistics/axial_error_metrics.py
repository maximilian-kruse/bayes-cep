r"""Error metrics of an axial fiber-angle estimate against a reference field.

All metrics work on the signed axial difference $\Delta \in (-\pi/2, \pi/2]$ of two fields (see
`axial_statistics.compute_axial_data_diff`), so that a shift by $\pi$ is no error. Angular errors
are reported in degrees. The functions take the difference per simplex, the resolution of the
piecewise-constant fields the forward model works with.

Constants:
    ERROR_PERCENTILES: Percentiles of the absolute error that are reported.
    ERROR_THRESHOLDS_DEGREES: Thresholds of the fractions of simplices with a smaller error.

Functions:
    compute_axial_error_metrics: Scalar summary of the absolute axial error.
    compute_skill_score: Improvement of an error over the error of a baseline.
"""

import numpy as np

ERROR_PERCENTILES = (90, 95, 99)
ERROR_THRESHOLDS_DEGREES = (5, 10, 20)


# ==================================================================================================
def compute_axial_error_metrics(
    axial_difference: np.ndarray[tuple[int], np.dtype[np.float64]],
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


# --------------------------------------------------------------------------------------------------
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

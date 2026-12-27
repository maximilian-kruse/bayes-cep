r"""Calibration of a posterior standard deviation against a known truth.

A posterior with the axial mean $\hat\alpha_j$ and axial standard deviation $s_j$ per vertex is
calibrated if the truth is within $k\,s_j$ of the mean about as often as a Gaussian would have it:
68 % of the vertices for $k = 1$, 95 % for $k = 1.96$. The functions work on the signed axial
difference $e_j \in (-\pi/2, \pi/2]$ of the mean and the truth (see
`axial_statistics.compute_axial_data_diff`) and on the axial standard deviation, both in radians.
They are the same for the Laplace approximation and for MCMC, whose summaries have the same form.

The vertices of one field are strongly correlated, so a coverage is one realization of the
calibration, not many independent tests.

Constants:
    COVERAGE_MULTIPLES: The multiples $k$ of the standard deviation whose coverage is reported.

Functions:
    compute_standardized_axial_error: The error in units of the standard deviation.
    compute_coverage: Fraction of vertices whose error is within multiples of the standard
        deviation.
    compute_gaussian_interval_multiple: The multiple $k$ of a central Gaussian interval of a level.
    compute_calibration_curve: Observed coverage at nominal levels of a Gaussian.
    compute_binned_error_against_std: Mean and median absolute error in bins of the standard
        deviation.

Classes:
    BinnedErrorAgainstStd: The result of `compute_binned_error_against_std`.
"""

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray
from scipy.stats import norm

COVERAGE_MULTIPLES = (1.0, 2.0)
# Mean and median absolute error of a calibrated Gaussian, in units of its standard deviation; they
# hold for a standard deviation well below 45 degrees, where wrapping the angle does not matter
CALIBRATED_MEAN_ERROR_PER_STD = float(np.sqrt(2.0 / np.pi))
CALIBRATED_MEDIAN_ERROR_PER_STD = float(norm.ppf(0.75))


def _validate_error_and_std(
    axial_difference: NDArray[np.float64], axial_std: NDArray[np.float64]
) -> None:
    """Check that the error and the standard deviation are vectors of one length, std >= 0."""
    if axial_difference.shape != axial_std.shape or axial_difference.ndim != 1:
        raise ValueError(
            f"Got an error of shape {axial_difference.shape} and a standard deviation of shape "
            f"{axial_std.shape}; both must be vectors of the same length."
        )
    if axial_difference.size == 0:
        raise ValueError("Need at least one vertex.")
    if np.any(axial_std < 0):
        raise ValueError("The standard deviation must not be negative.")


def compute_standardized_axial_error(
    axial_difference: NDArray[np.float64], axial_std: NDArray[np.float64]
) -> NDArray[np.float64]:
    r"""The absolute error in units of the standard deviation, $|e_j| / s_j$.

    Args:
        axial_difference (np.ndarray): Signed axial difference of the posterior mean and the truth
            [rad], shape `(num_vertices,)`.
        axial_std (np.ndarray): Axial standard deviation [rad], same shape, not negative.

    Returns:
        np.ndarray: $|e_j| / s_j$; where $s_j = 0$, it is $0$ for a zero error and `inf` else.

    Raises:
        ValueError: If the shapes differ, there are no vertices or a standard deviation is negative.
    """
    _validate_error_and_std(axial_difference, axial_std)
    error = np.abs(axial_difference)
    standardized = np.full(error.shape, np.inf)
    np.divide(error, axial_std, out=standardized, where=axial_std > 0)
    standardized[(axial_std == 0) & (error == 0)] = 0.0
    return standardized


def compute_coverage(
    axial_difference: NDArray[np.float64],
    axial_std: NDArray[np.float64],
    multiples: tuple[float, ...] = COVERAGE_MULTIPLES,
) -> NDArray[np.float64]:
    r"""Fraction of the vertices with $|e_j| \le k\,s_j$ for each multiple $k$.

    Args:
        axial_difference (np.ndarray): Signed axial difference of the posterior mean and the truth
            [rad], shape `(num_vertices,)`.
        axial_std (np.ndarray): Axial standard deviation [rad], same shape, not negative.
        multiples (tuple[float, ...]): The multiples $k$, not negative. Defaults to
            `COVERAGE_MULTIPLES`.

    Returns:
        np.ndarray: The coverage of each multiple, shape `(len(multiples),)`. Below the Gaussian
            value (0.683 at 1, 0.954 at 2) the posterior is overconfident, above it underconfident.

    Raises:
        ValueError: If the shapes differ, there are no vertices, a standard deviation or a multiple
            is negative.
    """
    _validate_error_and_std(axial_difference, axial_std)
    if any(multiple < 0 for multiple in multiples):
        raise ValueError(f"The multiples must not be negative, got {multiples}.")
    error = np.abs(axial_difference)
    return np.array([np.mean(error <= multiple * axial_std) for multiple in multiples])


def compute_gaussian_interval_multiple(level: NDArray[np.float64]) -> NDArray[np.float64]:
    r"""The multiple $k$ with $P(|Z| \le k) = p$ for a standard Gaussian $Z$ and level $p$.

    Args:
        level (np.ndarray): The levels $p \in [0, 1)$.

    Returns:
        np.ndarray: The multiples $k$, same shape.

    Raises:
        ValueError: If a level is outside $[0, 1)$.
    """
    if np.any((level < 0) | (level >= 1)):
        raise ValueError("The levels must be in [0, 1).")
    return norm.ppf(0.5 * (1.0 + level))


def compute_calibration_curve(
    axial_difference: NDArray[np.float64],
    axial_std: NDArray[np.float64],
    nominal_levels: NDArray[np.float64],
) -> NDArray[np.float64]:
    """Observed coverage at the nominal levels of a Gaussian: the calibration curve.

    A calibrated posterior lies on the diagonal, an overconfident one below it.

    Args:
        axial_difference (np.ndarray): Signed axial difference of the posterior mean and the truth
            [rad], shape `(num_vertices,)`.
        axial_std (np.ndarray): Axial standard deviation [rad], same shape, not negative.
        nominal_levels (np.ndarray): The nominal levels in $[0, 1)$, shape `(num_levels,)`.

    Returns:
        np.ndarray: The observed coverage of each level, shape `(num_levels,)`.

    Raises:
        ValueError: If the shapes differ, there are no vertices, a standard deviation is negative or
            a level is outside $[0, 1)$.
    """
    multiples = compute_gaussian_interval_multiple(nominal_levels)
    return compute_coverage(axial_difference, axial_std, tuple(float(m) for m in multiples))


@dataclass(frozen=True)
class BinnedErrorAgainstStd:
    """The absolute axial error in bins of the posterior standard deviation.

    Attributes:
        std_mean (np.ndarray): Mean standard deviation of every bin [rad], shape `(num_bins,)`,
            increasing.
        error_mean (np.ndarray): Mean absolute axial error of every bin [rad], same shape.
        error_median (np.ndarray): Median absolute axial error of every bin [rad], same shape.
    """

    std_mean: NDArray[np.float64]
    error_mean: NDArray[np.float64]
    error_median: NDArray[np.float64]


def compute_binned_error_against_std(
    axial_difference: NDArray[np.float64], axial_std: NDArray[np.float64], num_bins: int
) -> BinnedErrorAgainstStd:
    """Mean and median absolute error in bins of the standard deviation.

    The bins hold (nearly) the same number of entries, so that every bin averages about as many
    simplices: the edges are quantiles of the standard deviation. A standard deviation that is
    informative gives an error that increases with it; a calibrated Gaussian posterior has a
    median error of $0.67\\,s$ and a mean error of $0.80\\,s$ in every bin.

    Args:
        axial_difference (np.ndarray): Signed axial difference of the posterior mean and the truth
            [rad], shape `(num_simplices,)`.
        axial_std (np.ndarray): Axial standard deviation [rad], same shape, not negative.
        num_bins (int): Number of bins, at least one and at most the number of entries.

    Returns:
        BinnedErrorAgainstStd: The statistics of the bins, in increasing order of the standard
            deviation.

    Raises:
        ValueError: If the shapes differ, there are no entries, a standard deviation is negative or
            `num_bins` is out of range.
    """
    _validate_error_and_std(axial_difference, axial_std)
    if not 1 <= num_bins <= axial_std.size:
        raise ValueError(f"num_bins must be in [1, {axial_std.size}], got {num_bins}.")
    order = np.argsort(axial_std, kind="stable")
    bins = np.array_split(order, num_bins)
    absolute_error = np.abs(axial_difference)
    return BinnedErrorAgainstStd(
        std_mean=np.array([axial_std[members].mean() for members in bins]),
        error_mean=np.array([absolute_error[members].mean() for members in bins]),
        error_median=np.array([np.median(absolute_error[members]) for members in bins]),
    )

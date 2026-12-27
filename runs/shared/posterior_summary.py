r"""The axial posterior mean and standard deviation of a set of samples, and their plots.

The Laplace run (samples of the approximation) and the MCMC run (the chain after the burn-in) both
summarize their samples this way. The summaries are fields on the simplices, the resolution of the
fields of the forward model: the parameter of a sample is interpolated to the simplices and read as
angles there (`compute_simplex_fiber_angles`).

Classes:
    PosteriorSummary: The axial mean and standard deviation per simplex.
    SimplexGroundTruth: The ground truth on the simplices, which the summaries are compared with.

Functions:
    compute_calibration_metrics: Coverage of the truth by the posterior standard deviation.
    plot_axial_posterior_summary: Plot the mean next to the ground truth and the standard deviation.
    plot_error_against_standard_deviation: Plot the binned error of the mean against the standard
        deviation.
"""

from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import ClassVar

import numpy as np
import pyvista as pv
from numpy.typing import NDArray

from bayes_cep.statistics.axial_statistics import compute_axial_data_diff
from bayes_cep.statistics.posterior_calibration import (
    CALIBRATED_MEAN_ERROR_PER_STD,
    CALIBRATED_MEDIAN_ERROR_PER_STD,
    COVERAGE_MULTIPLES,
    compute_binned_error_against_std,
    compute_coverage,
    compute_standardized_axial_error,
)
from bayes_cep.visualization import plot_labels
from bayes_cep.visualization.line_plots import Line, LinePanel
from bayes_cep.visualization.mesh_plots import FieldPanel, build_axial_angle_panel, plot_fields
from bayes_cep.visualization.panel_plots import plot_panels
from runs.shared.records import ArrayRecord

ERROR_AGAINST_STD_PLOT_FILE_NAME = "error_against_standard_deviation.pdf"
ERROR_AGAINST_STD_NUM_BINS = 25


@dataclass(frozen=True)
class PosteriorSummary(ArrayRecord):
    r"""The axial posterior mean and standard deviation of a set of samples.

    Attributes:
        axial_mean (np.ndarray): Axial (mod-$\pi$) mean angle [rad] per simplex in
            $(-\pi/2, \pi/2]$, shape `(num_simplices,)`: the angle of the mean of the doubled-angle
            unit vectors, halved.
        axial_std (np.ndarray): Axial standard deviation [rad] per simplex,
            $\tfrac{1}{2}\sqrt{-2\ln R}$ with $R$ the length of that mean resultant, shape
            `(num_simplices,)`; zero for a constant simplex.
    """

    FILE_NAMES: ClassVar[Mapping[str, str]] = {
        "axial_mean": "posterior_axial_mean.npy",
        "axial_std": "posterior_axial_std.npy",
    }

    axial_mean: NDArray[np.float64]
    axial_std: NDArray[np.float64]


@dataclass(frozen=True)
class SimplexGroundTruth(ArrayRecord):
    """The ground truth on the simplices, stored next to the summary that it is compared with.

    The ground-truth angles are interpolated to the simplices like an estimate (see
    `runs.shared.inference.compute_ground_truth_simplex_angles`), so the studies and the plots
    need neither the mesh nor the problem to compute errors.

    Attributes:
        angles (np.ndarray): Ground-truth angle [rad] per simplex, shape `(num_simplices,)`.
    """

    FILE_NAMES: ClassVar[Mapping[str, str]] = {"angles": "ground_truth_simplex_angles.npy"}

    angles: NDArray[np.float64]


def compute_calibration_metrics(
    summary: PosteriorSummary, ground_truth_simplex_angles: NDArray[np.float64]
) -> dict[str, float]:
    r"""Coverage of the truth by the posterior standard deviation, as the metrics of a run.

    The error is the axial difference of the posterior mean and the truth per simplex (see
    [`compute_coverage`][bayes_cep.statistics.posterior_calibration.compute_coverage]). The keys
    are `coverage_<k>sigma` for the multiples $k$ of `COVERAGE_MULTIPLES` and
    `standardized_error_median` (about 0.67 for a calibrated Gaussian posterior).

    Args:
        summary (PosteriorSummary): The axial posterior mean and standard deviation.
        ground_truth_simplex_angles (np.ndarray): Ground-truth angle [rad] per simplex.

    Returns:
        dict[str, float]: The metrics.
    """
    difference = compute_axial_data_diff(summary.axial_mean, ground_truth_simplex_angles)
    coverage = compute_coverage(difference, summary.axial_std)
    metrics = {
        f"coverage_{multiple:g}sigma": float(value)
        for multiple, value in zip(COVERAGE_MULTIPLES, coverage, strict=True)
    }
    metrics["standardized_error_median"] = float(
        np.median(compute_standardized_axial_error(difference, summary.axial_std))
    )
    return metrics


def plot_axial_posterior_summary(
    mesh: pv.UnstructuredGrid,
    ground_truth_simplex_angles: NDArray[np.float64],
    summary: PosteriorSummary,
    plots: Path,
    mean_title: str,
    mean_file_name: str,
    std_title: str,
    std_file_name: str,
) -> None:
    """Plot the axial mean next to the ground truth, and the axial standard deviation.

    Args:
        mesh (pv.UnstructuredGrid): The mesh, with one value per simplex in the fields.
        ground_truth_simplex_angles (np.ndarray): Ground-truth angle [rad] per simplex.
        summary (PosteriorSummary): The summary to plot.
        plots (Path): Directory the plots are written to.
        mean_title (str): Title of the panel of the mean.
        mean_file_name (str): File name of the plot of the mean and the ground truth.
        std_title (str): Title of the panel of the standard deviation.
        std_file_name (str): File name of the plot of the standard deviation.
    """
    mean_panels = [
        build_axial_angle_panel(mesh, ground_truth_simplex_angles, "Ground truth"),
        build_axial_angle_panel(mesh, summary.axial_mean, mean_title),
    ]
    plot_fields(mean_panels, plots / mean_file_name)
    std_panel = FieldPanel(
        mesh, np.degrees(summary.axial_std), std_title, "Axial standard deviation [deg]"
    )
    plot_fields([std_panel], plots / std_file_name)


def plot_error_against_standard_deviation(
    summary: PosteriorSummary, ground_truth_simplex_angles: NDArray[np.float64], path: Path
) -> None:
    """Plot the mean and median error of the posterior mean in bins of the standard deviation.

    The simplices are sorted by their standard deviation into `ERROR_AGAINST_STD_NUM_BINS` bins of
    equal size (logarithmic axes). An informative standard deviation gives curves that rise with the
    reference lines: the error grows in proportion to it. The lines are those of a calibrated
    Gaussian, mean error $0.80\\,s$ and median error $0.67\\,s$.

    Args:
        summary (PosteriorSummary): The summary, per simplex.
        ground_truth_simplex_angles (np.ndarray): Ground-truth angle [rad] per simplex.
        path (Path): The file the plot is written to.
    """
    binned = compute_binned_error_against_std(
        compute_axial_data_diff(summary.axial_mean, ground_truth_simplex_angles),
        summary.axial_std,
        ERROR_AGAINST_STD_NUM_BINS,
    )
    std_degrees = np.degrees(binned.std_mean)
    panel = LinePanel(
        [
            Line(std_degrees, np.degrees(binned.error_mean), "Mean error", "o-"),
            Line(std_degrees, np.degrees(binned.error_median), "Median error", "s-"),
            Line(
                std_degrees,
                CALIBRATED_MEAN_ERROR_PER_STD * std_degrees,
                "Calibrated mean error",
                "k--",
            ),
            Line(
                std_degrees,
                CALIBRATED_MEDIAN_ERROR_PER_STD * std_degrees,
                "Calibrated median error",
                "k:",
            ),
        ],
        title="Error of the posterior mean against the standard deviation",
        x_label=plot_labels.AXIAL_STANDARD_DEVIATION,
        y_label=plot_labels.ABSOLUTE_AXIAL_ERROR,
        log_x=True,
        log_y=True,
    )
    plot_panels([panel], path)

r"""The axial posterior mean and standard deviation of a set of samples, and their plots.

The Laplace run (samples of the approximation) and the MCMC run (the chain after the burn-in) both
summarize their samples this way.

Classes:
    PosteriorSummary: The axial mean and standard deviation per vertex.

Functions:
    compute_calibration_metrics: Coverage of the truth by the posterior standard deviation.
    plot_axial_posterior_summary: Plot the mean next to the ground truth and the standard deviation.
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
    COVERAGE_MULTIPLES,
    compute_coverage,
    compute_standardized_axial_error,
)
from bayes_cep.visualization.mesh_plots import FieldPanel, build_axial_angle_panel, plot_fields
from runs.shared.preprocessed_data import build_observed_mask
from runs.shared.records import ArrayRecord


@dataclass(frozen=True)
class PosteriorSummary(ArrayRecord):
    r"""The axial posterior mean and standard deviation of a set of samples.

    Attributes:
        axial_mean (np.ndarray): Axial (mod-$\pi$) mean angle [rad] per vertex in
            $(-\pi/2, \pi/2]$, shape `(num_vertices,)`: the angle of the mean of the doubled-angle
            unit vectors, halved.
        axial_std (np.ndarray): Axial standard deviation [rad] per vertex,
            $\tfrac{1}{2}\sqrt{-2\ln R}$ with $R$ the length of that mean resultant, shape
            `(num_vertices,)`; zero for a constant vertex.
    """

    FILE_NAMES: ClassVar[Mapping[str, str]] = {
        "axial_mean": "posterior_axial_mean.npy",
        "axial_std": "posterior_axial_std.npy",
    }

    axial_mean: NDArray[np.float64]
    axial_std: NDArray[np.float64]


def split_at_observed_vertices(
    values: NDArray[np.float64], observed_vertex_indices: NDArray[np.integer]
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """The values of a field at the observed and at the unobserved vertices.

    Args:
        values (np.ndarray): One value per vertex, shape `(num_vertices,)`.
        observed_vertex_indices (np.ndarray): The vertices with an observation.

    Returns:
        tuple[np.ndarray, np.ndarray]: The values at the observed and at the other vertices.
    """
    is_observed = build_observed_mask(values.shape[0], observed_vertex_indices)
    return values[is_observed], values[~is_observed]


def compute_calibration_metrics(
    summary: PosteriorSummary,
    ground_truth: NDArray[np.float64],
    observed_vertex_indices: NDArray[np.integer],
) -> dict[str, float]:
    r"""Coverage of the truth by the posterior standard deviation, as the metrics of a run.

    The error is the axial difference of the posterior mean and the truth per vertex (see
    [`compute_coverage`][bayes_cep.statistics.posterior_calibration.compute_coverage]). The keys
    are `coverage_<k>sigma` for the multiples $k$ of `COVERAGE_MULTIPLES` over all vertices,
    `coverage_<k>sigma_unobserved` over the vertices without an observation, and
    `standardized_error_median` (about 0.67 for a calibrated Gaussian posterior).

    Args:
        summary (PosteriorSummary): The axial posterior mean and standard deviation.
        ground_truth (np.ndarray): Ground-truth angle [rad] per vertex.
        observed_vertex_indices (np.ndarray): The vertices with an observation.

    Returns:
        dict[str, float]: The metrics.
    """
    difference = compute_axial_data_diff(summary.axial_mean, ground_truth)
    is_unobserved = ~build_observed_mask(difference.shape[0], observed_vertex_indices)
    metrics: dict[str, float] = {}
    for suffix, used in (("", slice(None)), ("_unobserved", is_unobserved)):
        coverage = compute_coverage(difference[used], summary.axial_std[used])
        for multiple, value in zip(COVERAGE_MULTIPLES, coverage, strict=True):
            metrics[f"coverage_{multiple:g}sigma{suffix}"] = float(value)
    metrics["standardized_error_median"] = float(
        np.median(compute_standardized_axial_error(difference, summary.axial_std))
    )
    return metrics


def plot_axial_posterior_summary(
    mesh: pv.UnstructuredGrid,
    ground_truth: NDArray[np.float64],
    summary: PosteriorSummary,
    plots: Path,
    mean_title: str,
    mean_file_name: str,
    std_title: str,
    std_file_name: str,
) -> None:
    """Plot the axial mean next to the ground truth, and the axial standard deviation.

    Args:
        mesh (pv.UnstructuredGrid): The mesh, with one value per vertex in the fields.
        ground_truth (np.ndarray): Ground-truth angle [rad] per vertex.
        summary (PosteriorSummary): The summary to plot.
        plots (Path): Directory the plots are written to.
        mean_title (str): Title of the panel of the mean.
        mean_file_name (str): File name of the plot of the mean and the ground truth.
        std_title (str): Title of the panel of the standard deviation.
        std_file_name (str): File name of the plot of the standard deviation.
    """
    mean_panels = [
        build_axial_angle_panel(mesh, ground_truth, "Ground truth"),
        build_axial_angle_panel(mesh, summary.axial_mean, mean_title),
    ]
    plot_fields(mean_panels, plots / mean_file_name)
    std_panel = FieldPanel(
        mesh, np.degrees(summary.axial_std), std_title, "Axial standard deviation [deg]"
    )
    plot_fields([std_panel], plots / std_file_name)

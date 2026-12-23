r"""Moment fit run: the prior parameters $\kappa$, $\tau$ that fit an observed fiber-angle field.

The run scores a grid of $(\kappa, \tau)$ by how far the statistics of prior samples on the mesh
are from those of the field (see `bayes_cep.prior_calibration.moment_fit`). It uses no activation
times and no ground truth, only the field, so it applies to a patient field as well. A study
sweeps the field of the patients; `scripts/moment_fit_study.py` pools their
loss surfaces.

Classes:
    MomentFitRunConfig: The mesh, the field, the grid and the settings of the statistics.
    MomentFitRun: The moment fit run.

Functions:
    build_loss_surface_panel: A loss surface over the grid with its minimum marked.
"""

import logging
from dataclasses import dataclass
from pathlib import Path
from typing import override

import numpy as np
from numpy.typing import NDArray
from pystuds import Metrics, Run, RunConfig, RunDirectory, StepReporter

from bayes_cep.mesh.interpolation import (
    LinearInterpolationStrategy,
    NearestNeighborInterpolationStrategy,
)
from bayes_cep.mesh.io import load_pyvista_mesh
from bayes_cep.mesh.topology import get_triangle_connectivity
from bayes_cep.model.parametrization import (
    AngleParametrization,
    DoubledAngleVectorParametrization,
)
from bayes_cep.prior_calibration.moment_fit import (
    MomentFitResult,
    MomentFitSettings,
    fit_prior_parameters,
)
from bayes_cep.visualization import plot_labels
from bayes_cep.visualization.heatmap_plots import HeatmapPanel, Marker
from bayes_cep.visualization.line_plots import Line, LinePanel
from bayes_cep.visualization.panel_plots import plot_panels

MOMENT_FIT_RESULT_FILE_NAME = "moment_fit_result.npz"
LOSS_SURFACE_PLOT_FILE_NAME = "loss_surface.pdf"
CORRELATION_FIT_PLOT_FILE_NAME = "correlation_fit.pdf"


@dataclass(frozen=True)
class MomentFitRunConfig(RunConfig):
    """The field to fit, the grid of the prior parameters and the statistics.

    There are no defaults: the reference values are in `runs.shared.reference`. Relative paths are
    relative to the project root.

    Attributes:
        mesh_path (Path): Triangular surface mesh (`.vtu`).
        angle_field_path (Path): The observed fiber angle [rad] per vertex (`.npy`), e.g. the
            smoothed field of a patient; it is interpolated onto the simplices.
        kappas (tuple[float, ...]): Values of $\\kappa$ of the grid.
        taus (tuple[float, ...]): Values of $\\tau$ of the grid.
        moment_fit (MomentFitSettings): The statistics and the simulation.
        interpolation (LinearInterpolationStrategy | NearestNeighborInterpolationStrategy):
            Interpolation of the vertex-based angle field onto simplices.
        parametrization (AngleParametrization | DoubledAngleVectorParametrization): The prior
            whose parameters are fitted; its samples are read as angles on the simplices, and of
            the doubled-angle vector's mean only the length enters (see `fit_prior_parameters`).
    """

    mesh_path: Path
    angle_field_path: Path
    kappas: tuple[float, ...]
    taus: tuple[float, ...]
    moment_fit: MomentFitSettings
    interpolation: LinearInterpolationStrategy | NearestNeighborInterpolationStrategy
    parametrization: AngleParametrization | DoubledAngleVectorParametrization


def build_loss_surface_panel(
    loss: NDArray[np.float64],
    kappas: NDArray[np.float64],
    taus: NDArray[np.float64],
    title: str,
    markers: tuple[Marker, ...] = (),
) -> HeatmapPanel:
    """A loss surface over $(\\tau, \\kappa)$ with its minimum and the line of constant product.

    A long dark valley instead of a point means that the data fix a combination of $\\kappa$ and
    $\\tau$ but not both.

    Args:
        loss (np.ndarray): Loss, shape `(num_kappas, num_taus)`.
        kappas (np.ndarray): Values of $\\kappa$ (rows).
        taus (np.ndarray): Values of $\\tau$ (columns).
        title (str): Title of the panel; the minimum is appended.
        markers (tuple[Marker, ...], optional): Further markers. Defaults to none.

    Returns:
        HeatmapPanel: The panel.
    """
    best_row, best_column = np.unravel_index(np.argmin(loss), loss.shape)
    best_kappa, best_tau = kappas[best_row], taus[best_column]
    kappa_line = np.geomspace(kappas.min(), kappas.max(), 200)
    return HeatmapPanel(
        loss,
        taus,
        kappas,
        title=f"{title}\nmin {loss[best_row, best_column]:.3g} at "
        f"{plot_labels.format_prior(best_kappa, best_tau)}",
        x_label=plot_labels.TAU,
        y_label=plot_labels.KAPPA,
        color_label=plot_labels.LOSS,
        log_axes=True,
        log_color=True,
        markers=[Marker(best_tau, best_kappa, "Minimum"), *markers],
        lines=[Line(best_tau * best_kappa / kappa_line, kappa_line, None, "r--")],
    )


class MomentFitRun(Run[MomentFitRunConfig]):
    """Score a grid of $(\\kappa, \\tau)$ against an observed fiber-angle field.

    Metrics: the best pair (`best_kappa`, `best_tau`, `best_kappa_tau_product`), its loss, and the
    concentration of the observed field.
    """

    config_type = MomentFitRunConfig
    outputs = {
        MOMENT_FIT_RESULT_FILE_NAME: "Loss and statistics on the parameter grid "
        "(a `MomentFitResult`)."
    }

    @override
    def input_files(self) -> list[Path]:
        return [
            self.project.resolve_path(path)
            for path in (self.config.mesh_path, self.config.angle_field_path)
        ]

    @override
    def report(self, directory: RunDirectory) -> None:
        directory.plots_path.mkdir(exist_ok=True)
        result = MomentFitResult.load(directory.results_path / MOMENT_FIT_RESULT_FILE_NAME)
        plot_panels(
            [build_loss_surface_panel(result.loss, result.kappas, result.taus, "Loss")],
            directory.plots_path / LOSS_SURFACE_PLOT_FILE_NAME,
        )
        edges = result.distance_bin_edges
        bins = np.arange(edges.size - 1, dtype=np.float64)
        row, column = np.unravel_index(np.argmin(result.loss), result.loss.shape)
        lines = [
            Line(
                bins,
                result.observed_correlation,
                f"Field, R {result.observed_concentration:.2f}",
                "ko-",
            ),
            Line(
                bins,
                result.correlation[row, column],
                f"Samples, R {result.concentration[row, column]:.2f}",
                "r^-",
            ),
        ]
        line_panel = LinePanel(
            lines,
            title=f"Best pair: {plot_labels.format_prior(result.kappas[row], result.taus[column])}",
            x_label="Distance, lower bin edge",
            y_label="Mean correlation",
            shaded_x_span=(self.config.moment_fit.num_fitted_bins - 0.5, bins[-1] + 0.5),
            x_tick_labels=[f"{edge:g}" for edge in edges[:-1]],
        )
        plot_panels([line_panel], directory.plots_path / CORRELATION_FIT_PLOT_FILE_NAME)

    @override
    def _execute(self, directory: RunDirectory, logger: logging.Logger) -> Metrics:
        config = self.config
        steps = StepReporter(logger)
        with steps.step("Loading the mesh and the angle field"):
            mesh = load_pyvista_mesh(self.project.resolve_path(config.mesh_path))
            vertex_angles = np.load(self.project.resolve_path(config.angle_field_path))
        if vertex_angles.shape != (mesh.n_points,):
            raise ValueError(
                f"The angle field has shape {vertex_angles.shape}, but the mesh has "
                f"{mesh.n_points} vertices."
            )
        logger.info(f"      grid of {len(config.kappas)} kappas and {len(config.taus)} taus")
        vertex_to_simplex = config.interpolation.assemble_matrix(
            mesh.points, get_triangle_connectivity(mesh)
        )
        with steps.step("Fitting the prior parameters"):
            result = fit_prior_parameters(
                mesh,
                vertex_to_simplex @ vertex_angles,
                config.kappas,
                config.taus,
                config.moment_fit,
                config.interpolation,
                config.parametrization,
            )
        result.save(directory.results_path / MOMENT_FIT_RESULT_FILE_NAME)
        best_kappa, best_tau = result.best_parameters()
        logger.info(f"      best pair: kappa {best_kappa:g}, tau {best_tau:g}")
        return {
            "best_kappa": best_kappa,
            "best_tau": best_tau,
            "best_kappa_tau_product": best_kappa * best_tau,
            "best_loss": float(result.loss.min()),
            "observed_concentration": float(result.observed_concentration),
        }

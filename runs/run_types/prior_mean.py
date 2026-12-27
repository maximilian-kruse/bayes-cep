r"""Prior mean run: the constant prior mean that fits synthetic observations best.

The fiber angle is $\pi$-periodic and the prior is real-valued, so the prior mean decides where the
seam of the branch window $(-\pi/2, \pi/2]$ lies relative to the angles of the field; a constant
offset costs the prior almost nothing. The best constant is the angle whose activation times fit
the observations best. The run makes the observations from a field as the preprocessing run does
(the eikonal forward solve, random vertices, Gaussian noise) and uses only them, never the ground
truth, for the choice. The file it writes is read by a preprocessing run as `prior_mean_path`.

Note:
    This run is for the angle parametrization only. The seam it places exists only for a
    real-valued angle. The doubled-angle vector has no branch, and the orientation of its prior mean
    is not a free offset: it biases the posterior toward that orientation, with a strength set by
    the `mean_length` of the parametrization. The observations are generated through the angle map,
    which is the same for every parametrization.

Classes:
    PriorMeanRunConfig: The field the observations are made from, and the candidates.
    PriorMeanCalibration: The constant prior mean and the candidates with their misfits.
    PriorMeanRun: The prior mean run.
"""

import logging
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import ClassVar, override

import numpy as np
from pystuds import Metrics, Run, RunConfig, RunDirectory, StepReporter

from bayes_cep.mesh.interpolation import (
    LinearInterpolationStrategy,
    NearestNeighborInterpolationStrategy,
)
from bayes_cep.mesh.io import load_pyvista_mesh
from bayes_cep.model.eikonal_map import EikonalParameterToSolutionMap, EikonalSolverSettings
from bayes_cep.model.parametrization import AngleParametrization
from bayes_cep.preprocessing.synthetic_observations import (
    ObservationSamplingSettings,
    generate_synthetic_observations,
)
from bayes_cep.visualization import plot_labels
from bayes_cep.visualization.line_plots import Line, LinePanel
from bayes_cep.visualization.panel_plots import plot_panels
from runs.shared.records import ArrayRecord, describe_array

MISFIT_PLOT_FILE_NAME = "candidate_misfits.pdf"


@dataclass(frozen=True)
class PriorMeanRunConfig(RunConfig):
    """The field the synthetic observations are made from, and the constants that are tried.

    This calibration is for the angle parametrization only (see the module docstring). There are no
    defaults: the reference values are in `runs.shared.reference`. Use the
    observation and eikonal settings of the preprocessing run that reads the result. Relative paths
    are relative to the project root.

    Attributes:
        mesh_path (Path): Triangular surface mesh (`.vtu`).
        basis_vectors_path (Path): Local tangent-plane basis vectors per simplex (`.npy`), shape
            `(num_simplices, 3, 2)`.
        ground_truth_path (Path): Fiber angle [rad] per vertex (`.npy`) that the observations are
            made from, e.g. the smoothed field of a patient.
        observations (ObservationSamplingSettings): Number of observations, noise variance and
            seed of the synthetic data.
        eikonal (EikonalSolverSettings): Forward-solver settings that generate the data.
        interpolation (LinearInterpolationStrategy | NearestNeighborInterpolationStrategy):
            Interpolation of the vertex-based angle field onto simplices.
        num_candidates (int): Number of equispaced constant angles over one period that are
            tried, at least 2.
    """

    mesh_path: Path
    basis_vectors_path: Path
    ground_truth_path: Path
    observations: ObservationSamplingSettings
    eikonal: EikonalSolverSettings
    interpolation: LinearInterpolationStrategy | NearestNeighborInterpolationStrategy
    num_candidates: int

    def __post_init__(self) -> None:
        if self.num_candidates < 2:
            raise ValueError(f"num_candidates must be at least 2, got {self.num_candidates}.")


@dataclass(frozen=True)
class PriorMeanCalibration(ArrayRecord):
    """The arrays a prior mean run writes.

    Attributes:
        prior_mean (np.ndarray): The best constant angle [rad] at every vertex, shape
            `(num_vertices,)`; the file a preprocessing run reads as `prior_mean_path`.
        candidate_angles (np.ndarray): The constant angles that were tried [rad], shape
            `(num_candidates,)`.
        candidate_misfits (np.ndarray): Squared misfit of the observations of each, same shape.
    """

    FILE_NAMES: ClassVar[Mapping[str, str]] = {
        "prior_mean": "prior_mean_constant.npy",
        "candidate_angles": "prior_mean_candidate_angles.npy",
        "candidate_misfits": "prior_mean_candidate_misfits.npy",
    }

    prior_mean: np.ndarray
    candidate_angles: np.ndarray
    candidate_misfits: np.ndarray


class PriorMeanRun(Run[PriorMeanRunConfig]):
    """Choose the constant prior mean whose activation times fit synthetic observations best.

    Metrics: the chosen angle (`constant_angle_rad`), its misfit and that of the zero prior mean,
    and, for comparison only, the axial mean of the field the observations were made from
    (`ground_truth_axial_mean_rad`), which the choice does not use.
    """

    config_type = PriorMeanRunConfig
    outputs = PriorMeanCalibration.describe_files(
        {
            "prior_mean": "The best constant prior mean [rad] per vertex.",
            "candidate_angles": "The constant angles that were tried [rad].",
            "candidate_misfits": "Squared misfit of the observations of every candidate.",
        }
    )

    @override
    def input_files(self) -> list[Path]:
        config = self.config
        return [
            self.project.resolve_path(path)
            for path in (config.mesh_path, config.basis_vectors_path, config.ground_truth_path)
        ]

    @override
    def report(self, directory: RunDirectory) -> None:
        directory.plots_path.mkdir(exist_ok=True)
        results = PriorMeanCalibration.load(directory.results_path)
        metrics = directory.read_metrics()
        angles_degrees = np.degrees(results.candidate_angles)
        best = int(np.argmin(results.candidate_misfits))
        lines = [
            Line(angles_degrees, results.candidate_misfits, "Candidates", "o-"),
            Line(angles_degrees[[best]], results.candidate_misfits[[best]], "Best", "r*"),
        ]
        line_panel = LinePanel(
            lines,
            x_label=plot_labels.CONSTANT_PRIOR_MEAN,
            y_label=plot_labels.SQUARED_MISFIT,
            log_y=True,
            vertical_lines={
                "zero prior mean": 0.0,
                "axial mean of the truth": float(
                    np.degrees(metrics["ground_truth_axial_mean_rad"])
                ),
            },
        )
        plot_panels(
            [line_panel],
            directory.plots_path / MISFIT_PLOT_FILE_NAME,
            panel_size=(7.0, 3.5),
        )

    @override
    def _execute(self, directory: RunDirectory, logger: logging.Logger) -> Metrics:
        config = self.config
        steps = StepReporter(logger)
        with steps.step("Loading the mesh, the basis vectors and the field"):
            mesh = load_pyvista_mesh(self.project.resolve_path(config.mesh_path))
            basis_vectors = np.load(self.project.resolve_path(config.basis_vectors_path))
            ground_truth = np.load(self.project.resolve_path(config.ground_truth_path))
        if ground_truth.shape != (mesh.n_points,):
            raise ValueError(
                f"The field has shape {ground_truth.shape}, but the mesh has "
                f"{mesh.n_points} vertices."
            )
        with steps.step("Generating synthetic observations"):
            forward_map = EikonalParameterToSolutionMap(
                mesh, basis_vectors, config.eikonal, config.interpolation, AngleParametrization()
            )
            observed_site_indices, observed_vertex_indices, observed_activation_times = (
                generate_synthetic_observations(
                    forward_map,
                    ground_truth,
                    config.observations,
                    len(config.eikonal.initial_site_inds),
                )
            )
        # Position of every observation in the stacked activation times of all sites
        observed_positions = observed_site_indices * mesh.n_points + observed_vertex_indices
        logger.info(f"      observed {observed_vertex_indices.size} of {mesh.n_points} vertices")

        def compute_misfit(angle: float) -> float:
            times = forward_map.evaluate_forward(np.full(mesh.n_points, angle))
            residual = times[observed_positions] - observed_activation_times
            return float(np.sum(residual**2))

        candidate_angles = np.linspace(-np.pi / 2, np.pi / 2, config.num_candidates, endpoint=False)
        with steps.step(f"Scoring {config.num_candidates} constant angles"):
            candidate_misfits = np.array([compute_misfit(angle) for angle in candidate_angles])
        best = int(np.argmin(candidate_misfits))
        prior_mean = np.full(mesh.n_points, candidate_angles[best])
        logger.info(
            f"      best constant: {np.degrees(candidate_angles[best]):.1f} deg, "
            f"misfit {candidate_misfits[best]:.4g}"
        )
        logger.info(f"      {describe_array('candidate misfits', candidate_misfits)}")

        PriorMeanCalibration(
            prior_mean=prior_mean,
            candidate_angles=candidate_angles,
            candidate_misfits=candidate_misfits,
        ).save(directory.results_path)
        return {
            "constant_angle_rad": float(candidate_angles[best]),
            "misfit_best": float(candidate_misfits[best]),
            "misfit_zero_mean": compute_misfit(0.0),
            # For comparison only: the choice does not know it
            "ground_truth_axial_mean_rad": float(
                0.5 * np.angle(np.mean(np.exp(2j * ground_truth)))
            ),
        }

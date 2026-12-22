r"""Laplace run: Gaussian approximation of the posterior at the MAP estimate.

The run reads the data of a preprocessing run (see
[`InferenceProblemConfig`][runs.shared.inference.InferenceProblemConfig]) and the vertex array of
a MAP run (only its output file is read) and approximates the posterior by a low-rank Gaussian
at that estimate (see [`LaplaceBuilder`][bayes_cep.laplace.builder.LaplaceBuilder]).

The summary is that of the MCMC run: the axial mean and standard deviation of the fiber angles read
from samples of the approximation on the simplices (by the parametrization of the problem, see
`compute_simplex_fiber_angles`). The diagonal of $\Gamma$ is not computed: the prior part of it is
only available as a probing estimate, which is too noisy for the small prior variance of this
problem.

Classes:
    LaplaceRunConfig: Which posterior to approximate, where, and with which eigensolver.
    LaplaceResults: The arrays a Laplace run writes.
    LaplaceRun: The Laplace run.
"""

import logging
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import ClassVar, override

import numpy as np
from pystuds.config import RunConfig
from pystuds.directories import RunDirectory
from pystuds.run import Metrics, Run, StepReporter

from bayes_cep.mesh.io import load_pyvista_mesh
from bayes_cep.model.parametrization import compute_simplex_fiber_angles
from bayes_cep.statistics.axial_statistics import compute_axial_mean_and_std
from bayes_cep.visualization import plot_labels
from bayes_cep.visualization.line_plots import Line, LinePanel
from bayes_cep.visualization.panel_plots import plot_panels
from runs.shared.inference import InferenceProblemConfig, assemble_posterior
from runs.shared.laplace_eigenpairs import (
    EIGENVALUES_FILE_NAME,
    EIGENVECTORS_FILE_NAME,
    LaplaceEigenproblemSettings,
)
from runs.shared.posterior_summary import (
    ERROR_AGAINST_STD_PLOT_FILE_NAME,
    PosteriorSummary,
    SimplexGroundTruth,
    compute_calibration_metrics,
    plot_axial_posterior_summary,
    plot_error_against_standard_deviation,
)
from runs.shared.preprocessed_data import PreprocessedData
from runs.shared.records import ArrayRecord, describe_array

MEAN_PLOT_FILE_NAME = "truth_vs_laplace_mean.pdf"
AXIAL_STANDARD_DEVIATION_PLOT_FILE_NAME = "axial_standard_deviation.pdf"
SPECTRUM_PLOT_FILE_NAME = "eigenvalue_spectrum.pdf"


# ==================================================================================================
@dataclass(frozen=True)
class LaplaceRunConfig(RunConfig):
    """Which posterior to approximate, where, and with which eigensolver.

    Attributes:
        problem (InferenceProblemConfig): The data and the model of the posterior.
        map_estimate_path (Path): `.npy` file with the MAP estimate, a parameter vector of the
            parametrization of the problem, e.g. the `map_estimate.npy` of a MAP run; a relative
            path is relative to the project root. The approximation is centered there and the
            Hessian evaluated there.
        laplace (LaplaceEigenproblemSettings): Eigensolver and rank of the approximation.
        num_samples (int): Number of samples of the approximation for the axial summary.
        sample_seed (int): Seed of the generator of these samples.
    """

    problem: InferenceProblemConfig
    map_estimate_path: Path
    laplace: LaplaceEigenproblemSettings
    num_samples: int
    sample_seed: int

    def __post_init__(self) -> None:
        if self.num_samples < 2:
            raise ValueError(f"num_samples must be at least 2, got {self.num_samples}.")


# ==================================================================================================
@dataclass(frozen=True)
class LaplaceResults(ArrayRecord):
    r"""The arrays a Laplace run writes.

    Attributes:
        eigenvalues (np.ndarray): Retained eigenvalues $\lambda_i$ of $Hv = \lambda\Gamma_0^{-1}v$
            in descending order, shape `(rank,)`.
        eigenvectors (np.ndarray): The $\Gamma_0^{-1}$-orthonormal eigenvectors, shape
            `(num_parameters, rank)`.
    """

    FILE_NAMES: ClassVar[Mapping[str, str]] = {
        "eigenvalues": EIGENVALUES_FILE_NAME,
        "eigenvectors": EIGENVECTORS_FILE_NAME,
    }

    eigenvalues: np.ndarray
    eigenvectors: np.ndarray


# ==================================================================================================
class LaplaceRun(Run[LaplaceRunConfig]):
    """Approximate the posterior of the preprocessed data by a low-rank Gaussian at the MAP."""

    config_type = LaplaceRunConfig
    outputs = {
        **LaplaceResults.describe_files(
            {
                "eigenvalues": "Retained eigenvalues of the misfit Hessian relative to the prior "
                "precision, descending.",
                "eigenvectors": "Their prior-precision-orthonormal eigenvectors, one column each.",
            }
        ),
        **PosteriorSummary.describe_files(
            {
                "axial_mean": "Axial mean fiber angle [rad] of the samples of the approximation, "
                "per simplex.",
                "axial_std": "Axial standard deviation [rad] of these samples, per simplex.",
            }
        ),
        **SimplexGroundTruth.describe_files(
            {"angles": "The ground-truth fiber angle [rad] per simplex, as an estimate is read."}
        ),
    }

    @override
    def input_files(self) -> list[Path]:
        problem = self.config.problem
        return [
            self.project.resolve_path(problem.mesh_path),
            self.project.resolve_path(problem.basis_vectors_path),
            *(
                self.project.resolve_path(problem.data_dir) / name
                for name in PreprocessedData.FILE_NAMES.values()
            ),
            self.project.resolve_path(self.config.map_estimate_path),
        ]

    @override
    def report(self, directory: RunDirectory) -> None:
        problem = self.config.problem
        plots = directory.plots_path
        plots.mkdir(exist_ok=True)
        results = LaplaceResults.load(directory.results_path)
        mesh = load_pyvista_mesh(self.project.resolve_path(problem.mesh_path))

        summary = PosteriorSummary.load(directory.results_path)
        plot_axial_posterior_summary(
            mesh,
            SimplexGroundTruth.load(directory.results_path).angles,
            summary,
            plots,
            mean_title="Laplace mean (samples)",
            mean_file_name=MEAN_PLOT_FILE_NAME,
            std_title="Axial standard deviation of the samples",
            std_file_name=AXIAL_STANDARD_DEVIATION_PLOT_FILE_NAME,
        )
        plot_error_against_standard_deviation(
            summary,
            SimplexGroundTruth.load(directory.results_path).angles,
            plots / ERROR_AGAINST_STD_PLOT_FILE_NAME,
        )
        lines = [
            Line(
                np.arange(1, results.eigenvalues.size + 1.0, dtype=np.float64),
                results.eigenvalues,
                None,
                ".-",
            )
        ]
        line_panel = LinePanel(
            lines,
            title="Eigenvalues of the misfit Hessian relative to the prior precision",
            x_label=plot_labels.INDEX,
            y_label=plot_labels.EIGENVALUE,
            log_y=True,
            horizontal_lines={"": 1.0},
        )
        plot_panels([line_panel], plots / SPECTRUM_PLOT_FILE_NAME)

    @override
    def _execute(self, directory: RunDirectory, logger: logging.Logger) -> Metrics:
        config = self.config
        steps = StepReporter(logger)
        assembled = assemble_posterior(config.problem, self.project, steps, logger)
        map_estimate = np.load(self.project.resolve_path(config.map_estimate_path))
        logger.info(f"      {describe_array('MAP estimate', map_estimate)}")

        approximation, approximation_seconds = config.laplace.compute_approximation(
            assembled.log_posterior, map_estimate, steps, logger
        )
        eigenpairs = approximation.eigenpairs

        with steps.step(f"Drawing {config.num_samples} samples"):
            generator = np.random.default_rng(config.sample_seed)
            samples = np.stack(
                [
                    approximation.gaussian.generate_sample(generator)
                    for _ in range(config.num_samples)
                ]
            )
            angles = compute_simplex_fiber_angles(
                samples, config.problem.parametrization, assembled.vertex_to_simplex_matrix
            )
            axial_mean, axial_std = compute_axial_mean_and_std(angles)
        axial_std_degrees = np.degrees(axial_std)
        logger.info(f"      {describe_array('axial std [deg]', axial_std_degrees)}")

        LaplaceResults(
            eigenvalues=eigenpairs.eigenvalues,
            eigenvectors=eigenpairs.eigenvectors,
        ).save(directory.results_path)
        summary = PosteriorSummary(axial_mean=axial_mean, axial_std=axial_std)
        summary.save(directory.results_path)
        SimplexGroundTruth(assembled.ground_truth_simplex_angles).save(directory.results_path)
        calibration_metrics = compute_calibration_metrics(
            summary, assembled.ground_truth_simplex_angles
        )
        logger.info(f"      calibration: {calibration_metrics}")
        return {
            **calibration_metrics,
            "num_eigenpairs": int(eigenpairs.eigenvalues.size),
            "eigenvalue_max": float(eigenpairs.eigenvalues[0]),
            "eigenvalue_min": float(eigenpairs.eigenvalues[-1]),
            "log_determinant_ratio": approximation.gaussian.compute_log_determinant_ratio(),
            "seconds_approximation": approximation_seconds,
            "axial_std_mean_deg": float(np.mean(axial_std_degrees)),
            "axial_std_max_deg": float(np.max(axial_std_degrees)),
        }

r"""Laplace run: Gaussian approximation of the posterior at the MAP estimate.

The run reads the data of a preprocessing run (see
[`InferenceProblemConfig`][runs.shared.inference.InferenceProblemConfig]) and the vertex array of
a MAP run (only its output file is read) and approximates the posterior by a low-rank Gaussian
at that estimate (see [`LaplaceBuilder`][bayes_cep.laplace.builder.LaplaceBuilder]).

The summary is comparable to the one of the MCMC run: the axial mean and standard deviation of
samples of the approximation, and the standard deviation of the unwrapped angle over the same
samples. The diagonal of $\Gamma$ is not computed: the prior part of it is only available as a
probing estimate, which is too noisy for the small prior variance of this problem.

Classes:
    LaplaceRunConfig: Which posterior to approximate, where, and with which eigensolver.
    LaplaceResults: The arrays a Laplace run writes.
    LaplaceRun: The Laplace run.
"""

import logging
import time
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import ClassVar, override

import numpy as np
from ls_bayesian.lowrank.eigensolvers import (
    RandomizedDoublePassSettings,
    RandomizedDoublePassSolver,
)
from ls_bayesian.posterior.posterior import LogPosterior
from numpy.typing import NDArray
from pystuds.config import RunConfig
from pystuds.directories import RunDirectory
from pystuds.run import Metrics, Run, StepReporter

from bayes_cep.laplace.builder import LaplaceApproximation, LaplaceBuilder, LaplaceSettings
from bayes_cep.mesh.io import load_pyvista_mesh
from bayes_cep.statistics.axial_statistics import compute_axial_mean_and_std
from bayes_cep.visualization import plot_labels
from bayes_cep.visualization.histogram_plots import HistogramPanel
from bayes_cep.visualization.line_plots import Line, LinePanel
from bayes_cep.visualization.mesh_plots import FieldPanel, plot_fields
from bayes_cep.visualization.panel_plots import plot_panels
from runs.shared.inference import InferenceProblemConfig, assemble_posterior
from runs.shared.posterior_summary import PosteriorSummary, plot_axial_posterior_summary
from runs.shared.preprocessed_data import PreprocessedData
from runs.shared.records import ArrayRecord, describe_array

MEAN_PLOT_FILE_NAME = "truth_vs_laplace_mean.pdf"
POINTWISE_STANDARD_DEVIATION_PLOT_FILE_NAME = "pointwise_standard_deviation.pdf"
AXIAL_STANDARD_DEVIATION_PLOT_FILE_NAME = "axial_standard_deviation.pdf"
SPECTRUM_PLOT_FILE_NAME = "eigenvalue_spectrum.pdf"
STD_HISTOGRAM_PLOT_FILE_NAME = "pointwise_std_histogram.pdf"


# ==================================================================================================
@dataclass(frozen=True)
class LaplaceEigenproblemSettings:
    """The eigenproblem of the Laplace approximation, in a form a run configuration can hold.

    The library settings ([`LaplaceSettings`][bayes_cep.laplace.builder.LaplaceSettings]) hold an
    eigensolver object, which a configuration cannot serialize; this holds the settings of the
    randomized double-pass solver instead and builds the library settings.

    Attributes:
        eigensolver (RandomizedDoublePassSettings): Oversampling and seed of the sketch.
        num_eigenvalues (int): Number of dominant eigenpairs to compute.
        minimum_eigenvalue (float): Eigenpairs with an eigenvalue at most this large are dropped.
    """

    eigensolver: RandomizedDoublePassSettings
    num_eigenvalues: int
    minimum_eigenvalue: float

    def build_settings(self) -> LaplaceSettings:
        """The settings of [`LaplaceBuilder`][bayes_cep.laplace.builder.LaplaceBuilder]."""
        return LaplaceSettings(
            eigensolver=RandomizedDoublePassSolver(self.eigensolver),
            num_eigenvalues=self.num_eigenvalues,
            minimum_eigenvalue=self.minimum_eigenvalue,
        )

    def compute_approximation(
        self,
        log_posterior: LogPosterior,
        map_estimate: NDArray[np.float64],
        steps: StepReporter,
        logger: logging.Logger,
    ) -> tuple[LaplaceApproximation, float]:
        """Evaluate the Hessian at the MAP estimate and compute its dominant eigenpairs.

        Args:
            log_posterior (LogPosterior): The posterior.
            map_estimate (np.ndarray): The point the approximation is centered at, one angle [rad]
                per vertex.
            steps (StepReporter): Reporter of the run, for the numbered progress steps.
            logger (logging.Logger): Logger of the run.

        Returns:
            tuple[LaplaceApproximation, float]: The approximation and the seconds it took.
        """
        start = time.perf_counter()
        with steps.step(
            f"Computing {self.num_eigenvalues} eigenpairs of the misfit Hessian "
            "(randomized double pass)"
        ):
            approximation = LaplaceBuilder(self.build_settings(), log_posterior).build(map_estimate)
        seconds = time.perf_counter() - start
        eigenvalues = approximation.eigenpairs.eigenvalues
        logger.info(f"      {describe_array('eigenvalues', eigenvalues)}")
        logger.info(
            f"      kept {eigenvalues.size} of {self.num_eigenvalues} eigenpairs; "
            f"smallest kept eigenvalue {eigenvalues[-1]:.3e} "
            "(directions beyond it are not corrected)"
        )
        return approximation, seconds


# ==================================================================================================
@dataclass(frozen=True)
class LaplaceRunConfig(RunConfig):
    """Which posterior to approximate, where, and with which eigensolver.

    Attributes:
        problem (InferenceProblemConfig): The data and the model of the posterior.
        map_estimate_path (Path): `.npy` file with the MAP estimate, one angle [rad] per vertex,
            e.g. the `map_estimate.npy` of a MAP run; a relative path is relative to the
            project root. The approximation is centered there and the Hessian evaluated there.
        laplace (LaplaceEigenproblemSettings): Eigensolver and rank of the approximation.
        num_samples (int): Number of samples of the approximation for the pointwise variance and
            the axial summary.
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
            `(num_vertices, rank)`.
        pointwise_std (np.ndarray): Sample standard deviation of the angle [rad] of the samples of
            the approximation, shape `(num_vertices,)`, with a relative error of about
            $\sqrt{1/(2N)}$ for $N$ samples. The angles are not wrapped: they are the Gaussian
            marginals, unlike the axial standard deviation of the `PosteriorSummary`.
    """

    FILE_NAMES: ClassVar[Mapping[str, str]] = {
        "eigenvalues": "hessian_eigenvalues.npy",
        "eigenvectors": "hessian_eigenvectors.npy",
        "pointwise_std": "laplace_pointwise_std.npy",
    }

    eigenvalues: np.ndarray
    eigenvectors: np.ndarray
    pointwise_std: np.ndarray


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
                "pointwise_std": "Sample standard deviation of the angle [rad] of the "
                "approximation, per vertex.",
            }
        ),
        **PosteriorSummary.describe_files(
            {
                "axial_mean": "Axial mean angle [rad] of the samples of the approximation, per "
                "vertex.",
                "axial_std": "Axial standard deviation [rad] of these samples, per vertex.",
            }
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
        data = PreprocessedData.load(self.project.resolve_path(problem.data_dir))
        results = LaplaceResults.load(directory.results_path)
        mesh = load_pyvista_mesh(self.project.resolve_path(problem.mesh_path))

        summary = PosteriorSummary.load(directory.results_path)
        plot_axial_posterior_summary(
            mesh,
            data.ground_truth,
            summary,
            plots,
            mean_title="Laplace mean (samples)",
            mean_file_name=MEAN_PLOT_FILE_NAME,
            std_title="Axial standard deviation of the samples",
            std_file_name=AXIAL_STANDARD_DEVIATION_PLOT_FILE_NAME,
        )
        pointwise_std_degrees = np.degrees(results.pointwise_std)
        field_panel = FieldPanel(
            mesh,
            pointwise_std_degrees,
            "Standard deviation of the angle (samples)",
            "Standard deviation [deg]",
        )
        plot_fields([field_panel], plots / POINTWISE_STANDARD_DEVIATION_PLOT_FILE_NAME)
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
        histogram_panel = HistogramPanel(
            pointwise_std_degrees,
            "Pointwise standard deviation [deg]",
            "Number of vertices",
            "pointwise standard deviation of the angle (samples)",
        )
        plot_panels([histogram_panel], plots / STD_HISTOGRAM_PLOT_FILE_NAME)

    @override
    def _execute(self, directory: RunDirectory, logger: logging.Logger) -> Metrics:
        config = self.config
        steps = StepReporter(logger)
        assembled = assemble_posterior(config.problem, self.project, steps, logger)
        map_estimate = np.load(self.project.resolve_path(config.map_estimate_path))
        logger.info(f"      {describe_array('MAP estimate [rad]', map_estimate)}")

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
            pointwise_std = samples.std(axis=0, ddof=1)
            axial_mean, axial_std = compute_axial_mean_and_std(samples)
        pointwise_std_degrees = np.degrees(pointwise_std)
        axial_std_degrees = np.degrees(axial_std)
        logger.info(f"      {describe_array('pointwise std [deg]', pointwise_std_degrees)}")
        logger.info(f"      {describe_array('axial std [deg]', axial_std_degrees)}")

        LaplaceResults(
            eigenvalues=eigenpairs.eigenvalues,
            eigenvectors=eigenpairs.eigenvectors,
            pointwise_std=pointwise_std,
        ).save(directory.results_path)
        PosteriorSummary(axial_mean=axial_mean, axial_std=axial_std).save(directory.results_path)
        return {
            "num_eigenpairs": int(eigenpairs.eigenvalues.size),
            "eigenvalue_max": float(eigenpairs.eigenvalues[0]),
            "eigenvalue_min": float(eigenpairs.eigenvalues[-1]),
            "log_determinant_ratio": approximation.gaussian.compute_log_determinant_ratio(),
            "seconds_approximation": approximation_seconds,
            "pointwise_std_mean_deg": float(np.mean(pointwise_std_degrees)),
            "pointwise_std_min_deg": float(np.min(pointwise_std_degrees)),
            "pointwise_std_max_deg": float(np.max(pointwise_std_degrees)),
            "axial_std_mean_deg": float(np.mean(axial_std_degrees)),
            "axial_std_max_deg": float(np.max(axial_std_degrees)),
        }

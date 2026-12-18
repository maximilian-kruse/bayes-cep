r"""MCMC run: sample the posterior of the preprocessed data.

The run reads the data of a preprocessing run (see
[`InferenceProblemConfig`][runs.shared.inference.InferenceProblemConfig]) and does nothing but the
sampling. The chain starts at the prior mean, at a draw from the prior, at the vertex array in a
`.npy` file (e.g. the estimate of a MAP run, of which only the output file is read), at a state of
a stored chain, or at a draw from the Gaussian approximation.

The sampler is pCN, MALA or HMC, with the prior as reference measure, or, with an `approximation`,
a Gaussian approximation of the posterior: pCN proposes from it, MALA and HMC use its covariance as
preconditioner (mass matrix). The approximation is the low-rank Laplace approximation at a stored
MAP estimate, either computed in the run (`ComputedLaplaceApproximation`) or read from the
eigenpairs of a finished Laplace run (`StoredLaplaceApproximation`). The second one lets many
chains, e.g. several step widths, share one approximation: the randomized eigensolver does not
reproduce its eigenvectors across machines, so chains that compute it themselves are preconditioned
by slightly different approximations.

After the sampling, the posterior summary and the chain diagnostics are computed by streaming over
the Zarr store: the axial posterior mean and standard deviation, the effective sample size and
autocorrelation time of every vertex, and trace and autocorrelation of the vertices chosen in the
configuration. The report only plots these results.

Classes:
    ChainDiagnosticsSettings: Burn-in, lags and the vertices to plot traces of.
    ComputedLaplaceApproximation: The Laplace approximation computed in the run.
    StoredLaplaceApproximation: The Laplace approximation of a finished Laplace run.
    LaplaceSampleInitialState: Start the chain at a draw from the approximation.
    McmcRunConfig: Which posterior to sample, and with which sampler.
    PosteriorSummary: The axial posterior mean and standard deviation per vertex.
    ChainDiagnostics: The arrays of the chain diagnostics.
    McmcRun: The MCMC run.

Functions:
    compute_posterior_summary: The axial posterior mean and standard deviation of a chain.
    compute_chain_diagnostics: The diagnostics of a chain.
"""

import dataclasses
import logging
import time
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import ClassVar, override

import numpy as np
from ls_bayesian.common.logging import BaseLogger, LoggerSettings
from ls_bayesian.mcmc.sampler import SamplerSettings
from ls_bayesian.mcmc.storage import SampleArray, ZarrStorage, read_columns
from ls_bayesian.posterior.posterior import LogPosterior
from numpy.typing import NDArray
from pystuds.config import RunConfig
from pystuds.directories import RunDirectory
from pystuds.run import Metrics, Run, StepReporter

from bayes_cep.mcmc.builder import SAMPLE_STORE_NAME, AlgorithmSettings, MCMCBuilder
from bayes_cep.mcmc.diagnostics import (
    compute_axial_autocorrelation,
    compute_axial_effective_sample_size,
)
from bayes_cep.mcmc.initial_state import ChainStateInitialGuess
from bayes_cep.mcmc.measures import LowRankGaussianMeasure
from bayes_cep.mesh.io import load_pyvista_mesh
from bayes_cep.optimization.initial_guess import (
    FileInitialGuess,
    PriorMeanInitialGuess,
    PriorSampleInitialGuess,
)
from bayes_cep.statistics.axial_statistics import compute_axial_mean_and_std
from bayes_cep.visualization.histogram_plots import HistogramPanel
from bayes_cep.visualization.line_plots import Line, LinePanel
from bayes_cep.visualization.mesh_plots import FieldPanel, plot_fields
from bayes_cep.visualization.panel_plots import plot_panels
from runs.shared.inference import InferenceProblemConfig, assemble_posterior
from runs.shared.mcmc_approximation import (
    ComputedLaplaceApproximation,
    LaplaceSampleInitialState,
    StoredLaplaceApproximation,
)
from runs.shared.posterior_summary import PosteriorSummary, plot_axial_posterior_summary
from runs.shared.preprocessed_data import PreprocessedData
from runs.shared.records import ArrayRecord, describe_array

EFFECTIVE_SAMPLE_SIZE_MAP_PLOT_FILE_NAME = "effective_sample_size_map.pdf"
EFFECTIVE_SAMPLE_SIZE_HISTOGRAM_PLOT_FILE_NAME = "effective_sample_size_histogram.pdf"
AUTOCORRELATION_TIME_MAP_PLOT_FILE_NAME = "autocorrelation_time_map.pdf"
AUTOCORRELATION_TIME_HISTOGRAM_PLOT_FILE_NAME = "autocorrelation_time_histogram.pdf"
POSTERIOR_MEAN_PLOT_FILE_NAME = "posterior_mean.pdf"
POSTERIOR_STD_PLOT_FILE_NAME = "posterior_std.pdf"
TRACES_PLOT_FILE_NAME = "traces.pdf"
AUTOCORRELATION_PLOT_FILE_NAME = "autocorrelation.pdf"
SAMPLER_LOG_FILE_NAME = "sampler.log"


# ==================================================================================================
@dataclass(frozen=True)
class ChainDiagnosticsSettings:
    """Settings of the chain diagnostics.

    Attributes:
        burn_in (int): Number of leading samples discarded from all diagnostics. The traces still
            show the whole chain, with the burn-in marked.
        max_lag (int): Largest lag of the autocorrelation functions that are stored and plotted.
            It must be smaller than half the number of samples after the burn-in (the chain is
            split into two halves).
        plotted_components (tuple[int, ...]): Vertices whose trace and autocorrelation function
            are plotted: none (`()`), one or several. The effective sample size is always computed
            for all vertices.
    """

    burn_in: int
    max_lag: int
    plotted_components: tuple[int, ...]

    def __post_init__(self) -> None:
        if self.burn_in < 0:
            raise ValueError(f"burn_in must be non-negative, got {self.burn_in}.")
        if self.max_lag < 1:
            raise ValueError(f"max_lag must be at least 1, got {self.max_lag}.")
        if any(index < 0 for index in self.plotted_components):
            raise ValueError(
                f"plotted_components must be non-negative, got {self.plotted_components}."
            )
        if len(set(self.plotted_components)) != len(self.plotted_components):
            raise ValueError(f"plotted_components must be unique, got {self.plotted_components}.")


# ==================================================================================================
@dataclass(frozen=True)
class LaplaceSpectrum(ArrayRecord):
    r"""The eigenvalues of the Laplace approximation of a run.

    Attributes:
        eigenvalues (np.ndarray): Retained eigenvalues $\lambda_i$ of the misfit Hessian relative
            to the prior precision, in descending order, shape `(rank,)`.
    """

    FILE_NAMES: ClassVar[Mapping[str, str]] = {"eigenvalues": "hessian_eigenvalues.npy"}

    eigenvalues: np.ndarray


# ==================================================================================================
@dataclass(frozen=True)
class McmcRunConfig(RunConfig):
    r"""Which posterior to sample, and with which sampler.

    Attributes:
        problem (InferenceProblemConfig): The data and the model of the posterior.
        initial_state (PriorMeanInitialGuess | PriorSampleInitialGuess | FileInitialGuess |
            ChainStateInitialGuess | LaplaceSampleInitialState): Where the chain starts: the prior
            mean, a draw from the prior (its own seed, which must differ from that of a synthetic
            ground truth of the same prior), the `.npy` file of a state, one angle [rad] per
            vertex (e.g. `map_estimate.npy` of a MAP run of the same problem), a state of a stored
            chain of the same posterior (e.g. the last one), or a draw from the approximation.
        sampler (PcnSettings | MalaSettings | HmcSettings): The sampling algorithm (by the type of
            the settings), its step width and the sample storage; HMC with its trajectory.
        approximation (ComputedLaplaceApproximation | StoredLaplaceApproximation | None): Gaussian
            approximation of the posterior that proposes (pCN) or preconditions (MALA, HMC), or
            `None` for the prior.
        diagnostics (ChainDiagnosticsSettings): Burn-in, lags and plotted vertices of the chain
            diagnostics.
        num_samples (int): Number of samples of the chain.
        seed (int): Random seed of the chain.
        log_interval (int): Number of samples between two rows of the progress table.
    """

    problem: InferenceProblemConfig
    initial_state: (
        PriorMeanInitialGuess
        | PriorSampleInitialGuess
        | FileInitialGuess
        | ChainStateInitialGuess
        | LaplaceSampleInitialState
    )
    sampler: AlgorithmSettings
    approximation: ComputedLaplaceApproximation | StoredLaplaceApproximation | None
    diagnostics: ChainDiagnosticsSettings
    num_samples: int
    seed: int
    log_interval: int

    def __post_init__(self) -> None:
        half_length = (self.num_samples - self.diagnostics.burn_in) // 2
        if half_length <= self.diagnostics.max_lag:
            raise ValueError(
                f"After the burn-in of {self.diagnostics.burn_in}, each half of the "
                f"{self.num_samples} samples has {half_length}; it needs more than max_lag = "
                f"{self.diagnostics.max_lag}."
            )
        if isinstance(self.initial_state, LaplaceSampleInitialState) and self.approximation is None:
            raise ValueError("A start drawn from the approximation needs an approximation.")


# ==================================================================================================
@dataclass(frozen=True)
class ChainDiagnostics(ArrayRecord):
    """The arrays of the chain diagnostics.

    Attributes:
        effective_sample_size (np.ndarray): Split-chain effective sample size per vertex, shape
            `(num_vertices,)`; `nan` for a constant vertex.
        autocorrelation_time (np.ndarray): Same shape, in samples: the number of samples of the
            two half-chains after the burn-in over the effective sample size.
        component_indices (np.ndarray): The plotted vertices, shape `(num_components,)`.
        component_traces (np.ndarray): Angle samples [rad] of these vertices over the whole chain,
            shape `(num_samples, num_components)`.
        component_autocorrelation (np.ndarray): Axial autocorrelation after the burn-in, shape
            `(max_lag + 1, num_components)`.
    """

    FILE_NAMES: ClassVar[Mapping[str, str]] = {
        "effective_sample_size": "effective_sample_size.npy",
        "autocorrelation_time": "autocorrelation_time.npy",
        "component_indices": "component_indices.npy",
        "component_traces": "component_traces.npy",
        "component_autocorrelation": "component_autocorrelation.npy",
    }

    effective_sample_size: np.ndarray
    autocorrelation_time: np.ndarray
    component_indices: np.ndarray
    component_traces: np.ndarray
    component_autocorrelation: np.ndarray


# ==================================================================================================
class McmcRun(Run[McmcRunConfig]):
    """Sample the posterior of the preprocessed data, from the configured initial state."""

    config_type = McmcRunConfig
    outputs = {
        SAMPLE_STORE_NAME: "MCMC chain (zarr store, one sample per row).",
        **PosteriorSummary.describe_files(
            {
                "axial_mean": "Axial posterior mean angle [rad] per vertex, after the burn-in.",
                "axial_std": "Axial posterior standard deviation [rad] per vertex "
                "(sqrt(-2 ln(R))/2, with R the length of the mean resultant of the doubled "
                "angles), after the burn-in.",
            }
        ),
        **ChainDiagnostics.describe_files(
            {
                "effective_sample_size": "Split-chain effective sample size per vertex.",
                "autocorrelation_time": "Autocorrelation time per vertex, in samples.",
                "component_indices": "Vertices of the trace and autocorrelation plots.",
                "component_traces": "Angle chain of these vertices.",
                "component_autocorrelation": "Axial autocorrelation of these vertices.",
            }
        ),
        **LaplaceSpectrum.describe_files(
            {
                "eigenvalues": "Retained eigenvalues of the misfit Hessian relative to the prior "
                "precision, descending; only with an approximation.",
            }
        ),
    }
    optional_outputs = frozenset({LaplaceSpectrum.FILE_NAMES["eigenvalues"]})

    @override
    def input_files(self) -> list[Path]:
        config = self.config
        paths = [
            self.project.resolve_path(config.problem.mesh_path),
            self.project.resolve_path(config.problem.basis_vectors_path),
            *(
                self.project.resolve_path(config.problem.data_dir) / name
                for name in PreprocessedData.FILE_NAMES.values()
            ),
        ]
        if isinstance(config.initial_state, FileInitialGuess):
            paths.append(self.project.resolve_path(config.initial_state.path))
        if config.approximation is not None:
            paths.extend(config.approximation.input_files(self.project.resolve_path))
        return paths

    @override
    def report(self, directory: RunDirectory) -> None:
        self.render_report(directory.plots_path, directory.results_path, directory.read_metrics())

    def render_report(self, plots: Path, results: Path, metrics: Metrics) -> None:
        """Plot the summary and the diagnostics of a chain.

        Separate from `report` so that the files of a chain that did not finish (see
        `scripts/postprocess_truncated_chains.py`) can be plotted from another directory.

        Args:
            plots (Path): Directory the plots are written to; created if missing.
            results (Path): Directory with the `PosteriorSummary` and `ChainDiagnostics` files.
            metrics (Metrics): Metrics of the chain, of which the titles of the plots use
                `posterior_std_mean_deg`, `effective_sample_size_min` and
                `autocorrelation_time_max`.
        """
        config = self.config
        plots.mkdir(parents=True, exist_ok=True)
        diagnostics = ChainDiagnostics.load(results)
        summary = PosteriorSummary.load(results)
        data = PreprocessedData.load(self.project.resolve_path(config.problem.data_dir))
        mesh = load_pyvista_mesh(self.project.resolve_path(config.problem.mesh_path))

        plot_axial_posterior_summary(
            mesh,
            data.ground_truth,
            summary,
            plots,
            mean_title="posterior mean",
            mean_file_name=POSTERIOR_MEAN_PLOT_FILE_NAME,
            std_title="axial posterior standard deviation, mean "
            f"{metrics['posterior_std_mean_deg']:.3g} deg",
            std_file_name=POSTERIOR_STD_PLOT_FILE_NAME,
        )
        for values, title, name, file_name in (
            (
                diagnostics.effective_sample_size,
                f"effective sample size, minimum {metrics['effective_sample_size_min']:.3g}",
                "effective sample size",
                EFFECTIVE_SAMPLE_SIZE_MAP_PLOT_FILE_NAME,
            ),
            (
                diagnostics.autocorrelation_time,
                "integrated autocorrelation time [samples], maximum "
                f"{metrics['autocorrelation_time_max']:.3g}",
                "autocorrelation time",
                AUTOCORRELATION_TIME_MAP_PLOT_FILE_NAME,
            ),
        ):
            plot_fields([FieldPanel(mesh, values, title, name)], plots / file_name)
        histogram_panel = HistogramPanel(
            diagnostics.effective_sample_size,
            "effective sample size",
            y_label="number of vertices",
        )
        plot_panels([histogram_panel], plots / EFFECTIVE_SAMPLE_SIZE_HISTOGRAM_PLOT_FILE_NAME)
        histogram_panel = HistogramPanel(
            diagnostics.autocorrelation_time,
            "integrated autocorrelation time [samples]",
            y_label="number of vertices",
        )
        plot_panels([histogram_panel], plots / AUTOCORRELATION_TIME_HISTOGRAM_PLOT_FILE_NAME)
        if diagnostics.component_indices.size == 0:
            return
        labels = [f"vertex {index}" for index in diagnostics.component_indices]
        traces = diagnostics.component_traces
        sample_indices = np.arange(traces.shape[0], dtype=np.float64)
        burn_in_line = {"end of burn-in": float(config.diagnostics.burn_in)}
        trace_panels = [
            LinePanel(
                [Line(sample_indices, trace)],
                x_label="sample" if index == len(labels) - 1 else "",
                y_label=f"{label} [rad]",
                vertical_lines=burn_in_line,
            )
            for index, (trace, label) in enumerate(zip(traces.T, labels, strict=True))
        ]
        plot_panels(
            trace_panels,
            plots / TRACES_PLOT_FILE_NAME,
            max_num_columns=1,
            panel_size=(8.0, 2.2),
        )
        autocorrelation = diagnostics.component_autocorrelation
        lags = np.arange(autocorrelation.shape[0], dtype=np.float64)
        line_panel = LinePanel(
            [
                Line(lags, function, label)
                for function, label in zip(autocorrelation.T, labels, strict=True)
            ],
            title="axial autocorrelation after the burn-in",
            x_label="lag",
            y_label="autocorrelation",
            horizontal_lines={"": 0.0},
        )
        plot_panels([line_panel], plots / AUTOCORRELATION_PLOT_FILE_NAME)

    @override
    def _execute(self, directory: RunDirectory, logger: logging.Logger) -> Metrics:
        config = self.config
        steps = StepReporter(logger)
        assembled = assemble_posterior(config.problem, self.project, steps, logger)
        log_posterior = assembled.log_posterior

        approximation_metrics: Metrics = {}
        approximation = None
        if config.approximation is not None:
            built = config.approximation.build(
                log_posterior, self.project.resolve_path, steps, logger
            )
            approximation = built.measure
            approximation_metrics = {
                **built.metrics,
                "num_eigenpairs": int(built.eigenvalues.size),
                "eigenvalue_max": float(built.eigenvalues.max()),
                "eigenvalue_min": float(built.eigenvalues.min()),
            }
            LaplaceSpectrum(eigenvalues=built.eigenvalues).save(directory.results_path)

        with steps.step(f"Building the initial state ({type(config.initial_state).__name__})"):
            initial_state = self._build_initial_state(log_posterior, approximation)
        logger.info(f"      {describe_array('initial state [rad]', initial_state)}")

        mcmc_builder = MCMCBuilder(
            config.sampler,
            log_posterior,
            output_dir=directory.results_path,
            approximation=approximation,
        )
        sampler_logger_settings = LoggerSettings(
            print_to_console=self.write_to_console,
            logfile_path=directory.path / SAMPLER_LOG_FILE_NAME,
        )
        with BaseLogger(sampler_logger_settings, prefix="mcmc") as sampler_logger:
            with steps.step(f"Building the sampler ({type(config.sampler).__name__})"):
                built_sampler = mcmc_builder.build(logger=sampler_logger)
                sampler = built_sampler.sampler
            sampling_start = time.perf_counter()
            with steps.step(f"Sampling {config.num_samples} states"):
                sampler.run(
                    initial_state=initial_state,
                    settings=SamplerSettings(
                        num_samples=config.num_samples, log_interval=config.log_interval
                    ),
                    seed=config.seed,
                )
            sampling_seconds = time.perf_counter() - sampling_start
        acceptance_rate = float(built_sampler.outputs[0].all_values[-1])
        logger.info(f"      final acceptance rate: {acceptance_rate:.3f}")

        with steps.step("Computing the posterior summary"):
            chain = ZarrStorage.open_samples(directory.results_path / SAMPLE_STORE_NAME)
            summary = compute_posterior_summary(chain, config.diagnostics.burn_in, chain.chunks[0])
            summary.save(directory.results_path)
        posterior_std_degrees = np.degrees(summary.axial_std)
        logger.info(f"      {describe_array('axial posterior std [deg]', posterior_std_degrees)}")
        with steps.step("Computing the chain diagnostics"):
            diagnostics = compute_chain_diagnostics(chain, config.diagnostics)
            diagnostics.save(directory.results_path)
        effective_sample_size = diagnostics.effective_sample_size
        logger.info(f"      {describe_array('effective sample size', effective_sample_size)}")

        return {
            **approximation_metrics,
            "acceptance_rate": acceptance_rate,
            "seconds_sampling": sampling_seconds,
            "effective_sample_size_min": float(np.nanmin(effective_sample_size)),
            "effective_sample_size_median": float(np.nanmedian(effective_sample_size)),
            "effective_sample_size_per_second_min": float(
                np.nanmin(effective_sample_size) / sampling_seconds
            ),
            "autocorrelation_time_median": float(np.nanmedian(diagnostics.autocorrelation_time)),
            "autocorrelation_time_max": float(np.nanmax(diagnostics.autocorrelation_time)),
            "posterior_std_mean_deg": float(np.mean(posterior_std_degrees)),
            "posterior_std_max_deg": float(np.max(posterior_std_degrees)),
        }

    def _build_initial_state(
        self, log_posterior: LogPosterior, approximation: LowRankGaussianMeasure | None
    ) -> NDArray[np.float64]:
        """Build the state the chain starts at, one angle [rad] per vertex."""
        initial_state = self.config.initial_state
        match initial_state:
            case LaplaceSampleInitialState():
                assert approximation is not None  # checked by the configuration
                return initial_state.build(approximation)
            case FileInitialGuess():
                initial_state = dataclasses.replace(
                    initial_state, path=self.project.resolve_path(initial_state.path)
                )
            case ChainStateInitialGuess():
                initial_state = dataclasses.replace(
                    initial_state, chain_path=self.project.resolve_path(initial_state.chain_path)
                )
        return initial_state.build(log_posterior.prior)


def compute_posterior_summary(
    chain: SampleArray, burn_in: int, block_size: int
) -> PosteriorSummary:
    """Stream over a chain for the axial mean and standard deviation.

    Args:
        chain (SampleArray): Angle samples [rad], shape `(num_samples, num_vertices)`, in memory or
            a Zarr array.
        burn_in (int): Number of leading samples discarded.
        block_size (int): Number of samples read at once; the chunk size of a Zarr array.

    Returns:
        PosteriorSummary: The summary.
    """
    axial_mean, axial_std = compute_axial_mean_and_std(
        chain, burn_in=burn_in, block_size=block_size
    )
    return PosteriorSummary(axial_mean=axial_mean, axial_std=axial_std)


def compute_chain_diagnostics(
    chain: SampleArray, settings: ChainDiagnosticsSettings
) -> ChainDiagnostics:
    """Stream over a chain for the effective sample size of all vertices; the configured vertices
    are read into memory for their trace and autocorrelation.

    Args:
        chain (SampleArray): Angle samples [rad], shape `(num_samples, num_vertices)`.
        settings (ChainDiagnosticsSettings): Burn-in, lags and plotted vertices.

    Returns:
        ChainDiagnostics: The diagnostics.

    Raises:
        ValueError: If a plotted vertex is not a vertex of the chain.
    """
    num_samples, num_vertices = chain.shape
    if any(index >= num_vertices for index in settings.plotted_components):
        raise ValueError(
            f"plotted_components {settings.plotted_components} must be smaller than the "
            f"number of vertices {num_vertices}."
        )
    indices = np.array(settings.plotted_components, dtype=np.int64)
    effective_sample_size = compute_axial_effective_sample_size([chain], burn_in=settings.burn_in)
    num_half_chain_samples = 2 * ((num_samples - settings.burn_in) // 2)
    traces = np.empty((num_samples, 0))
    autocorrelation = np.empty((settings.max_lag + 1, 0))
    if indices.size > 0:
        traces = np.asarray(read_columns(chain, 0, indices))
        autocorrelation = compute_axial_autocorrelation(
            [chain], burn_in=settings.burn_in, vertex_indices=indices
        )[: settings.max_lag + 1]
    return ChainDiagnostics(
        effective_sample_size=effective_sample_size,
        autocorrelation_time=num_half_chain_samples / effective_sample_size,
        component_indices=indices,
        component_traces=traces,
        component_autocorrelation=autocorrelation,
    )

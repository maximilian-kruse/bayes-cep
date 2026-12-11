r"""MCMC run: sample the posterior of the preprocessed data.

The run reads the data of a preprocessing run (see
[`InferenceProblemConfig`][single_runs.inference.InferenceProblemConfig]) and does nothing but the
sampling. The chain starts at the prior mean, at a draw from the prior or at the vertex array in a
`.npy` file, e.g. the estimate of a MAP run; the MAP run is not part of this run, only its output
file is read.

After the sampling, the posterior summary and the chain diagnostics are computed by streaming over
the Zarr store: the axial posterior mean and variance, the effective sample size and the
autocorrelation time of every vertex, and trace and autocorrelation of the vertices chosen in the
configuration. The report only plots these results.

Classes:
    ChainDiagnosticsSettings: Burn-in, lags and the vertices to plot traces of.
    McmcRunConfig: Which posterior to sample, and with which sampler.
    SamplingProblem: The posterior to sample and the optional approximation the sampler uses.
    PosteriorSummary: The axial posterior mean and variance per vertex.
    ChainDiagnostics: The arrays of the chain diagnostics.
    McmcRun: The MCMC run.
"""

import time
from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import ClassVar, override

import numpy as np
from ls_bayesian.common.logging import BaseLogger, LoggerSettings
from ls_bayesian.mcmc.algorithms.mmala import StatePreconditioner
from ls_bayesian.mcmc.diagnostics import MINIMUM_NUM_SAMPLES_PER_CHAIN
from ls_bayesian.mcmc.measures import GaussianMeasure
from ls_bayesian.mcmc.sampler import SamplerSettings
from ls_bayesian.mcmc.storage import open_zarr_samples
from ls_bayesian.posterior.posterior import LogPosterior

from bayes_cep.mcmc.builder import (
    SAMPLE_STORE_NAME,
    HmcSettings,
    MCMCBuilder,
    MCMCSettings,
    MhmcSettings,
    MmalaSettings,
)
from bayes_cep.optimization.initial_guess import (
    ChainStateInitialGuess,
    FileInitialGuess,
    PriorMeanInitialGuess,
    PriorSampleInitialGuess,
)
from bayes_cep.posterior.eikonal_map import EikonalParameterToSolutionMap
from bayes_cep.postprocessing.curve_plots import (
    plot_autocorrelation,
    plot_histogram,
    plot_traces,
)
from bayes_cep.postprocessing.mesh_plots import (
    render_axial_angle_field_pair,
    render_vertex_field_on_simplices,
)
from bayes_cep.run.config import RunConfig
from bayes_cep.run.directories import (
    METRICS_RECORD,
    PLOTS_DIR_NAME,
    ArrayRecord,
    resolve_repository_path,
)
from bayes_cep.run.progress import StepReporter, describe_array
from bayes_cep.run.template import Metrics, Run
from bayes_cep.statistics.axial_diagnostics import (
    compute_axial_autocorrelation,
    compute_axial_effective_sample_size,
)
from bayes_cep.statistics.axial_statistics import (
    compute_axial_mean_and_variance,
    compute_standard_deviation_degrees,
)
from bayes_cep.statistics.vertex_selection import ColumnSelectedSampleStore, scatter_to_vertices
from single_runs.data import PreprocessedData, RawDataDirectory
from single_runs.inference import InferenceProblemConfig, assemble_posterior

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
        max_lag (int): Largest lag of the autocovariance. It must be smaller than half the number
            of samples after the burn-in (the chain is split into two halves). Vertices whose
            autocorrelation has not died out by then are counted as truncated.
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
class McmcRunConfig(RunConfig):
    r"""Which posterior to sample, and with which sampler.

    Attributes:
        problem (InferenceProblemConfig): The data and the model of the posterior.
        initial_state (PriorMeanInitialGuess | PriorSampleInitialGuess | FileInitialGuess |
            ChainStateInitialGuess): Where the chain starts: the prior mean, a draw from the prior
            (its own seed, which must differ from that of a synthetic ground truth of the same
            prior), the `.npy` file of a state, one angle [rad] per vertex (e.g.
            `map_estimate.npy` of a MAP run of the same problem), or a state of a stored chain of
            the same posterior (e.g. the last one).
        sampler (MCMCSettings | HmcSettings | MmalaSettings | MhmcSettings): Sampling algorithm,
            step width and
            sample storage; `HmcSettings` for PHMC, with its trajectory, `MmalaSettings` for MMALA,
            with its block size.
        diagnostics (ChainDiagnosticsSettings): Burn-in, lags and plotted vertices of the chain
            diagnostics.
        num_samples (int): Number of samples of the chain.
        seed (int): Random seed of the chain.
        log_interval (int): Number of samples between two rows of the progress table.
    """

    problem: InferenceProblemConfig
    initial_state: (
        PriorMeanInitialGuess | PriorSampleInitialGuess | FileInitialGuess | ChainStateInitialGuess
    )
    sampler: MCMCSettings | HmcSettings | MmalaSettings | MhmcSettings
    diagnostics: ChainDiagnosticsSettings
    num_samples: int
    seed: int
    log_interval: int

    def __post_init__(self) -> None:
        half_length = (self.num_samples - self.diagnostics.burn_in) // 2
        if half_length <= self.diagnostics.max_lag or half_length < MINIMUM_NUM_SAMPLES_PER_CHAIN:
            raise ValueError(
                f"After the burn-in of {self.diagnostics.burn_in}, each half of the "
                f"{self.num_samples} samples has {half_length}; it needs more than max_lag = "
                f"{self.diagnostics.max_lag} and at least {MINIMUM_NUM_SAMPLES_PER_CHAIN}."
            )


# ==================================================================================================
@dataclass(frozen=True)
class PosteriorSummary(ArrayRecord):
    r"""The axial posterior mean and variance of the chain after the burn-in.

    Computed on the used vertices only (those that enter the forward model); the other entries
    are `nan`.

    Attributes:
        axial_mean (np.ndarray): Axial (mod-$\pi$) mean angle [rad] per vertex in
            $(-\pi/2, \pi/2]$, shape `(num_vertices,)`: the angle of the mean of the doubled-angle
            unit vectors, halved.
        axial_variance (np.ndarray): Axial variance $-\tfrac{1}{2}\ln R$ per vertex, with $R$
            the length of that mean resultant, shape `(num_vertices,)`; zero for a constant
            vertex.
    """

    FILE_NAMES: ClassVar[Mapping[str, str]] = {
        "axial_mean": "posterior_axial_mean.npy",
        "axial_variance": "posterior_axial_variance.npy",
    }

    axial_mean: np.ndarray
    axial_variance: np.ndarray


# ==================================================================================================
@dataclass(frozen=True)
class ChainDiagnostics(ArrayRecord):
    """The arrays of the chain diagnostics.

    The per-vertex arrays are computed on the used vertices only (those that enter the forward
    model); the other entries are `nan` (`False` for `truncated`).

    Attributes:
        effective_sample_size (np.ndarray): Split-chain effective sample size per vertex, shape
            `(num_vertices,)`; `nan` for a constant vertex.
        integrated_autocorrelation_time (np.ndarray): Same shape, in samples.
        truncated (np.ndarray): Boolean, same shape; the autocorrelation had not died out within
            `max_lag`, so the effective sample size is an upper bound.
        component_indices (np.ndarray): The plotted vertices, shape `(num_components,)`.
        component_traces (np.ndarray): Angle samples [rad] of these vertices over the whole chain,
            shape `(num_samples, num_components)`.
        component_autocorrelation (np.ndarray): Axial autocorrelation after the burn-in, shape
            `(max_lag + 1, num_components)`.
    """

    FILE_NAMES: ClassVar[Mapping[str, str]] = {
        "effective_sample_size": "effective_sample_size.npy",
        "integrated_autocorrelation_time": "integrated_autocorrelation_time.npy",
        "truncated": "truncated.npy",
        "component_indices": "component_indices.npy",
        "component_traces": "component_traces.npy",
        "component_autocorrelation": "component_autocorrelation.npy",
    }

    effective_sample_size: np.ndarray
    integrated_autocorrelation_time: np.ndarray
    truncated: np.ndarray
    component_indices: np.ndarray
    component_traces: np.ndarray
    component_autocorrelation: np.ndarray


_FILES = ChainDiagnostics.FILE_NAMES  # the names of the result files, defined once there
_SUMMARY_FILES = PosteriorSummary.FILE_NAMES


# ==================================================================================================
@dataclass(frozen=True)
class SamplingProblem:
    """The posterior to sample and what the sampler needs besides it.

    Attributes:
        log_posterior (LogPosterior): The posterior; its prior is the reference measure.
        forward_map (EikonalParameterToSolutionMap): The forward map of the posterior. Its used
            vertices are the ones the chain statistics are computed on, and the run reports the
            iteration counts of the solves of the sampling phase.
        approximation (GaussianMeasure | None): Gaussian approximation of the posterior for the
            preconditioned algorithms, `None` for the others.
        preconditioner (StatePreconditioner | None): State-dependent preconditioner of `MMALA`,
            `None` for the other algorithms.
        metrics (Metrics): Entries of the run's metrics that come from setting up the problem.
        results (ArrayRecord | None): Further result arrays of the set-up, written next to the
            chain; their file names must be in the `outputs` of the run.
    """

    log_posterior: LogPosterior
    forward_map: EikonalParameterToSolutionMap
    approximation: GaussianMeasure | None = None
    preconditioner: StatePreconditioner | None = None
    metrics: Metrics = field(default_factory=dict)
    results: ArrayRecord | None = None


# ==================================================================================================
class McmcRun(Run[McmcRunConfig]):
    """Sample the posterior of the preprocessed data, from the configured initial state."""

    config_type = McmcRunConfig
    name = "mcmc"
    outputs = {
        f"results/{SAMPLE_STORE_NAME}": "MCMC chain (zarr store, one sample per row).",
        f"results/{_SUMMARY_FILES['axial_mean']}": "Axial posterior mean angle [rad] per vertex, "
        "after the burn-in.",
        f"results/{_SUMMARY_FILES['axial_variance']}": "Axial posterior variance per vertex "
        "(-ln(R)/2, with R the length of the mean resultant of the doubled angles), after the "
        "burn-in.",
        f"results/{_FILES['effective_sample_size']}": "Split-chain effective sample size per "
        "vertex.",
        f"results/{_FILES['integrated_autocorrelation_time']}": "Autocorrelation time per vertex.",
        f"results/{_FILES['truncated']}": "Vertices whose autocorrelation was cut off at max_lag.",
        f"results/{_FILES['component_indices']}": "Vertices of the trace and autocorrelation "
        "plots.",
        f"results/{_FILES['component_traces']}": "Angle chain of these vertices.",
        f"results/{_FILES['component_autocorrelation']}": "Axial autocorrelation of these "
        "vertices.",
        METRICS_RECORD: (
            "acceptance_rate (final), seconds_sampling, summaries of the effective sample size and "
            "the autocorrelation time, and posterior_std_mean/max_deg: the mean and maximum of the "
            "axial posterior standard deviation in degrees."
        ),
        SAMPLER_LOG_FILE_NAME: "Progress table of the sampler.",
        "plots/": f"{POSTERIOR_MEAN_PLOT_FILE_NAME}, {POSTERIOR_STD_PLOT_FILE_NAME}, "
        f"{EFFECTIVE_SAMPLE_SIZE_MAP_PLOT_FILE_NAME}, "
        f"{EFFECTIVE_SAMPLE_SIZE_HISTOGRAM_PLOT_FILE_NAME}, "
        f"{AUTOCORRELATION_TIME_MAP_PLOT_FILE_NAME}, "
        f"{AUTOCORRELATION_TIME_HISTOGRAM_PLOT_FILE_NAME}, {TRACES_PLOT_FILE_NAME}, "
        f"{AUTOCORRELATION_PLOT_FILE_NAME} (study report; the last two only if vertices are "
        "plotted).",
    }

    # ----------------------------------------------------------------------------------------------
    @override
    def input_files(self) -> list[Path]:
        files = self.config.problem.input_files()
        if isinstance(self.config.initial_state, FileInitialGuess):
            files.append(resolve_repository_path(self.config.initial_state.path))
        return files

    # ----------------------------------------------------------------------------------------------
    @override
    def report(self, run_dir: Path) -> None:
        self.render_report(
            run_dir / PLOTS_DIR_NAME,
            self.results_dir(run_dir),
            self.run_directory(run_dir).read_metrics(),
        )

    # ----------------------------------------------------------------------------------------------
    def render_report(
        self, plots_dir: Path, results_dir: Path, metrics: Mapping[str, float]
    ) -> None:
        """Write the plots of a chain from its summary and diagnostics.

        Separate from `report` so that the arrays of a chain that did not finish (computed from
        the samples it wrote, see `scripts/postprocess_truncated_chains.py`) can be plotted
        without a `done` state.

        Args:
            plots_dir (Path): Directory of the plots, created if missing.
            results_dir (Path): Directory of the `PosteriorSummary` and `ChainDiagnostics` files.
            metrics (Mapping[str, float]): At least `posterior_std_mean_deg`,
                `effective_sample_size_min`, `fraction_truncated` and `autocorrelation_time_max`.
        """
        config = self.config
        plots_dir.mkdir(parents=True, exist_ok=True)
        diagnostics = ChainDiagnostics.load(results_dir)
        summary = PosteriorSummary.load(results_dir)
        data = PreprocessedData.load(resolve_repository_path(config.problem.data_dir))
        mesh = RawDataDirectory.from_configured_path(config.problem.raw_dir).load_mesh()
        render_axial_angle_field_pair(
            mesh,
            data.ground_truth,
            summary.axial_mean,
            plots_dir / POSTERIOR_MEAN_PLOT_FILE_NAME,
            "ground truth",
            "posterior mean",
        )
        render_vertex_field_on_simplices(
            mesh,
            compute_standard_deviation_degrees(summary.axial_variance),
            plots_dir / POSTERIOR_STD_PLOT_FILE_NAME,
            f"axial posterior standard deviation, mean {metrics['posterior_std_mean_deg']:.3g} deg",
            "axial standard deviation [deg]",
            "viridis",
        )
        render_vertex_field_on_simplices(
            mesh,
            diagnostics.effective_sample_size,
            plots_dir / EFFECTIVE_SAMPLE_SIZE_MAP_PLOT_FILE_NAME,
            f"effective sample size, minimum {metrics['effective_sample_size_min']:.3g}",
            "effective sample size",
            "viridis",
        )
        truncation_note = (
            f"{100 * metrics['fraction_truncated']:.3g}% of the vertices truncated at "
            f"max_lag = {config.diagnostics.max_lag}"
        )
        plot_histogram(
            diagnostics.effective_sample_size,
            plots_dir / EFFECTIVE_SAMPLE_SIZE_HISTOGRAM_PLOT_FILE_NAME,
            "effective sample size",
            truncation_note,
        )
        render_vertex_field_on_simplices(
            mesh,
            diagnostics.integrated_autocorrelation_time,
            plots_dir / AUTOCORRELATION_TIME_MAP_PLOT_FILE_NAME,
            f"integrated autocorrelation time [samples], maximum "
            f"{metrics['autocorrelation_time_max']:.3g}",
            "autocorrelation time",
            "viridis",
        )
        plot_histogram(
            diagnostics.integrated_autocorrelation_time,
            plots_dir / AUTOCORRELATION_TIME_HISTOGRAM_PLOT_FILE_NAME,
            "integrated autocorrelation time [samples]",
            truncation_note,
        )
        if diagnostics.component_indices.size == 0:
            return
        labels = [f"vertex {index}" for index in diagnostics.component_indices]
        plot_traces(
            diagnostics.component_traces,
            plots_dir / TRACES_PLOT_FILE_NAME,
            labels,
            config.diagnostics.burn_in,
        )
        plot_autocorrelation(
            diagnostics.component_autocorrelation,
            plots_dir / AUTOCORRELATION_PLOT_FILE_NAME,
            labels,
            "axial autocorrelation after the burn-in",
        )

    # ----------------------------------------------------------------------------------------------
    def _assemble_sampling_problem(
        self, steps: StepReporter, logger: BaseLogger
    ) -> SamplingProblem:
        """Build the posterior to sample; the algorithm of this run uses no approximation."""
        assembled = assemble_posterior(self.config.problem, steps, logger)
        return SamplingProblem(assembled.log_posterior, assembled.forward_map)

    # ----------------------------------------------------------------------------------------------
    def _build_initial_state(
        self, sampling_problem: SamplingProblem
    ) -> np.ndarray[tuple[int], np.dtype[np.float64]]:
        """Build the state the chain starts at, one angle [rad] per vertex."""
        return self.config.initial_state.build(sampling_problem.log_posterior.prior)

    # ----------------------------------------------------------------------------------------------
    @override
    def _execute(self, run_dir: Path, logger: BaseLogger) -> Metrics:
        config = self.config
        steps = StepReporter(logger)
        sampling_problem = self._assemble_sampling_problem(steps, logger)
        with steps.step(f"Building the initial state ({type(config.initial_state).__name__})"):
            initial_state = self._build_initial_state(sampling_problem)
        logger.info(f"      {describe_array('initial state [rad]', initial_state)}")
        results_dir = self.results_dir(run_dir)
        results_dir.mkdir(parents=True, exist_ok=True)
        if sampling_problem.results is not None:
            sampling_problem.results.save(results_dir)
        mcmc_builder = MCMCBuilder(
            config.sampler,
            sampling_problem.log_posterior,
            output_dir=results_dir,
            approximation=sampling_problem.approximation,
            preconditioner=sampling_problem.preconditioner,
        )
        sampler_logger_settings = LoggerSettings(
            print_to_console=self.write_to_console,
            logfile_path=self.records_dir(run_dir) / SAMPLER_LOG_FILE_NAME,
        )
        with BaseLogger(sampler_logger_settings, prefix="mcmc") as sampler_logger:
            with steps.step(f"Building the sampler ({config.sampler.algorithm.name})"):
                sampler = mcmc_builder.build(logger=sampler_logger)
            sampling_problem.forward_map.reset_solver_statistics()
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
        solver_statistics = sampling_problem.forward_map.solver_statistics
        logger.info(f"      {solver_statistics.describe()}")
        solver_metrics = solver_statistics.to_metrics()
        used_vertex_indices = np.flatnonzero(sampling_problem.forward_map.used_vertex_mask)
        logger.info(
            f"      statistics on the {used_vertex_indices.size} used vertices; the other "
            "vertices are nan in the stored arrays"
        )
        acceptance_rate = float(mcmc_builder.outputs[0].all_values[-1])
        logger.info(f"      final acceptance rate: {acceptance_rate:.3f}")
        with steps.step("Computing the posterior summary"):
            summary = self._compute_posterior_summary(results_dir, used_vertex_indices)
            summary.save(results_dir)
        logger.info(
            "      "
            + describe_array(
                "axial posterior std [deg]",
                compute_standard_deviation_degrees(summary.axial_variance)[used_vertex_indices],
            )
        )
        with steps.step("Computing the chain diagnostics"):
            diagnostics = self._compute_chain_diagnostics(results_dir, used_vertex_indices)
            diagnostics.save(results_dir)
        effective_sample_size = diagnostics.effective_sample_size
        posterior_std_degrees = compute_standard_deviation_degrees(summary.axial_variance)[
            used_vertex_indices
        ]
        logger.info(
            "      "
            + describe_array("effective sample size", effective_sample_size[used_vertex_indices])
        )
        return {
            **sampling_problem.metrics,
            **solver_metrics,
            "acceptance_rate": acceptance_rate,
            "seconds_sampling": sampling_seconds,
            "effective_sample_size_min": float(np.nanmin(effective_sample_size)),
            "effective_sample_size_median": float(np.nanmedian(effective_sample_size)),
            "effective_sample_size_per_second_min": float(
                np.nanmin(effective_sample_size) / sampling_seconds
            ),
            "autocorrelation_time_median": float(
                np.nanmedian(diagnostics.integrated_autocorrelation_time)
            ),
            "autocorrelation_time_max": float(
                np.nanmax(diagnostics.integrated_autocorrelation_time)
            ),
            "posterior_std_mean_deg": float(np.mean(posterior_std_degrees)),
            "posterior_std_max_deg": float(np.max(posterior_std_degrees)),
            "fraction_truncated": float(diagnostics.truncated[used_vertex_indices].mean()),
            "num_used_vertices": int(used_vertex_indices.size),
        }

    # ----------------------------------------------------------------------------------------------
    def _compute_posterior_summary(
        self, results_dir: Path, used_vertex_indices: np.ndarray
    ) -> PosteriorSummary:
        """Stream over the stored chain for the axial mean and variance of the used vertices.

        The arrays have the length of all vertices; the unused ones are `nan`.
        """
        chain = open_zarr_samples(results_dir / SAMPLE_STORE_NAME)
        axial_mean, axial_variance = compute_axial_mean_and_variance(
            ColumnSelectedSampleStore(chain, used_vertex_indices), self.config.diagnostics.burn_in
        )
        num_vertices = chain.shape[1]
        return PosteriorSummary(
            axial_mean=scatter_to_vertices(axial_mean, used_vertex_indices, num_vertices),
            axial_variance=scatter_to_vertices(axial_variance, used_vertex_indices, num_vertices),
        )

    # ----------------------------------------------------------------------------------------------
    def _compute_chain_diagnostics(
        self, results_dir: Path, used_vertex_indices: np.ndarray
    ) -> ChainDiagnostics:
        """Stream over the stored chain for the effective sample size of the used vertices (`nan`
        at the others); the configured vertices are read into memory for their trace and
        autocorrelation."""
        config = self.config
        settings = config.diagnostics
        chain = open_zarr_samples(results_dir / SAMPLE_STORE_NAME)
        num_samples, num_vertices = chain.shape
        if any(index >= num_vertices for index in settings.plotted_components):
            raise ValueError(
                f"plotted_components {settings.plotted_components} must be smaller than the "
                f"number of vertices {num_vertices}."
            )
        unused_components = sorted(set(settings.plotted_components) - set(used_vertex_indices))
        if unused_components:
            raise ValueError(
                f"plotted_components {unused_components} are vertices that enter no simplex "
                "(see `compute_used_vertex_mask`); choose used vertices."
            )
        indices = np.array(settings.plotted_components, dtype=np.int64)
        result = compute_axial_effective_sample_size(
            ColumnSelectedSampleStore(chain, used_vertex_indices),
            settings.max_lag,
            settings.burn_in,
        )
        traces = np.empty((num_samples, 0))
        autocorrelation = np.empty((settings.max_lag + 1, 0))
        if indices.size > 0:
            traces = np.asarray(chain.get_orthogonal_selection((slice(None), indices)))
            autocorrelation = compute_axial_autocorrelation(
                traces, settings.max_lag, settings.burn_in
            )
        return ChainDiagnostics(
            effective_sample_size=scatter_to_vertices(
                result.effective_sample_size, used_vertex_indices, num_vertices
            ),
            integrated_autocorrelation_time=scatter_to_vertices(
                result.integrated_autocorrelation_time, used_vertex_indices, num_vertices
            ),
            truncated=scatter_to_vertices(
                result.truncated, used_vertex_indices, num_vertices, fill_value=False
            ),
            component_indices=indices,
            component_traces=traces,
            component_autocorrelation=autocorrelation,
        )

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
the Zarr store of the fiber angles on the simplices (`angle_samples.zarr`), which the
parametrization reads from the chain of the parameter after the sampling, interpolated to the
simplices (`compute_simplex_fiber_angles`). They are the axial posterior mean and standard
deviation, the effective sample size and autocorrelation time of every simplex, and trace and
autocorrelation of the simplices chosen in the configuration. The report only plots these results.

The simplices with the smallest effective sample size are the ones that decide whether the chain
has sampled long enough: their traces are saved and plotted next to those of the configured
simplices. With a stored Laplace approximation the report also compares the posterior standard
deviation of the chain with that of the approximation.

Classes:
    ChainDiagnosticsSettings: Burn-in and the simplices to plot traces of.
    ComputedLaplaceApproximation: The Laplace approximation computed in the run.
    StoredLaplaceApproximation: The Laplace approximation of a finished Laplace run.
    LaplaceSampleInitialState: Start the chain at a draw from the approximation.
    McmcRunConfig: Which posterior to sample, and with which sampler.
    PosteriorSummary: The axial posterior mean and standard deviation per simplex.
    ChainDiagnostics: The arrays of the chain diagnostics.
    WorstComponents: The simplices with the smallest effective sample size and their traces.
    McmcRun: The MCMC run.

Functions:
    compute_simplex_angle_chain: The chain of fiber angles on the simplices of a parameter chain.
    compute_posterior_summary: The axial posterior mean and standard deviation of a chain.
    compute_chain_diagnostics: The diagnostics of a chain.
    compute_worst_components: The simplices of the smallest effective sample size, with traces.
    compute_standard_deviation_ratio: The standard deviation of the chain over a reference one.
"""

import dataclasses
import logging
import time
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import ClassVar, override

import numpy as np
import pyvista as pv
import scipy.sparse as sp
import zarr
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
from bayes_cep.model.parametrization import FiberParametrization, compute_simplex_fiber_angles
from bayes_cep.optimization.initial_guess import (
    FileInitialGuess,
    PriorMeanInitialGuess,
    PriorSampleInitialGuess,
)
from bayes_cep.statistics.axial_error_metrics import (
    compute_absolute_axial_error_degrees,
)
from bayes_cep.statistics.axial_statistics import (
    compute_axial_data_diff,
    compute_axial_mean_and_std,
)
from bayes_cep.visualization import plot_labels
from bayes_cep.visualization.distribution_plots import ViolinPanel
from bayes_cep.visualization.line_plots import Line, LinePanel
from bayes_cep.visualization.panel_plots import plot_panels
from runs.shared.field_plots import plot_field_and_histogram
from runs.shared.inference import InferenceProblemConfig, assemble_posterior
from runs.shared.laplace_eigenpairs import LaplaceSpectrum
from runs.shared.mcmc_approximation import (
    ComputedLaplaceApproximation,
    LaplaceSampleInitialState,
    StoredLaplaceApproximation,
)
from runs.shared.posterior_summary import (
    ERROR_AGAINST_STD_PLOT_FILE_NAME,
    PosteriorSummary,
    SimplexGroundTruth,
    plot_axial_posterior_summary,
    plot_error_against_standard_deviation,
)
from runs.shared.preprocessed_data import PreprocessedData
from runs.shared.records import ArrayRecord, describe_array

EFFECTIVE_SAMPLE_SIZE_MAP_PLOT_FILE_NAME = "effective_sample_size_map.pdf"
EFFECTIVE_SAMPLE_SIZE_HISTOGRAM_PLOT_FILE_NAME = "effective_sample_size_histogram.pdf"
POSTERIOR_MEAN_PLOT_FILE_NAME = "posterior_mean.pdf"
POSTERIOR_STD_PLOT_FILE_NAME = "posterior_std.pdf"
TRACES_PLOT_FILE_NAME = "traces.pdf"
WORST_TRACES_PLOT_FILE_NAME = "traces_worst.pdf"
VIOLINS_PLOT_FILE_NAME = "violins_effective_sample_size_and_error.pdf"
STANDARD_DEVIATION_RATIO_MAP_PLOT_FILE_NAME = "std_ratio_map.pdf"
STANDARD_DEVIATION_RATIO_HISTOGRAM_PLOT_FILE_NAME = "std_ratio_histogram.pdf"
AUTOCORRELATION_PLOT_FILE_NAME = "autocorrelation.pdf"
SAMPLER_LOG_FILE_NAME = "sampler.log"
ANGLE_SAMPLE_STORE_NAME = "angle_samples.zarr"


# ==================================================================================================
@dataclass(frozen=True)
class ChainDiagnosticsSettings:
    """Settings of the chain diagnostics.

    Attributes:
        burn_in (int): Number of leading samples discarded from all diagnostics. The traces still
            show the whole chain, with the burn-in marked.
        plotted_components (tuple[int, ...]): Simplices whose trace and autocorrelation function
            are plotted: none (`()`), one or several. The effective sample size is always computed
            for all simplices.
        num_worst_components (int): Number of simplices of the smallest effective sample size whose
            traces are saved and plotted, at least 1.
    """

    burn_in: int
    plotted_components: tuple[int, ...]
    num_worst_components: int

    def __post_init__(self) -> None:
        if self.burn_in < 0:
            raise ValueError(f"burn_in must be non-negative, got {self.burn_in}.")
        if self.num_worst_components < 1:
            raise ValueError(
                f"num_worst_components must be at least 1, got {self.num_worst_components}."
            )
        if any(index < 0 for index in self.plotted_components):
            raise ValueError(
                f"plotted_components must be non-negative, got {self.plotted_components}."
            )
        if len(set(self.plotted_components)) != len(self.plotted_components):
            raise ValueError(f"plotted_components must be unique, got {self.plotted_components}.")


# ==================================================================================================
@dataclass(frozen=True)
class WorstComponents(ArrayRecord):
    """The simplices of the smallest effective sample size and their chains.

    Attributes:
        indices (np.ndarray): The simplices, by increasing effective sample size, shape
            `(num_components,)`.
        traces (np.ndarray): Angle chain [rad] of these simplices over the whole chain, shape
            `(num_samples, num_components)`.
    """

    FILE_NAMES: ClassVar[Mapping[str, str]] = {
        "indices": "worst_component_indices.npy",
        "traces": "worst_component_traces.npy",
    }

    indices: np.ndarray
    traces: np.ndarray


# ==================================================================================================
@dataclass(frozen=True)
class McmcRunConfig(RunConfig):
    r"""Which posterior to sample, and with which sampler.

    Attributes:
        problem (InferenceProblemConfig): The data and the model of the posterior.
        initial_state (PriorMeanInitialGuess | PriorSampleInitialGuess | FileInitialGuess |
            ChainStateInitialGuess | LaplaceSampleInitialState): Where the chain starts: the prior
            mean, a draw from the prior (its own seed, which must differ from that of a synthetic
            ground truth of the same prior), the `.npy` file of a state, a parameter vector per
            vertex (e.g. `map_estimate.npy` of a MAP run of the same problem), a state of a stored
            chain of the same posterior (e.g. the last one), or a draw from the approximation.
        sampler (PcnSettings | MalaSettings | HmcSettings): The sampling algorithm (by the type of
            the settings), its step width and the sample storage; HMC with its trajectory.
        approximation (ComputedLaplaceApproximation | StoredLaplaceApproximation | None): Gaussian
            approximation of the posterior that proposes (pCN) or preconditions (MALA, HMC), or
            `None` for the prior.
        diagnostics (ChainDiagnosticsSettings): Burn-in, plotted simplices and number of worst
            simplices of the chain diagnostics.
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
        if isinstance(self.initial_state, LaplaceSampleInitialState) and self.approximation is None:
            raise ValueError("A start drawn from the approximation needs an approximation.")


# ==================================================================================================
@dataclass(frozen=True)
class ChainDiagnostics(ArrayRecord):
    """The arrays of the chain diagnostics.

    Attributes:
        effective_sample_size (np.ndarray): Split-chain effective sample size per simplex, shape
            `(num_simplices,)`; the number of samples for a constant simplex.
        component_indices (np.ndarray): The plotted simplices, shape `(num_components,)`.
        component_traces (np.ndarray): Angle samples [rad] of these simplices over the whole chain,
            shape `(num_samples, num_components)`.
        component_autocorrelation (np.ndarray): Axial autocorrelation after the burn-in, shape
            `(num_lags, num_components)`, all lags of a half-chain.
    """

    FILE_NAMES: ClassVar[Mapping[str, str]] = {
        "effective_sample_size": "effective_sample_size.npy",
        "component_indices": "component_indices.npy",
        "component_traces": "component_traces.npy",
        "component_autocorrelation": "component_autocorrelation.npy",
    }

    effective_sample_size: np.ndarray
    component_indices: np.ndarray
    component_traces: np.ndarray
    component_autocorrelation: np.ndarray


# ==================================================================================================
class McmcRun(Run[McmcRunConfig]):
    """Sample the posterior of the preprocessed data, from the configured initial state."""

    config_type = McmcRunConfig
    outputs = {
        SAMPLE_STORE_NAME: "MCMC chain (zarr store, one sample per row).",
        ANGLE_SAMPLE_STORE_NAME: "The fiber angles [rad] of the chain on the simplices (zarr "
        "store), read from the interpolated parameter by the parametrization.",
        **PosteriorSummary.describe_files(
            {
                "axial_mean": "Axial posterior mean angle [rad] per simplex, after the burn-in.",
                "axial_std": "Axial posterior standard deviation [rad] per simplex "
                "(sqrt(-2 ln(R))/2, with R the length of the mean resultant of the doubled "
                "angles), after the burn-in.",
            }
        ),
        **SimplexGroundTruth.describe_files(
            {"angles": "The ground-truth fiber angle [rad] per simplex, as an estimate is read."}
        ),
        **ChainDiagnostics.describe_files(
            {
                "effective_sample_size": "Split-chain effective sample size per simplex.",
                "component_indices": "Simplices of the trace and autocorrelation plots.",
                "component_traces": "Angle chain of these simplices.",
                "component_autocorrelation": "Axial autocorrelation of these simplices.",
            }
        ),
        **WorstComponents.describe_files(
            {
                "indices": "Simplices of the smallest effective sample size, smallest first.",
                "traces": "Angle chain of these simplices.",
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
        """Plot the summary and the diagnostics of the chain from the files of a finished run."""
        plots = directory.plots_path
        plots.mkdir(parents=True, exist_ok=True)
        results = directory.results_path
        metrics = directory.read_metrics()
        diagnostics = ChainDiagnostics.load(results)
        summary = PosteriorSummary.load(results)
        ground_truth = SimplexGroundTruth.load(results).angles
        mesh = load_pyvista_mesh(self.project.resolve_path(self.config.problem.mesh_path))

        self._plot_posterior(mesh, ground_truth, summary, metrics, plots)
        self._plot_chain_diagnostics(mesh, diagnostics, metrics, plots)
        self._plot_violins(summary, diagnostics, ground_truth, plots / VIOLINS_PLOT_FILE_NAME)
        worst = WorstComponents.load(results)
        self._plot_traces(worst.indices, worst.traces, plots / WORST_TRACES_PLOT_FILE_NAME)
        self._plot_configured_components(diagnostics, plots)

    def _plot_posterior(
        self,
        mesh: pv.DataSet,
        ground_truth: np.ndarray,
        summary: PosteriorSummary,
        metrics: Metrics,
        plots: Path,
    ) -> None:
        """The posterior mean and standard deviation, the error against the standard deviation and
        the standard deviation against that of a stored Laplace approximation."""
        plot_axial_posterior_summary(
            mesh,
            ground_truth,
            summary,
            plots,
            mean_title="Posterior mean",
            mean_file_name=POSTERIOR_MEAN_PLOT_FILE_NAME,
            std_title="Axial posterior standard deviation, mean "
            f"{metrics['posterior_std_mean_deg']:.3g} deg",
            std_file_name=POSTERIOR_STD_PLOT_FILE_NAME,
        )
        plot_error_against_standard_deviation(
            summary, ground_truth, plots / ERROR_AGAINST_STD_PLOT_FILE_NAME
        )
        self._plot_standard_deviation_ratio(mesh, summary, plots)

    @staticmethod
    def _plot_chain_diagnostics(
        mesh: pv.DataSet, diagnostics: ChainDiagnostics, metrics: Metrics, plots: Path
    ) -> None:
        """The effective sample size as a map and as a histogram."""
        plot_field_and_histogram(
            mesh,
            diagnostics.effective_sample_size,
            f"Effective sample size, minimum {metrics['effective_sample_size_min']:.3g}",
            "Effective sample size",
            plots / EFFECTIVE_SAMPLE_SIZE_MAP_PLOT_FILE_NAME,
            plots / EFFECTIVE_SAMPLE_SIZE_HISTOGRAM_PLOT_FILE_NAME,
        )

    def _plot_configured_components(self, diagnostics: ChainDiagnostics, plots: Path) -> None:
        """The traces and the autocorrelation of the simplices of the configuration, if any."""
        if diagnostics.component_indices.size == 0:
            return
        self._plot_traces(
            diagnostics.component_indices,
            diagnostics.component_traces,
            plots / TRACES_PLOT_FILE_NAME,
        )
        labels = [rf"$\alpha_{{{index}}}$" for index in diagnostics.component_indices]
        autocorrelation = diagnostics.component_autocorrelation
        lags = np.arange(autocorrelation.shape[0], dtype=np.float64)
        line_panel = LinePanel(
            [
                Line(lags, function, label)
                for function, label in zip(autocorrelation.T, labels, strict=True)
            ],
            title="Axial autocorrelation after the burn-in",
            x_label="Lag",
            y_label="Autocorrelation",
            horizontal_lines={"": 0.0},
        )
        plot_panels([line_panel], plots / AUTOCORRELATION_PLOT_FILE_NAME)

    @staticmethod
    def _plot_violins(
        summary: PosteriorSummary,
        diagnostics: ChainDiagnostics,
        ground_truth: np.ndarray,
        path: Path,
    ) -> None:
        """Violins over the simplices: the effective sample size, and the absolute axial error of
        the posterior mean against the ground truth."""
        posterior_mean_error = compute_absolute_axial_error_degrees(
            compute_axial_data_diff(summary.axial_mean, ground_truth)
        )
        panels = [
            ViolinPanel(
                [diagnostics.effective_sample_size],
                ["Chain"],
                y_label="Effective sample size",
                title="Effective sample size",
                y_scale="log",
            ),
            ViolinPanel(
                [posterior_mean_error],
                ["Posterior mean"],
                y_label=plot_labels.ABSOLUTE_AXIAL_ERROR,
                title="Axial error",
                lower_bound=0.0,
                upper_bound=90.0,
            ),
        ]
        plot_panels(panels, path, max_num_columns=2, panel_size=(5.0, 4.5))

    def _plot_traces(self, indices: np.ndarray, traces: np.ndarray, path: Path) -> None:
        """One panel per simplex: its chain over all samples, with the end of the burn-in."""
        sample_indices = np.arange(traces.shape[0], dtype=np.float64)
        burn_in_line = {"End of burn-in": float(self.config.diagnostics.burn_in)}
        panels = [
            LinePanel(
                [Line(sample_indices, trace)],
                x_label="Sample" if column == len(indices) - 1 else "",
                y_label=rf"$\alpha_{{{index}}}$ [rad]",
                vertical_lines=burn_in_line,
            )
            for column, (trace, index) in enumerate(zip(traces.T, indices, strict=True))
        ]
        plot_panels(panels, path, max_num_columns=1, panel_size=(8.0, 2.2))

    def _plot_standard_deviation_ratio(
        self, mesh: pv.DataSet, summary: PosteriorSummary, plots: Path
    ) -> None:
        """Map and histogram of the standard deviation of the chain over that of the Laplace run
        of a stored approximation; nothing for another approximation, or a Laplace run without
        its summary."""
        approximation = self.config.approximation
        if not isinstance(approximation, StoredLaplaceApproximation):
            return
        laplace_std_path = (
            self.project.resolve_path(approximation.laplace_path)
            / PosteriorSummary.FILE_NAMES["axial_std"]
        )
        if not laplace_std_path.is_file():
            return
        ratio = compute_standard_deviation_ratio(summary.axial_std, np.load(laplace_std_path))
        median = float(np.nanmedian(ratio))
        plot_field_and_histogram(
            mesh,
            ratio,
            "Posterior standard deviation of the chain over the Laplace approximation, "
            f"median {median:.2f}",
            plot_labels.STANDARD_DEVIATION_RATIO,
            plots / STANDARD_DEVIATION_RATIO_MAP_PLOT_FILE_NAME,
            plots / STANDARD_DEVIATION_RATIO_HISTOGRAM_PLOT_FILE_NAME,
            cmap="coolwarm",
            clim=(0.0, 2.0),
        )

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
        logger.info(f"      {describe_array('initial state', initial_state)}")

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
            parameter_chain = ZarrStorage.open_samples(directory.results_path / SAMPLE_STORE_NAME)
            chain = compute_simplex_angle_chain(
                parameter_chain,
                config.problem.parametrization,
                assembled.vertex_to_simplex_matrix,
                directory.results_path / ANGLE_SAMPLE_STORE_NAME,
            )
            summary = compute_posterior_summary(chain, config.diagnostics.burn_in, chain.chunks[0])
            summary.save(directory.results_path)
            SimplexGroundTruth(assembled.ground_truth_simplex_angles).save(directory.results_path)
        posterior_std_degrees = np.degrees(summary.axial_std)
        logger.info(f"      {describe_array('axial posterior std [deg]', posterior_std_degrees)}")
        with steps.step("Computing the chain diagnostics"):
            diagnostics = compute_chain_diagnostics(chain, config.diagnostics)
            diagnostics.save(directory.results_path)
            compute_worst_components(
                chain, diagnostics.effective_sample_size, config.diagnostics.num_worst_components
            ).save(directory.results_path)
        effective_sample_size = diagnostics.effective_sample_size
        # The integrated autocorrelation time in samples: those of the two half-chains over the ESS
        num_half_chain_samples = 2 * ((config.num_samples - config.diagnostics.burn_in) // 2)
        autocorrelation_time = num_half_chain_samples / effective_sample_size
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
            "autocorrelation_time_median": float(np.nanmedian(autocorrelation_time)),
            "autocorrelation_time_max": float(np.nanmax(autocorrelation_time)),
            "posterior_std_mean_deg": float(np.mean(posterior_std_degrees)),
            "posterior_std_max_deg": float(np.max(posterior_std_degrees)),
        }

    def _build_initial_state(
        self, log_posterior: LogPosterior, approximation: LowRankGaussianMeasure | None
    ) -> NDArray[np.float64]:
        """Build the state the chain starts at, a parameter vector."""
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


def compute_simplex_angle_chain(
    parameter_chain: zarr.Array,
    parametrization: FiberParametrization,
    vertex_to_simplex_matrix: sp.csr_array,
    store_path: Path,
) -> zarr.Array:
    """The chain of fiber angles on the simplices of a chain of parameter vectors.

    The parameter is interpolated to the simplices and read as angles there by the parametrization
    (`compute_simplex_fiber_angles`), block by block (the chain never has to fit in memory), into a
    new Zarr store with the chunks of the chain along the samples, so that the diagnostics, which
    read the angles of a block of simplices over all samples, work unchanged.

    Args:
        parameter_chain (zarr.Array): The samples of the parameter, shape
            `(num_samples, num_components * num_vertices)`.
        parametrization (FiberParametrization): Reads the angles from the parameter.
        vertex_to_simplex_matrix (sp.csr_array): Interpolation of one component from the vertices
            to the simplices, shape `(num_simplices, num_vertices)`.
        store_path (Path): Directory of the new store.

    Returns:
        zarr.Array: The angles [rad], shape `(num_samples, num_simplices)`.
    """
    num_samples = parameter_chain.shape[0]
    num_simplices = vertex_to_simplex_matrix.shape[0]
    sample_chunk = parameter_chain.chunks[0]
    angle_chain = zarr.create_array(
        store=store_path,
        shape=(num_samples, num_simplices),
        chunks=(sample_chunk, min(parameter_chain.chunks[1], num_simplices)),
        dtype=np.float64,
    )
    for first in range(0, num_samples, sample_chunk):
        angle_chain[first : first + sample_chunk] = compute_simplex_fiber_angles(
            np.asarray(parameter_chain[first : first + sample_chunk], dtype=np.float64),
            parametrization,
            vertex_to_simplex_matrix,
        )
    return angle_chain


def compute_posterior_summary(
    chain: SampleArray, burn_in: int, block_size: int
) -> PosteriorSummary:
    """Stream over a chain for the axial mean and standard deviation.

    Args:
        chain (SampleArray): Angle samples [rad], shape `(num_samples, num_simplices)`, in memory or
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
    """Stream over a chain for the effective sample size of all simplices; the configured simplices
    are read into memory for their trace and autocorrelation.

    Args:
        chain (SampleArray): Angle samples [rad], shape `(num_samples, num_simplices)`.
        settings (ChainDiagnosticsSettings): Burn-in and plotted simplices.

    Returns:
        ChainDiagnostics: The diagnostics.

    Raises:
        ValueError: If a plotted simplex is not a simplex of the chain.
    """
    num_simplices = chain.shape[1]
    if any(index >= num_simplices for index in settings.plotted_components):
        raise ValueError(
            f"plotted_components {settings.plotted_components} must be smaller than the "
            f"number of simplices {num_simplices}."
        )
    indices = np.array(settings.plotted_components, dtype=np.int64)
    effective_sample_size = compute_axial_effective_sample_size([chain], burn_in=settings.burn_in)
    traces = np.empty((chain.shape[0], 0))
    autocorrelation = np.empty((0, 0))
    if indices.size > 0:
        traces = np.asarray(read_columns(chain, 0, indices))
        autocorrelation = compute_axial_autocorrelation(
            [chain], burn_in=settings.burn_in, vertex_indices=indices
        )
    return ChainDiagnostics(
        effective_sample_size=effective_sample_size,
        component_indices=indices,
        component_traces=traces,
        component_autocorrelation=autocorrelation,
    )


def compute_worst_components(
    chain: SampleArray, effective_sample_size: NDArray[np.float64], num_components: int
) -> WorstComponents:
    """The simplices of the smallest effective sample size, with their whole chains.

    Args:
        chain (SampleArray): Angle samples [rad], shape `(num_samples, num_simplices)`.
        effective_sample_size (np.ndarray): Effective sample size per simplex, shape
            `(num_simplices,)`; a simplex without a defined value (`nan`) comes last.
        num_components (int): Number of simplices, at most the number of simplices of the chain.

    Returns:
        WorstComponents: The simplices by increasing effective sample size, and their chains.

    Raises:
        ValueError: If `num_components` is not in `[1, num_simplices]` or the effective sample size
            has not one entry per simplex.
    """
    num_simplices = chain.shape[1]
    if effective_sample_size.shape != (num_simplices,):
        raise ValueError(
            f"The effective sample size has shape {effective_sample_size.shape}, the chain "
            f"{num_simplices} simplices."
        )
    if not 1 <= num_components <= num_simplices:
        raise ValueError(f"num_components must be in [1, {num_simplices}], got {num_components}.")
    indices = np.argsort(effective_sample_size, kind="stable")[:num_components].astype(np.int64)
    return WorstComponents(indices=indices, traces=np.asarray(read_columns(chain, 0, indices)))


def compute_standard_deviation_ratio(
    standard_deviation: NDArray[np.float64], reference_standard_deviation: NDArray[np.float64]
) -> NDArray[np.float64]:
    """The standard deviation per simplex over a reference one, `nan` where that is zero.

    Args:
        standard_deviation (np.ndarray): E.g. that of a chain, shape `(num_simplices,)`.
        reference_standard_deviation (np.ndarray): E.g. that of the Laplace approximation, same
            shape.

    Returns:
        np.ndarray: The ratio, shape `(num_simplices,)`.

    Raises:
        ValueError: If the shapes differ.
    """
    if standard_deviation.shape != reference_standard_deviation.shape:
        raise ValueError(
            f"The standard deviations have shapes {standard_deviation.shape} and "
            f"{reference_standard_deviation.shape}."
        )
    ratio = np.full(standard_deviation.shape, np.nan)
    np.divide(
        standard_deviation,
        reference_standard_deviation,
        out=ratio,
        where=reference_standard_deviation > 0.0,
    )
    return ratio

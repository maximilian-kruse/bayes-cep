"""MAP estimation run: maximize the posterior of the preprocessed data.

The run reads the data of a preprocessing run (see
[`InferenceProblemConfig`][runs.shared.inference.InferenceProblemConfig]) and does nothing but the
optimization, started at the prior mean, at a draw from the prior or at a stored state. The ground
truth in the data is used for the error metrics only.

With a `split` the run is one fold of a cross-validation of the prior parameters: it leaves out
one fold of the observations, maximizes the posterior of the others and predicts the activation
times at the held-out vertices. That score does not use the ground truth, so it is available for
real data as well. A study sweeps the prior parameters and the folds;
`scripts/postprocess/prior_selection_study.py` averages the score over the folds.

Classes:
    MapRunConfig: Which posterior to maximize, with which optimizer, and optionally which fold of
        the observations to hold out.
    MapResults: The arrays a MAP run writes.
    MapErrors: The errors of the estimate at the vertices, which the plots of the studies read.
    HeldOutResiduals: The residuals a run with a held-out fold writes.
    MapRun: The MAP estimation run.

Functions:
    build_initial_guess: Build the start of an optimization, resolving the path of a file.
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
from ls_bayesian.posterior.interfaces import GaussianPrior
from numpy.typing import NDArray
from pystuds import Project
from pystuds.config import RunConfig
from pystuds.directories import RunDirectory
from pystuds.run import Metrics, Run, StepReporter

from bayes_cep.mesh.io import load_pyvista_mesh
from bayes_cep.mesh.topology import get_triangle_connectivity
from bayes_cep.model.eikonal_map import EikonalParameterToSolutionMap
from bayes_cep.optimization.initial_guess import (
    FileInitialGuess,
    PriorMeanInitialGuess,
    PriorSampleInitialGuess,
)
from bayes_cep.optimization.strategies import CMLBFGSStrategy
from bayes_cep.prior_calibration.cross_validation import (
    HeldOutSplitSettings,
    compute_gaussian_negative_log_predictive,
)
from bayes_cep.statistics.axial_error_metrics import (
    ERROR_THRESHOLDS_DEGREES,
    compute_axial_error_metrics,
    compute_empirical_cdf,
    compute_skill_score,
)
from bayes_cep.statistics.axial_statistics import compute_axial_data_diff
from bayes_cep.visualization import plot_labels
from bayes_cep.visualization.distribution_plots import ViolinPanel
from bayes_cep.visualization.histogram_plots import HistogramPanel
from bayes_cep.visualization.line_plots import Line, LinePanel
from bayes_cep.visualization.mesh_plots import FieldPanel, build_axial_angle_panel, plot_fields
from bayes_cep.visualization.panel_plots import plot_panels
from runs.shared.inference import AssembledPosterior, InferenceProblemConfig, assemble_posterior
from runs.shared.preprocessed_data import PreprocessedData
from runs.shared.records import ArrayRecord, describe_array

TRUTH_VS_ESTIMATE_PLOT_FILE_NAME = "truth_vs_estimate.pdf"
DIFFERENCE_PLOT_FILE_NAME = "difference_to_truth.pdf"
ERROR_CDF_PLOT_FILE_NAME = "error_cdf.pdf"
OPTIMIZATION_HISTORY_PLOT_FILE_NAME = "optimization_history.pdf"
LOSS_VS_TRUTH_PLOT_FILE_NAME = "loss_vs_truth.pdf"
ERROR_DISTRIBUTION_PLOT_FILE_NAME = "error_distributions.pdf"
RESIDUAL_HISTOGRAM_PLOT_FILE_NAME = "heldout_residuals.pdf"
OPTIMIZER_LOG_FILE_NAME = "optimizer.log"


# ==================================================================================================
@dataclass(frozen=True)
class MapRunConfig(RunConfig):
    """Which posterior to maximize, with which optimizer, and optionally which fold to hold out.

    Attributes:
        problem (InferenceProblemConfig): The data and the model of the posterior.
        optimizer (CMLBFGSStrategy): L-BFGS in the Cameron-Martin geometry of the prior, with its
            line search.
        initial_guess (PriorMeanInitialGuess | PriorSampleInitialGuess | FileInitialGuess): Where
            the optimization starts. A relative path of a file is relative to the project root.
        split (HeldOutSplitSettings | None): The fold of the observations that is held out: the
            likelihood uses only the others, and the run predicts the held-out ones. `None` uses
            all observations.
    """

    problem: InferenceProblemConfig
    optimizer: CMLBFGSStrategy
    initial_guess: PriorMeanInitialGuess | PriorSampleInitialGuess | FileInitialGuess
    split: HeldOutSplitSettings | None


# ==================================================================================================
@dataclass(frozen=True)
class MapResults(ArrayRecord):
    """The arrays a MAP run writes.

    Attributes:
        estimate (np.ndarray): MAP estimate of the fiber angle [rad] per vertex.
        loss_history (np.ndarray): Loss at the initial guess and at every accepted optimizer
            iterate, shape `(num_iterations + 1,)`.
        gradient_norm_history (np.ndarray): Gradient norm (in the Cameron-Martin norm) at the
            initial guess and at every accepted iterate, same shape.
    """

    FILE_NAMES: ClassVar[Mapping[str, str]] = {
        "estimate": "map_estimate.npy",
        "loss_history": "map_loss_history.npy",
        "gradient_norm_history": "map_gradient_norm_history.npy",
    }

    estimate: np.ndarray
    loss_history: np.ndarray
    gradient_norm_history: np.ndarray


@dataclass(frozen=True)
class MapErrors(ArrayRecord):
    """The errors of the MAP estimate and of the prior mean against the ground truth, per vertex,
    as the plots of the studies need them (a violin or a distribution function of the errors of
    the best runs, with the prior mean as the baseline).

    They are stored in single precision: the metrics in the run table are computed in double
    precision, and these arrays only feed plots.

    Attributes:
        axial_error (np.ndarray): Signed axial difference `estimate - ground truth` [rad] at the
            used vertices (`EikonalParameterToSolutionMap.used_vertex_mask`), shape
            `(num_used_vertices,)`.
        activation_time_error (np.ndarray): Activation time of the estimate minus that of the
            ground truth at every vertex, shape `(num_vertices,)`.
        prior_mean_axial_error (np.ndarray): The same as `axial_error` for the prior mean.
        prior_mean_activation_time_error (np.ndarray): The same as `activation_time_error` for the
            prior mean. The prior mean belongs to the data, so it is the same in all runs on the
            same data.
    """

    FILE_NAMES: ClassVar[Mapping[str, str]] = {
        "axial_error": "axial_error.npy",
        "activation_time_error": "activation_time_error.npy",
        "prior_mean_axial_error": "prior_mean_axial_error.npy",
        "prior_mean_activation_time_error": "prior_mean_activation_time_error.npy",
    }

    axial_error: np.ndarray
    activation_time_error: np.ndarray
    prior_mean_axial_error: np.ndarray
    prior_mean_activation_time_error: np.ndarray


@dataclass(frozen=True)
class HeldOutResiduals(ArrayRecord):
    """The arrays a MAP run with a held-out fold writes in addition.

    Attributes:
        heldout_residuals (np.ndarray): Predicted minus observed activation time at the held-out
            observations, shape `(num_heldout,)`.
        training_residuals (np.ndarray): The same at the training observations, shape
            `(num_training,)`.
    """

    FILE_NAMES: ClassVar[Mapping[str, str]] = {
        "heldout_residuals": "heldout_residuals.npy",
        "training_residuals": "training_residuals.npy",
    }

    heldout_residuals: np.ndarray
    training_residuals: np.ndarray


def build_initial_guess(
    initial_guess: PriorMeanInitialGuess | PriorSampleInitialGuess | FileInitialGuess,
    project: Project,
    prior: GaussianPrior,
) -> NDArray[np.float64]:
    """Build the start of an optimization, one angle [rad] per vertex.

    Args:
        initial_guess (PriorMeanInitialGuess | PriorSampleInitialGuess | FileInitialGuess): The
            configured strategy.
        project (Project): The project that a relative file path refers to.
        prior (GaussianPrior): The prior of the posterior that is optimized.

    Returns:
        np.ndarray: The initial guess.
    """
    if isinstance(initial_guess, FileInitialGuess):
        initial_guess = dataclasses.replace(
            initial_guess, path=project.resolve_path(initial_guess.path)
        )
    return initial_guess.build(prior)


# ==================================================================================================
class MapRun(Run[MapRunConfig]):
    """Compute the MAP estimate of the posterior of the preprocessed data."""

    config_type = MapRunConfig
    outputs = {
        **MapResults.describe_files(
            {
                "estimate": "MAP estimate of the fiber angle [rad] per vertex.",
                "loss_history": "Loss at the initial guess and at every accepted optimizer "
                "iterate.",
                "gradient_norm_history": "Gradient norm at the initial guess and at every "
                "accepted optimizer iterate.",
            }
        ),
        **MapErrors.describe_files(
            {
                "axial_error": "Signed axial difference to the ground truth [rad] at the used "
                "vertices (single precision).",
                "activation_time_error": "Activation time of the estimate minus that of the "
                "ground truth at every vertex (single precision).",
                "prior_mean_axial_error": "Signed axial difference of the prior mean to the "
                "ground truth [rad] at the used vertices (single precision).",
                "prior_mean_activation_time_error": "Activation time of the prior mean minus that "
                "of the ground truth at every vertex (single precision).",
            }
        ),
        **HeldOutResiduals.describe_files(
            {
                "heldout_residuals": "Predicted minus observed activation time at the held-out "
                "observations (only with a held-out fold).",
                "training_residuals": "The same at the training observations (only with a "
                "held-out fold).",
            }
        ),
    }
    optional_outputs = frozenset(HeldOutResiduals.FILE_NAMES.values())

    @override
    def input_files(self) -> list[Path]:
        files = self.config.problem.input_files(self.project)
        if isinstance(self.config.initial_guess, FileInitialGuess):
            files.append(self.project.resolve_path(self.config.initial_guess.path))
        return files

    @override
    def report(self, directory: RunDirectory) -> None:
        problem = self.config.problem
        plots = directory.plots_path
        plots.mkdir(exist_ok=True)
        metrics = directory.read_metrics()
        data = PreprocessedData.load(self.project.resolve_path(problem.data_dir))
        results = MapResults.load(directory.results_path)
        mesh = load_pyvista_mesh(self.project.resolve_path(problem.mesh_path))
        to_simplices = problem.interpolation.assemble_matrix(
            mesh.points, get_triangle_connectivity(mesh)
        )

        plot_fields(
            [
                build_axial_angle_panel(mesh, data.ground_truth, "Ground truth"),
                build_axial_angle_panel(mesh, results.estimate, plot_labels.MAP_ESTIMATE),
            ],
            plots / TRUTH_VS_ESTIMATE_PLOT_FILE_NAME,
        )
        difference = compute_axial_data_diff(
            to_simplices @ results.estimate, to_simplices @ data.ground_truth
        )
        # The absolute error: the sign of an axial difference is not defined near 90 degrees
        error_degrees = np.degrees(np.abs(difference))
        field_panel = FieldPanel(
            mesh,
            error_degrees,
            f"|MAP - ground truth|, mean {metrics['error_mean_deg']:.3g} deg, "
            f"Median {metrics['error_median_deg']:.3g} deg",
            "absolute axial error [deg]",
            clim=(0.0, 90.0),
        )
        plot_fields([field_panel], plots / DIFFERENCE_PLOT_FILE_NAME)
        sorted_error, fraction = compute_empirical_cdf(error_degrees)
        lines = [Line(sorted_error, fraction)]
        line_panel = LinePanel(
            lines,
            x_label=plot_labels.ABSOLUTE_AXIAL_ERROR,
            y_label="Fraction of simplices below",
            vertical_lines={
                f"{threshold:g} deg": float(threshold) for threshold in ERROR_THRESHOLDS_DEGREES
            },
        )
        plot_panels([line_panel], plots / ERROR_CDF_PLOT_FILE_NAME)
        iterations = np.arange(results.loss_history.size, dtype=np.float64)
        histories = (
            (results.loss_history, plot_labels.LOSS_AT_ITERATE),
            (results.gradient_norm_history, plot_labels.GRADIENT_NORM_AT_ITERATE),
        )
        history_panels = [
            LinePanel(
                [Line(iterations, history, None, "o-")],
                x_label=plot_labels.ITERATION,
                y_label=label,
                log_y=True,
            )
            for history, label in histories
        ]
        plot_panels(
            history_panels,
            plots / OPTIMIZATION_HISTORY_PLOT_FILE_NAME,
            max_num_columns=2,
            panel_size=(5.0, 4.0),
        )
        self._plot_loss_against_truth(metrics, plots / LOSS_VS_TRUTH_PLOT_FILE_NAME)
        self._plot_error_distributions(
            MapErrors.load(directory.results_path),
            data,
            plots / ERROR_DISTRIBUTION_PLOT_FILE_NAME,
        )
        if self.config.split is not None:
            residuals = HeldOutResiduals.load(directory.results_path)
            histogram_panel = HistogramPanel(
                residuals.heldout_residuals,
                "predicted minus observed arrival time",
                "held-out observations",
            )
            plot_panels([histogram_panel], plots / RESIDUAL_HISTOGRAM_PLOT_FILE_NAME)

    @staticmethod
    def _plot_loss_against_truth(metrics: Metrics, path: Path) -> None:
        """The loss of the estimate and of the ground truth under the same posterior, as a whole and
        split into its likelihood and prior part.

        A ground truth with the lower loss means that the optimizer stopped above it (a local
        minimum or the iteration cap); with the higher loss, that the posterior prefers the
        estimate.
        """
        positions = np.arange(3.0)
        estimate_losses = np.array(
            [metrics["loss_final"], metrics["loss_final_likelihood"], metrics["loss_final_prior"]],
            dtype=np.float64,
        )
        truth_losses = np.array(
            [metrics["loss_truth"], metrics["loss_truth_likelihood"], metrics["loss_truth_prior"]],
            dtype=np.float64,
        )
        panel = LinePanel(
            [
                Line(positions, estimate_losses, plot_labels.MAP_ESTIMATE, "o"),
                Line(positions, truth_losses, "Ground truth", "s"),
            ],
            y_label=plot_labels.LOSS,
            log_y=True,
            x_tick_labels=("Total", "Likelihood part", "Prior part"),
        )
        plot_panels([panel], path)

    @staticmethod
    def _plot_error_distributions(errors: MapErrors, data: PreprocessedData, path: Path) -> None:
        """The distribution over the vertices of the axial error, and of the arrival-time error
        at the observed and at the unobserved vertices (the latter on a scale that is linear
        within one standard deviation of the noise), of the prior mean and of the MAP estimate."""
        # The axial difference is at most pi/2 up to rounding
        axial_errors_degrees = [
            np.clip(np.degrees(np.abs(axial_error.astype(np.float64))), 0.0, 90.0)
            for axial_error in (errors.prior_mean_axial_error, errors.axial_error)
        ]
        activation_time_errors = [
            activation_time_error.astype(np.float64)
            for activation_time_error in (
                errors.prior_mean_activation_time_error,
                errors.activation_time_error,
            )
        ]
        is_observed = np.zeros(activation_time_errors[0].shape, dtype=bool)
        is_observed[data.observed_vertex_indices] = True
        labels = [plot_labels.PRIOR_MEAN, plot_labels.MAP_ESTIMATE]
        axial_panel = ViolinPanel(
            axial_errors_degrees,
            labels,
            y_label=plot_labels.ABSOLUTE_AXIAL_ERROR,
            title="Axial error at the used vertices",
            lower_bound=0.0,
            upper_bound=90.0,
        )
        activation_time_panel = ViolinPanel(
            [error[is_observed] for error in activation_time_errors],
            labels,
            second_values=[error[~is_observed] for error in activation_time_errors],
            series_labels=("Observed", "Unobserved"),
            y_label=plot_labels.ACTIVATION_TIME_ERROR,
            title="Arrival-time error",
            y_scale="symlog",
            symlog_linear_threshold=float(np.sqrt(data.noise_variance)),
        )
        plot_panels([axial_panel, activation_time_panel], path, max_num_columns=2)

    @override
    def _execute(self, directory: RunDirectory, logger: logging.Logger) -> Metrics:
        config = self.config
        steps = StepReporter(logger)
        training_positions, heldout_positions = self._split_observations(logger)
        assembled = assemble_posterior(
            config.problem, self.project, steps, logger, training_positions
        )
        optimizer_logger_settings = LoggerSettings(
            print_to_console=self.write_to_console,
            logfile_path=directory.path / OPTIMIZER_LOG_FILE_NAME,
        )
        with BaseLogger(optimizer_logger_settings, prefix="map") as optimizer_logger:
            with steps.step(f"Building the initial guess ({type(config.initial_guess).__name__})"):
                initial_guess = build_initial_guess(
                    config.initial_guess, self.project, assembled.log_posterior.prior
                )
            logger.info(f"      {describe_array('initial guess [rad]', initial_guess)}")
            with steps.step("Building the optimizer"):
                model, optimizer = config.optimizer.build(assembled.log_posterior, optimizer_logger)
            # The optimizer records the loss after each accepted step, not at its start
            initial_loss = model.evaluate_cost(initial_guess)
            initial_gradient_norm = model.evaluate_norm(model.evaluate_gradient(initial_guess))
            start_time = time.perf_counter()
            with steps.step("Running MAP estimation"):
                result = optimizer.run(initial_guess=initial_guess, model=model)
            optimization_seconds = time.perf_counter() - start_time
        outcome = "converged" if result.success else "did not converge"
        logger.info(f"      {outcome} after {result.num_iterations} iterations")
        logger.info(f"      status: {result.status_message}")
        loss_history = np.concatenate([[initial_loss], np.asarray(result.loss_history)])
        gradient_norm_history = np.concatenate(
            [[initial_gradient_norm], np.asarray(result.gradient_norm_history)]
        )
        logger.info(f"      loss: {loss_history[0]:.6e} -> {loss_history[-1]:.6e}")
        if result.num_iterations == 0:
            logger.info("      no iteration was performed, the estimate is unchanged")

        forward_map = self._build_forward_map()
        with steps.step("Evaluating the error metrics"):
            error_metrics, errors = self._compute_error_metrics(
                assembled, result.result, forward_map
            )
        heldout_metrics: dict[str, float] = {}
        if training_positions is not None and heldout_positions is not None:
            with steps.step("Predicting the held-out observations"):
                heldout_metrics = self._predict_heldout(
                    assembled,
                    forward_map.evaluate_forward(result.result),
                    training_positions,
                    heldout_positions,
                    directory,
                    logger,
                )
        logger.info(
            f"      axial error of the MAP: mean {error_metrics['error_mean_deg']:.3f} deg, "
            f"Median {error_metrics['error_median_deg']:.3f} deg"
        )
        MapResults(
            estimate=result.result,
            loss_history=loss_history,
            gradient_norm_history=gradient_norm_history,
        ).save(directory.results_path)
        errors.save(directory.results_path)
        return {
            "success": bool(result.success),
            "num_iterations": int(result.num_iterations),
            "status_message": str(result.status_message),
            "loss_initial": float(loss_history[0]),
            "loss_final": float(loss_history[-1]),
            # One minus the ratio of the final to the initial loss: the skill score of the loss
            "loss_reduction": compute_skill_score(float(loss_history[-1]), float(loss_history[0])),
            "gradient_norm_initial": float(gradient_norm_history[0]),
            "gradient_norm_final": float(gradient_norm_history[-1]),
            "seconds_optimization": optimization_seconds,
            **error_metrics,
            **heldout_metrics,
        }

    def _split_observations(
        self, logger: logging.Logger
    ) -> tuple[NDArray[np.integer], NDArray[np.integer]] | tuple[None, None]:
        """The positions of the training and the held-out observations; `None` without a split."""
        split = self.config.split
        if split is None:
            return None, None
        data = PreprocessedData.load(self.project.resolve_path(self.config.problem.data_dir))
        training_positions, heldout_positions = split.split(data.observed_vertex_indices.shape[0])
        logger.info(
            f"      fold {split.fold_index} of {split.num_folds}: {training_positions.size} "
            f"training and {heldout_positions.size} held-out observations"
        )
        return training_positions, heldout_positions

    def _build_forward_map(self) -> EikonalParameterToSolutionMap:
        """The forward map of the problem, to predict activation times of an estimate."""
        problem = self.config.problem
        return EikonalParameterToSolutionMap(
            load_pyvista_mesh(self.project.resolve_path(problem.mesh_path)),
            np.load(self.project.resolve_path(problem.basis_vectors_path)),
            problem.eikonal,
            problem.interpolation,
        )

    @staticmethod
    def _predict_heldout(
        assembled: AssembledPosterior,
        predicted: NDArray[np.float64],
        training_positions: NDArray[np.integer],
        heldout_positions: NDArray[np.integer],
        directory: RunDirectory,
        logger: logging.Logger,
    ) -> dict[str, float]:
        """Save the residuals at the training and held-out observations and score the latter."""
        data = assembled.data
        residuals = predicted[data.observed_vertex_indices] - data.observed_activation_times
        heldout_residuals = residuals[heldout_positions]
        training_residuals = residuals[training_positions]
        logger.info(f"      {describe_array('held-out residuals', heldout_residuals)}")
        HeldOutResiduals(
            heldout_residuals=heldout_residuals, training_residuals=training_residuals
        ).save(directory.results_path)
        return {
            "num_training_observations": int(training_positions.size),
            "num_heldout_observations": int(heldout_positions.size),
            "training_rmse": float(np.sqrt(np.mean(training_residuals**2))),
            "heldout_rmse": float(np.sqrt(np.mean(heldout_residuals**2))),
            "heldout_negative_log_predictive": compute_gaussian_negative_log_predictive(
                heldout_residuals, data.noise_variance
            ),
        }

    def _compute_error_metrics(
        self,
        assembled: AssembledPosterior,
        estimate: NDArray[np.float64],
        forward_map: EikonalParameterToSolutionMap,
    ) -> tuple[dict[str, float], MapErrors]:
        """Compare the estimate with the ground truth: axial error, losses and activation times.

        Returns the scalar metrics and the errors per vertex (`MapErrors`).

        The angular error is measured at the used vertices only, the ones that enter the forward
        model (`EikonalParameterToSolutionMap.used_vertex_mask`); the others are constrained by
        the prior alone.
        """
        data = assembled.data
        log_posterior = assembled.log_posterior
        used = forward_map.used_vertex_mask
        difference = compute_axial_data_diff(estimate[used], data.ground_truth[used])
        metrics = compute_axial_error_metrics(difference)
        metrics["num_used_vertices"] = int(used.sum())

        prior_mean_difference = compute_axial_data_diff(
            data.prior_mean[used], data.ground_truth[used]
        )
        prior_mean_error = np.degrees(np.abs(prior_mean_difference)).mean()
        metrics["prior_mean_error_mean_deg"] = float(prior_mean_error)
        metrics["skill_score"] = compute_skill_score(metrics["error_mean_deg"], prior_mean_error)

        # The final loss is the optimizer's own; the loss of the ground truth tells whether the
        # optimizer stopped above it (it is then in a local minimum) or below it. The prior is
        # real-valued, so the stored truth is evaluated as it is: for synthetic data it is the
        # draw from the prior itself. A patient field is only one representative of each axial
        # angle and has cuts where the representative jumps by pi, which the prior counts as
        # roughness; the same axial field on the branch of the estimate (within pi/2 of it at
        # every vertex) avoids that, but it has cuts of its own wherever the estimate is far from
        # the truth, so the total of that comparison is reported separately.
        final_likelihood = log_posterior.evaluate_likelihood_cost(estimate)
        final_prior = log_posterior.evaluate_prior_cost(estimate)
        truth_likelihood = log_posterior.evaluate_likelihood_cost(data.ground_truth)
        truth_prior = log_posterior.evaluate_prior_cost(data.ground_truth)
        truth_on_estimate_branch = estimate + compute_axial_data_diff(data.ground_truth, estimate)
        metrics["loss_final_likelihood"] = float(final_likelihood)
        metrics["loss_final_prior"] = float(final_prior)
        metrics["loss_truth"] = float(truth_likelihood + truth_prior)
        metrics["loss_truth_likelihood"] = float(truth_likelihood)
        metrics["loss_truth_prior"] = float(truth_prior)
        metrics["loss_truth_on_estimate_branch"] = float(
            log_posterior.evaluate_likelihood_cost(truth_on_estimate_branch)
            + log_posterior.evaluate_prior_cost(truth_on_estimate_branch)
        )

        true_activation_times = forward_map.evaluate_forward(data.ground_truth)
        activation_time_error = forward_map.evaluate_forward(estimate) - true_activation_times
        prior_mean_activation_time_error = (
            forward_map.evaluate_forward(data.prior_mean) - true_activation_times
        )
        is_observed = np.zeros(data.ground_truth.shape, dtype=bool)
        is_observed[data.observed_vertex_indices] = True
        metrics["activation_time_rmse_all"] = float(np.sqrt(np.mean(activation_time_error**2)))
        metrics["activation_time_rmse_observed"] = float(
            np.sqrt(np.mean(activation_time_error[is_observed] ** 2))
        )
        metrics["activation_time_rmse_unobserved"] = float(
            np.sqrt(np.mean(activation_time_error[~is_observed] ** 2))
        )
        errors = MapErrors(
            axial_error=difference.astype(np.float32),
            activation_time_error=activation_time_error.astype(np.float32),
            prior_mean_axial_error=prior_mean_difference.astype(np.float32),
            prior_mean_activation_time_error=prior_mean_activation_time_error.astype(np.float32),
        )
        return metrics, errors

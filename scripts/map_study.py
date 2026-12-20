"""Plots that summarize a MAP study: the prior grid, run comparisons and the best priors.

Reads `<study>/summary/run_table.csv` (written by `bcep-study collect`) and the run directories
of the study. The study must sweep `problem.data_dir` (over the results directories of the
preprocessing runs, one per noise model, named like `n1000_var0.001`), `problem.prior.kappa` and
`problem.prior.tau`, and may sweep initial-guess seeds. Only runs in the state `done` are used.
It writes into `<study>/summary/`:

**Over the prior grid and the runs**
- `metrics_summary.csv`: for every preprocessing run (data set) and prior, the mean, minimum and
  maximum over the initial-guess seeds of every numeric metric of the runs, and the number of runs.
  Without a seed sweep, each prior has one run, and the three statistics coincide.
- `heatmap_<data>_<metric>.pdf`: one heatmap per preprocessing run (data set) and metric over
  `kappa` (columns) and `tau` (rows), each cell the mean over the initial-guess seeds, for every
  metric in `HEATMAP_METRICS`. The loss is shown as `loss_reduction`, one minus the ratio of the
  final to the initial loss: the raw loss is that of a different posterior for every prior and
  cannot be compared across the grid. With a seed sweep, also `error_spread_deg` (largest minus
  smallest mean error over the seeds, a measure of the sensitivity to the initial guess) and
  `loss_final_min` (the smallest final loss over the seeds).
- `heatmap_<data>_heldout_negative_log_predictive.pdf` and `..._heldout_rmse.pdf` (with
  `--cv-study-dir`, the cross-validation study over the same data sets and the whole grid): the
  same heatmaps of the held-out score and of the held-out RMSE, each cell the mean over the folds.
  They need no ground truth.
- `error_bands_<data>.pdf`: for every kappa, the median axial error over tau (mean over the seeds)
  with the band between its 90th and 99th percentile: what the mean hides about the tail.
- `comparison/<data>_..._error_cdf.pdf` and `..._optimization_history.pdf`: with a seed sweep, the
  runs of all initial guesses of one prior and data set in one figure; without one, the runs of all
  priors of one data set.

**The best priors** (into `best_priors/`; the runs must have written their error arrays,
`axial_error.npy` and `activation_time_error.npy`)

The best prior of a data set is chosen in two ways, and every plot of the noise models is made for
each:
- by the ground truth: the lowest mean axial error (`error_mean_deg`, mean over the seeds);
- without the ground truth (with `--cv-study-dir`, the cross-validation study of the same data sets
  and priors): the lowest held-out negative log predictive density, averaged over the folds.

Of the runs of the best prior, the errors of all seeds are pooled in the distributions, and the
field shows the MAP estimate of the run of the lowest final loss, which is comparable between the
seeds (they optimize the same posterior) and needs no ground truth.

- `violins_<data>.pdf`: for every data set, the distribution over the vertices of the absolute
  axial error and of the arrival-time error (at the observed and at the unobserved vertices) of
  the prior mean (the baseline) and of selected priors: the center and the four corners of the grid
  of the prior parameters (independent of the results, so they show the effect of the prior across
  the grid), and those given by `--prior`.
- `seed_spread_final_loss.pdf` and `seed_spread_mean_error.pdf` (only with a seed sweep): for the
  same selected priors, the final loss and the mean error of the runs of all initial guesses, one
  panel per data set and one point per run on a vertical line (a box plot without the box), with a
  short line at the mean. The spread is the sensitivity to the initial guess; the final losses of
  different priors are those of different posteriors, so compare the lengths of the columns, not
  their heights. For the spread over the whole grid of priors, see the heatmaps above.
- `noise_models_<criterion>_violins.pdf`: the same for the best prior of each data set, in one
  plot, each next to the prior mean of its data set.
- `noise_models_<criterion>_error_cdf.pdf`: the cumulative distribution of the axial error of the
  best prior of each data set.
- `noise_models_<criterion>_fields.pdf`: the ground truth and the MAP estimate of the best prior of
  each data set on the mesh. The data sets must observe the same ground truth (the one of the
  first is shown).
- `best_priors.csv`: for every data set and criterion, the prior, its mean error and the run whose
  estimate is shown.

Usage: pixi run python scripts/map_study.py STUDY_DIR [--cv-study-dir DIR] [--prior KAPPA:TAU ...]
    [--mesh-path FILE] [--data-root DIR]

The configurations of a study that ran on a cluster may name files there. `--mesh-path` replaces
the mesh of the runs, and `--data-root` is a directory holding the preprocessing runs (`<run id>/
results`), used when the data directory of a run does not exist.
"""

import argparse
import json
from dataclasses import dataclass
from functools import partial
from pathlib import Path

import numpy as np
import pandas as pd
from pystuds.directories import CONFIG_RECORD, StudyDirectory

from bayes_cep.mesh.io import load_pyvista_mesh
from bayes_cep.mesh.topology import get_triangle_connectivity
from bayes_cep.statistics.axial_error_metrics import (
    ERROR_THRESHOLDS_DEGREES,
    compute_absolute_axial_error_degrees,
    compute_empirical_cdf,
)
from bayes_cep.statistics.axial_statistics import compute_axial_data_diff
from bayes_cep.visualization import plot_labels
from bayes_cep.visualization.distribution_plots import StripPanel, ViolinPanel
from bayes_cep.visualization.line_plots import Line, LinePanel
from bayes_cep.visualization.mesh_plots import build_axial_angle_panel, plot_fields
from bayes_cep.visualization.panel_plots import plot_panels
from runs.run_types.map import MapErrors, MapResults, MapRunConfig
from runs.shared.preprocessed_data import PreprocessedData, build_observed_mask
from runs.shared.project import PROJECT
from runs.shared.study_summary import (
    DATA_DIR_COLUMN,
    KAPPA_COLUMN,
    SEED_COLUMN,
    TAU_COLUMN,
    Prior,
    find_best_seed_run_id,
    label_data_set,
    locate_data_dir,
    name_selected_priors,
    pivot_over_prior_grid,
    plot_prior_grid,
    rank_priors,
    read_done_runs,
    read_heldout_scores,
)

# Metrics shown as heatmaps of the mean over the seeds: (column, color bar label, log scale)
HEATMAP_METRICS = (
    ("error_mean_deg", rf"Mean {plot_labels.ABSOLUTE_AXIAL_ERROR}", False),
    ("error_median_deg", "Median error [deg]", False),
    ("error_p90_deg", "90th percentile of the error [deg]", False),
    ("error_p95_deg", "95th percentile of the error [deg]", False),
    ("error_p99_deg", "99th percentile of the error [deg]", False),
    ("error_max_deg", "Maximum error [deg]", False),
    ("fraction_below_5_deg", "Fraction of simplices below 5 deg", False),
    ("fraction_below_10_deg", "Fraction of simplices below 10 deg", False),
    ("fraction_below_20_deg", "Fraction of simplices below 20 deg", False),
    ("axial_concentration", "Axial concentration", False),
    ("skill_score", "Skill score", False),
    ("activation_time_rmse_all", "Activation-time RMSE", False),
    ("activation_time_rmse_observed", "Activation-time RMSE, observed", False),
    ("activation_time_rmse_unobserved", "Activation-time RMSE, unobserved", False),
    ("loss_reduction", plot_labels.LOSS_REDUCTION, False),
    ("num_iterations", "Number of iterations", False),
)

# (file name part, column, how to reduce the seeds, color bar label, log scale)
HEATMAPS = tuple(
    (column, column, "mean", label, log_scale) for column, label, log_scale in HEATMAP_METRICS
)
# Only with a seed sweep, as they compare the runs of the seeds of one prior
SEED_HEATMAPS = (
    ("error_spread_deg", "error_mean_deg", "spread", "Spread of the mean error [deg]", False),
    ("loss_final_min", "loss_final", "min", "Smallest final loss", True),
)


def _write_heatmaps_and_comparisons(
    study: StudyDirectory, done: pd.DataFrame, arguments: argparse.Namespace
) -> None:
    """Write the heatmaps over the prior grid and the run comparisons into the summary directory."""
    has_seeds = SEED_COLUMN in done.columns
    (study.summary_dir / "comparison").mkdir(exist_ok=True)
    _write_metrics_summary(done, study.summary_dir / "metrics_summary.csv", has_seeds)

    for data_dir, data_group in done.groupby(DATA_DIR_COLUMN):
        data_label = label_data_set(Path(str(data_dir)), arguments.data_root)
        for file_part, column, reduction, label, log_scale in (
            HEATMAPS + SEED_HEATMAPS if has_seeds else HEATMAPS
        ):
            taus, kappas, values = pivot_over_prior_grid(
                data_group, column, partial(_reduce, reduction=reduction)
            )
            plot_prior_grid(
                values,
                taus,
                kappas,
                label,
                study.summary_dir / f"heatmap_{data_label}_{file_part}.pdf",
                data_label,
                log_color=log_scale,
            )

        _plot_error_bands(data_group, data_label, study.summary_dir)
        if arguments.heldout_scores is not None:
            _plot_heldout_heatmaps(
                arguments.heldout_scores[arguments.heldout_scores[DATA_DIR_COLUMN] == data_dir],
                data_label,
                study.summary_dir,
            )

    if has_seeds:
        for (data_dir, kappa, tau), group in done.groupby(
            [DATA_DIR_COLUMN, KAPPA_COLUMN, TAU_COLUMN]
        ):
            _plot_comparison(
                study,
                group.sort_values(SEED_COLUMN),
                Path(str(data_dir)),
                f"_kappa{kappa:g}_tau{tau:g}",
                plot_labels.format_prior(kappa, tau),
                [f"seed {int(seed)}" for seed in group.sort_values(SEED_COLUMN)[SEED_COLUMN]],
                arguments,
            )
    else:
        for data_dir, group in done.groupby(DATA_DIR_COLUMN):
            group = group.sort_values([KAPPA_COLUMN, TAU_COLUMN])
            _plot_comparison(
                study,
                group,
                Path(str(data_dir)),
                "",
                "All priors",
                [
                    plot_labels.format_prior(kappa, tau)
                    for kappa, tau in zip(group[KAPPA_COLUMN], group[TAU_COLUMN], strict=True)
                ],
                arguments,
            )


def _plot_heldout_heatmaps(scores: pd.DataFrame, data_label: str, directory: Path) -> None:
    """The held-out score and the held-out RMSE (means over the folds) over the prior grid of a
    data set, into `heatmap_<data>_heldout_*.pdf`."""
    for column, file_part, label in (
        (
            "mean_negative_log_predictive",
            "heldout_negative_log_predictive",
            "Held-out negative log predictive density",
        ),
        ("mean_heldout_rmse", "heldout_rmse", "Held-out RMSE"),
    ):
        taus, kappas, values = pivot_over_prior_grid(
            scores, column, lambda pair: float(pair.mean())
        )
        plot_prior_grid(
            values,
            taus,
            kappas,
            label,
            directory / f"heatmap_{data_label}_{file_part}.pdf",
            data_label,
        )


def _write_metrics_summary(done: pd.DataFrame, path: Path, has_seeds: bool) -> None:
    """Write the mean, minimum and maximum over the seeds of every numeric metric, per data set and
    prior."""
    excluded = ("index", KAPPA_COLUMN, TAU_COLUMN, *((SEED_COLUMN,) if has_seeds else ()))
    metric_columns = [
        column
        for column in done.select_dtypes("number").columns
        if column not in excluded and not column.startswith("problem.")
    ]
    summary = done.groupby([DATA_DIR_COLUMN, KAPPA_COLUMN, TAU_COLUMN])[metric_columns].agg(
        ["mean", "min", "max"]
    )
    summary.columns = [f"{column}_{statistic}" for column, statistic in summary.columns]
    summary.insert(
        0, "num_runs", done.groupby([DATA_DIR_COLUMN, KAPPA_COLUMN, TAU_COLUMN])["run_id"].count()
    )
    summary.reset_index().to_csv(path, index=False)


def _reduce(values: pd.Series, reduction: str) -> float:
    """Reduce the values of the seeds of one prior to one number."""
    finite = values[np.isfinite(values)]
    if finite.empty:
        return float("nan")
    match reduction:
        case "mean":
            return float(finite.mean())
        case "min":
            return float(finite.min())
        case "spread":
            return float(finite.max() - finite.min())
    raise ValueError(f"Unknown reduction {reduction!r}.")


def _plot_error_bands(runs: pd.DataFrame, data_label: str, summary_dir: Path) -> None:
    """Plot, for every kappa, the median axial error over tau with the band from its 90th to its
    99th percentile (each the mean over the initial guesses), into `error_bands_<data>.pdf`."""
    taus, kappas, median = pivot_over_prior_grid(
        runs, "error_median_deg", partial(_reduce, reduction="mean")
    )
    lower = pivot_over_prior_grid(runs, "error_p90_deg", partial(_reduce, reduction="mean"))[2]
    upper = pivot_over_prior_grid(runs, "error_p99_deg", partial(_reduce, reduction="mean"))[2]
    tau_values = np.asarray(taus, dtype=np.float64)
    panels = []
    for column, kappa in enumerate(kappas):
        is_finite = np.isfinite(median[:, column] + lower[:, column] + upper[:, column])
        if not is_finite.any():
            continue
        line = Line(
            tau_values[is_finite],
            median[is_finite, column],
            "Median",
            "o-",
            band=(lower[is_finite, column], upper[is_finite, column]),
        )
        panels.append(
            LinePanel(
                [line],
                title=rf"{plot_labels.KAPPA} = {kappa:g}",
                x_label=plot_labels.TAU,
                y_label=f"{plot_labels.ABSOLUTE_AXIAL_ERROR}, band: 90th to 99th percentile",
                log_x=True,
            )
        )
    plot_panels(
        panels,
        summary_dir / f"error_bands_{data_label}.pdf",
        max_num_columns=4,
        share_y=True,
        title=data_label,
    )


def _plot_comparison(
    study: StudyDirectory,
    group: pd.DataFrame,
    data_dir: Path,
    name_suffix: str,
    title: str,
    labels: list[str],
    arguments: argparse.Namespace,
) -> None:
    """Plot the error distributions and the optimization histories of the runs in `group`, one
    curve per run labeled by `labels`, into `comparison/<data><name_suffix>_*.pdf`."""
    data = PreprocessedData.load(locate_data_dir(data_dir, arguments.data_root))
    errors, losses, gradient_norms = [], [], []
    for run_id in group["run_id"]:
        run_path = study.run_directory(run_id).path
        config = MapRunConfig.from_json_dict(json.loads((run_path / CONFIG_RECORD).read_text()))
        results = MapResults.load(run_path / "results")
        if not errors:
            mesh = load_pyvista_mesh(
                arguments.mesh_path or PROJECT.resolve_path(config.problem.mesh_path)
            )
            to_simplices = config.problem.interpolation.assemble_matrix(
                mesh.points, get_triangle_connectivity(mesh)
            )
            ground_truth_simplices = to_simplices @ data.ground_truth
        difference = compute_axial_data_diff(
            to_simplices @ results.estimate, ground_truth_simplices
        )
        errors.append(np.degrees(np.abs(difference)))
        losses.append(results.loss_history)
        gradient_norms.append(results.gradient_norm_history)
    name = f"{label_data_set(data_dir, arguments.data_root)}{name_suffix}"
    comparison_dir = study.summary_dir / "comparison"
    cdf_lines = []
    for error, label in zip(errors, labels, strict=True):
        sorted_error, fraction = compute_empirical_cdf(error)
        cdf_lines.append(Line(sorted_error, fraction, label))
    line_panel = LinePanel(
        cdf_lines,
        title=title,
        x_label=plot_labels.ABSOLUTE_AXIAL_ERROR,
        y_label="Fraction of simplices below",
        vertical_lines={
            f"{threshold:g} deg": float(threshold) for threshold in ERROR_THRESHOLDS_DEGREES
        },
    )
    plot_panels([line_panel], comparison_dir / f"{name}_error_cdf.pdf")
    history_panels = []
    for run_histories, y_label in (
        (losses, plot_labels.LOSS_AT_ITERATE),
        (gradient_norms, plot_labels.GRADIENT_NORM_AT_ITERATE),
    ):
        lines = [
            Line(np.arange(history.size, dtype=np.float64), history, label)
            for history, label in zip(run_histories, labels, strict=True)
        ]
        history_panels.append(
            LinePanel(lines, x_label=plot_labels.ITERATION, y_label=y_label, log_y=True)
        )
    plot_panels(
        history_panels,
        comparison_dir / f"{name}_optimization_history.pdf",
        max_num_columns=2,
        panel_size=(5.0, 4.0),
        title=title,
    )


# ==================================================================================================


ERROR_CRITERION = "error"
HELDOUT_CRITERION = "heldout"
OUTPUT_DIRECTORY_NAME = "best_priors"
VIOLIN_PANEL_SIZE = (5.0, 4.5)


# ==================================================================================================
@dataclass(frozen=True)
class DataSet:
    """The runs of one data set (noise model) of the study.

    Attributes:
        label (str): Name of the data set.
        data_dir (str): Its `problem.data_dir` in the run table.
        data (PreprocessedData): Its preprocessed data.
        runs (pd.DataFrame): The rows of its done runs in the run table.
    """

    label: str
    data_dir: str
    data: PreprocessedData
    runs: pd.DataFrame


@dataclass(frozen=True)
class PooledErrors:
    """The errors over the vertices of all runs of a prior (the seeds), side by side.

    Attributes:
        axial_error_degrees (np.ndarray): Absolute axial error [deg] at the used vertices.
        observed_activation_time_error (np.ndarray): Activation-time error at the observed
            vertices.
        unobserved_activation_time_error (np.ndarray): The same at the other vertices.
    """

    axial_error_degrees: np.ndarray
    observed_activation_time_error: np.ndarray
    unobserved_activation_time_error: np.ndarray


# ==================================================================================================
def _write_best_prior_plots(
    study: StudyDirectory, done: pd.DataFrame, arguments: argparse.Namespace
) -> None:
    """Write the plots of the best priors into `best_priors/` of the summary directory."""
    heldout_scores = arguments.heldout_scores
    output_directory = study.summary_dir / OUTPUT_DIRECTORY_NAME
    output_directory.mkdir(exist_ok=True)
    data_sets = [
        DataSet(
            label_data_set(Path(str(data_dir)), arguments.data_root),
            str(data_dir),
            PreprocessedData.load(locate_data_dir(Path(str(data_dir)), arguments.data_root)),
            group,
        )
        for data_dir, group in done.groupby(DATA_DIR_COLUMN)
    ]
    if heldout_scores is not None:
        _check_grid_is_cross_validated(data_sets, heldout_scores)
    criteria = [ERROR_CRITERION] + ([HELDOUT_CRITERION] if heldout_scores is not None else [])
    best_priors = {
        criterion: [_find_best_prior(data_set, criterion, heldout_scores) for data_set in data_sets]
        for criterion in criteria
    }
    selected_priors = [
        name_selected_priors(data_set.runs, arguments.prior) for data_set in data_sets
    ]
    for data_set, selected in zip(data_sets, selected_priors, strict=True):
        _plot_selected_priors(study, data_set, selected, output_directory)
    if SEED_COLUMN in done.columns:
        _plot_seed_spread(data_sets, selected_priors, output_directory)
    for criterion in criteria:
        _plot_noise_models(study, data_sets, best_priors[criterion], criterion, output_directory)
        _plot_best_fields(
            study, data_sets, best_priors[criterion], criterion, arguments, output_directory
        )
    _write_best_priors(data_sets, best_priors, output_directory / "best_priors.csv")


def _parse_prior(text: str) -> Prior:
    """A prior given as `KAPPA:TAU` on the command line."""
    try:
        kappa, tau = text.split(":")
        return float(kappa), float(tau)
    except ValueError as error:
        raise argparse.ArgumentTypeError(f"{text!r} is not of the form KAPPA:TAU.") from error


# ==================================================================================================
def _check_grid_is_cross_validated(data_sets: list[DataSet], heldout_scores: pd.DataFrame) -> None:
    """Require every prior of the grid of every data set to have a held-out score.

    Raises:
        SystemExit: If the cross-validation study lacks a complete prior of the grid of a data set.
    """
    for data_set in data_sets:
        scores = heldout_scores[heldout_scores[DATA_DIR_COLUMN] == data_set.data_dir]
        scored = set(zip(scores[KAPPA_COLUMN], scores[TAU_COLUMN], strict=True))
        grid = set(zip(data_set.runs[KAPPA_COLUMN], data_set.runs[TAU_COLUMN], strict=True))
        if missing := sorted(grid - scored):
            raise SystemExit(
                f"The cross-validation study has no complete run for {len(missing)} of the "
                f"{len(grid)} priors of {data_set.label}, e.g. kappa {missing[0][0]:g}, "
                f"tau {missing[0][1]:g}: it must cover the whole grid."
            )


def _find_best_prior(
    data_set: DataSet, criterion: str, heldout_scores: pd.DataFrame | None
) -> Prior:
    """The best prior of a data set by `criterion`.

    Raises:
        SystemExit: If the held-out scores have no prior in common with the data set.
    """
    if criterion == ERROR_CRITERION:
        kappa, tau = rank_priors(data_set.runs, "error_mean_deg").index[0]
        return float(kappa), float(tau)
    assert heldout_scores is not None
    scores = heldout_scores[heldout_scores[DATA_DIR_COLUMN] == data_set.data_dir]
    priors_of_study = set(zip(data_set.runs[KAPPA_COLUMN], data_set.runs[TAU_COLUMN], strict=True))
    in_study = [
        (kappa, tau) in priors_of_study
        for kappa, tau in zip(scores[KAPPA_COLUMN], scores[TAU_COLUMN], strict=True)
    ]
    scores = scores[in_study]
    if scores.empty:
        raise SystemExit(
            f"The cross-validation study has no complete prior in common with the data set "
            f"{data_set.label}."
        )
    best = scores.loc[scores["mean_negative_log_predictive"].idxmin()]
    return float(best[KAPPA_COLUMN]), float(best[TAU_COLUMN])


def _describe_observations(data_set: DataSet) -> str:
    """The noise model of a data set for titles and legends, in the notation of the model."""
    return plot_labels.format_observations(
        int(data_set.data.observed_vertex_indices.size), data_set.data.noise_variance
    )


def _runs_of_prior(runs: pd.DataFrame, prior: Prior) -> pd.DataFrame:
    """The rows of the runs with the prior, one per initial guess."""
    return runs[(runs[KAPPA_COLUMN] == prior[0]) & (runs[TAU_COLUMN] == prior[1])]


def _load_errors(study: StudyDirectory, run_id: str) -> MapErrors:
    """The error arrays of a run.

    Raises:
        SystemExit: If the run has none (it ran before the MAP run wrote them).
    """
    try:
        return MapErrors.load(study.run_directory(run_id).path / "results")
    except FileNotFoundError as error:
        raise SystemExit(
            f"The run {run_id} has no error arrays ({error.filename}): it ran before the MAP "
            "run wrote them. Run the study again."
        ) from error


def _pool_axial_and_activation_time_errors(
    axial_errors: list[np.ndarray],
    activation_time_errors: list[np.ndarray],
    observed_vertex_indices: np.ndarray,
) -> PooledErrors:
    """Concatenate the signed axial errors [rad] (as the absolute error in degrees) and split the
    arrival-time errors into the observed and the unobserved vertices."""
    axial, observed, unobserved = [], [], []
    for axial_error, activation_time_error in zip(
        axial_errors, activation_time_errors, strict=True
    ):
        is_observed = build_observed_mask(activation_time_error.shape[0], observed_vertex_indices)
        axial.append(compute_absolute_axial_error_degrees(axial_error))
        observed.append(activation_time_error[is_observed].astype(np.float64))
        unobserved.append(activation_time_error[~is_observed].astype(np.float64))
    return PooledErrors(np.concatenate(axial), np.concatenate(observed), np.concatenate(unobserved))


def pool_errors(
    study: StudyDirectory, run_ids: list[str], observed_vertex_indices: np.ndarray
) -> PooledErrors:
    """The errors of the estimates over the vertices of several runs of one data set,
    concatenated.

    Args:
        study (StudyDirectory): The MAP study.
        run_ids (list[str]): The runs, e.g. those of the seeds of one prior.
        observed_vertex_indices (np.ndarray): Indices of the observed vertices of the data set.

    Returns:
        PooledErrors: The errors of the runs, one after the other.

    Raises:
        SystemExit: If a run has no error arrays.
    """
    errors = [_load_errors(study, run_id) for run_id in run_ids]
    return _pool_axial_and_activation_time_errors(
        [run_errors.axial_error for run_errors in errors],
        [run_errors.activation_time_error for run_errors in errors],
        observed_vertex_indices,
    )


def read_prior_mean_errors(
    study: StudyDirectory, run_id: str, observed_vertex_indices: np.ndarray
) -> PooledErrors:
    """The errors of the prior mean over the vertices of a data set.

    The prior mean belongs to the data, so every run on it has the same errors: those of one run
    are read.

    Args:
        study (StudyDirectory): The MAP study.
        run_id (str): Any run on the data set.
        observed_vertex_indices (np.ndarray): Indices of the observed vertices of the data set.

    Returns:
        PooledErrors: The errors of the prior mean.

    Raises:
        SystemExit: If the run has no error arrays.
    """
    errors = _load_errors(study, run_id)
    return _pool_axial_and_activation_time_errors(
        [errors.prior_mean_axial_error],
        [errors.prior_mean_activation_time_error],
        observed_vertex_indices,
    )


def _build_violin_panels(
    pooled: list[PooledErrors],
    labels: list[str],
    noise_standard_deviation: float,
    x_rotation: float,
) -> list[ViolinPanel]:
    """The violins of the axial error and of the arrival-time error (observed and unobserved
    vertices side by side) of several error sets, on the scale that is linear within one standard
    deviation of the noise."""
    axial_panel = ViolinPanel(
        [errors.axial_error_degrees for errors in pooled],
        labels,
        y_label=plot_labels.ABSOLUTE_AXIAL_ERROR,
        title="Axial error at the used vertices",
        lower_bound=0.0,
        upper_bound=90.0,
        x_tick_rotation=x_rotation,
    )
    activation_time_panel = ViolinPanel(
        [errors.observed_activation_time_error for errors in pooled],
        labels,
        second_values=[errors.unobserved_activation_time_error for errors in pooled],
        series_labels=("Observed", "Unobserved"),
        y_label=plot_labels.ACTIVATION_TIME_ERROR,
        title="Arrival-time error",
        y_scale="symlog",
        symlog_linear_threshold=noise_standard_deviation,
        x_tick_rotation=x_rotation,
    )
    return [axial_panel, activation_time_panel]


# ==================================================================================================
def _plot_selected_priors(
    study: StudyDirectory, data_set: DataSet, selected: dict[Prior, str], directory: Path
) -> None:
    """The violins of the prior mean and of the selected priors of a data set, into
    `violins_<data>.pdf`."""
    observed_vertex_indices = data_set.data.observed_vertex_indices
    pooled = [
        read_prior_mean_errors(study, str(data_set.runs["run_id"].iloc[0]), observed_vertex_indices)
    ] + [
        pool_errors(
            study, list(_runs_of_prior(data_set.runs, prior)["run_id"]), observed_vertex_indices
        )
        for prior in selected
    ]
    panels = _build_violin_panels(
        pooled,
        [plot_labels.PRIOR_MEAN, *selected.values()],
        float(np.sqrt(data_set.data.noise_variance)),
        20.0,
    )
    plot_panels(
        panels,
        directory / f"violins_{data_set.label}.pdf",
        panel_size=(max(5.0, 1.3 * (len(selected) + 1)), 4.5),
        title=_describe_observations(data_set),
    )


def _plot_seed_spread(
    data_sets: list[DataSet], selected_priors: list[dict[Prior, str]], directory: Path
) -> None:
    """The final loss and the mean error of the runs of every selected prior, one point per initial
    guess, one panel per data set, into `seed_spread_final_loss.pdf` and
    `seed_spread_mean_error.pdf`."""
    for column, file_name_part, y_label, y_scale in (
        ("loss_final", "final_loss", r"$J_{\mathrm{final}}$", "log"),
        ("error_mean_deg", "mean_error", rf"Mean {plot_labels.ABSOLUTE_AXIAL_ERROR}", "linear"),
    ):
        panels = [
            StripPanel(
                [
                    _runs_of_prior(data_set.runs, prior)[column].to_numpy(dtype=np.float64)
                    for prior in selected
                ],
                list(selected.values()),
                y_label=y_label,
                title=_describe_observations(data_set),
                y_scale=y_scale,
                x_tick_rotation=20.0,
            )
            for data_set, selected in zip(data_sets, selected_priors, strict=True)
        ]
        plot_panels(
            panels,
            directory / f"seed_spread_{file_name_part}.pdf",
            max_num_columns=2,
            panel_size=(6.0, 4.5),
        )


def _plot_noise_models(
    study: StudyDirectory,
    data_sets: list[DataSet],
    best_priors: list[Prior],
    criterion: str,
    directory: Path,
) -> None:
    """The violins and the distribution function of the error of the best prior of every data set,
    into `noise_models_<criterion>_violins.pdf` and `..._error_cdf.pdf`."""
    pooled = [
        pool_errors(
            study,
            list(_runs_of_prior(data_set.runs, prior)["run_id"]),
            data_set.data.observed_vertex_indices,
        )
        for data_set, prior in zip(data_sets, best_priors, strict=True)
    ]
    # The prior mean next to the best prior of every data set: the observed vertices, and so the
    # split of the arrival-time error, differ between the data sets
    violin_errors, violin_labels = [], []
    for data_set, prior, errors in zip(data_sets, best_priors, pooled, strict=True):
        prior_mean_errors = read_prior_mean_errors(
            study, str(data_set.runs["run_id"].iloc[0]), data_set.data.observed_vertex_indices
        )
        violin_errors += [prior_mean_errors, errors]
        violin_labels += [
            f"{_describe_observations(data_set)}\n{plot_labels.PRIOR_MEAN}",
            f"{_describe_observations(data_set)}\n{plot_labels.format_prior(*prior)}",
        ]
    smallest_noise = min(float(np.sqrt(data_set.data.noise_variance)) for data_set in data_sets)
    plot_panels(
        _build_violin_panels(violin_errors, violin_labels, smallest_noise, 30.0),
        directory / f"noise_models_{criterion}_violins.pdf",
        panel_size=(max(5.0, 1.3 * len(violin_labels)), 4.5),
        title=f"Prior mean and best prior by {criterion}",
    )
    lines = []
    for data_set, errors in zip(data_sets, pooled, strict=True):
        sorted_error, fraction = compute_empirical_cdf(errors.axial_error_degrees)
        lines.append(Line(sorted_error, fraction, _describe_observations(data_set)))
    panel = LinePanel(
        lines,
        x_label=plot_labels.ABSOLUTE_AXIAL_ERROR,
        y_label="Fraction of vertices below",
        vertical_lines={
            f"{threshold:g} deg": float(threshold) for threshold in ERROR_THRESHOLDS_DEGREES
        },
    )
    plot_panels([panel], directory / f"noise_models_{criterion}_error_cdf.pdf")


def _plot_best_fields(
    study: StudyDirectory,
    data_sets: list[DataSet],
    best_priors: list[Prior],
    criterion: str,
    arguments: argparse.Namespace,
    directory: Path,
) -> None:
    """The ground truth and the MAP estimate of the best prior of every data set (the run of its
    lowest final loss) on the mesh, into `noise_models_<criterion>_fields.pdf`."""
    ground_truth = data_sets[0].data.ground_truth
    for data_set in data_sets[1:]:
        if not np.array_equal(data_set.data.ground_truth, ground_truth):
            print(f"Warning: the ground truth of {data_set.label} differs from the first one")
    panels = []
    mesh = None
    for data_set, prior in zip(data_sets, best_priors, strict=True):
        run_id = find_best_seed_run_id(data_set.runs, *prior)
        run_path = study.run_directory(run_id).path
        if mesh is None:
            config = MapRunConfig.from_json_dict(json.loads((run_path / CONFIG_RECORD).read_text()))
            mesh = load_pyvista_mesh(
                arguments.mesh_path or PROJECT.resolve_path(config.problem.mesh_path)
            )
            panels.append(build_axial_angle_panel(mesh, ground_truth, "Ground truth"))
        estimate = MapResults.load(run_path / "results").estimate
        panels.append(
            build_axial_angle_panel(
                mesh,
                estimate,
                f"{_describe_observations(data_set)}, {plot_labels.format_prior(*prior)}",
            )
        )
    plot_fields(panels, directory / f"noise_models_{criterion}_fields.pdf")


def _write_best_priors(
    data_sets: list[DataSet], best_priors: dict[str, list[Prior]], path: Path
) -> None:
    """Write the best prior of every data set and criterion, its mean error and the run whose
    estimate is shown."""
    rows = []
    for criterion, priors in best_priors.items():
        for data_set, prior in zip(data_sets, priors, strict=True):
            of_prior = _runs_of_prior(data_set.runs, prior)
            rows.append(
                {
                    "data_set": data_set.label,
                    "criterion": criterion,
                    "kappa": prior[0],
                    "tau": prior[1],
                    "num_runs": len(of_prior),
                    "error_mean_deg": float(of_prior["error_mean_deg"].mean()),
                    "shown_run_id": find_best_seed_run_id(data_set.runs, *prior),
                }
            )
    pd.DataFrame(rows).to_csv(path, index=False)


# ==================================================================================================


# ==================================================================================================
def main() -> None:
    """Write the plots of the MAP study given on the command line."""
    arguments = _parse_arguments()
    study = StudyDirectory(arguments.study_dir)
    done = read_done_runs(
        study,
        frozenset({DATA_DIR_COLUMN, KAPPA_COLUMN, TAU_COLUMN, "error_mean_deg", "loss_final"}),
    )
    arguments.heldout_scores = (
        read_heldout_scores(StudyDirectory(arguments.cv_study_dir))
        if arguments.cv_study_dir is not None
        else None
    )
    _write_heatmaps_and_comparisons(study, done, arguments)
    _write_best_prior_plots(study, done, arguments)
    print(f"Wrote the plots into {study.summary_dir}")


def _parse_arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("study_dir", type=Path, help="The directory of the MAP study.")
    parser.add_argument(
        "--cv-study-dir",
        type=Path,
        default=None,
        help="The cross-validation study of the same data sets and the whole grid: adds the "
        "heatmaps of the held-out score and the best prior by the held-out score.",
    )
    parser.add_argument(
        "--prior",
        action="append",
        default=[],
        type=_parse_prior,
        metavar="KAPPA:TAU",
        help="A prior to show in the violins of every data set; may be repeated.",
    )
    parser.add_argument("--mesh-path", type=Path, default=None, help="Replaces the mesh file.")
    parser.add_argument(
        "--data-root",
        type=Path,
        default=None,
        help="Directory with the preprocessing runs, used if a data directory does not exist.",
    )
    return parser.parse_args()


if __name__ == "__main__":
    main()

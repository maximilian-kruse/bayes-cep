"""Plots that summarize a MAP study: heatmaps over the prior parameters and run comparisons.

Reads `<study>/summary/run_table.csv` (written by `bcep-study collect`) and the run directories
of the study, and writes into `<study>/summary/`:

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

Only runs in the state `done` are used. The study must sweep `problem.data_dir` (over the results
directories of the preprocessing runs), `problem.prior.kappa` and `problem.prior.tau`.

Usage: pixi run python scripts/postprocess/map_study.py STUDY_DIR [--cv-study-dir DIR]
    [--mesh-path FILE] [--data-root DIR]

The configurations of a study that ran on a cluster may name files there. `--mesh-path` replaces
the mesh of the runs, and `--data-root` is a directory holding the preprocessing runs (`<run id>/
results`), used when the data directory of a run does not exist.
"""

import argparse
import json
from functools import partial
from pathlib import Path

import numpy as np
import pandas as pd
from pystuds.directories import CONFIG_RECORD, StudyDirectory

from bayes_cep.mesh.io import load_pyvista_mesh
from bayes_cep.mesh.topology import get_triangle_connectivity
from bayes_cep.statistics.axial_error_metrics import (
    ERROR_THRESHOLDS_DEGREES,
    compute_empirical_cdf,
)
from bayes_cep.statistics.axial_statistics import compute_axial_data_diff
from bayes_cep.visualization import plot_labels
from bayes_cep.visualization.line_plots import Line, LinePanel
from bayes_cep.visualization.panel_plots import plot_panels
from runs.run_types.map import MapResults, MapRunConfig
from runs.shared.preprocessed_data import PreprocessedData
from runs.shared.project import PROJECT
from runs.shared.study_summary import (
    DATA_DIR_COLUMN,
    KAPPA_COLUMN,
    SEED_COLUMN,
    TAU_COLUMN,
    label_data_set,
    locate_data_dir,
    pivot_over_prior_grid,
    plot_prior_grid,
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


def main() -> None:
    """Write the heatmaps and the run comparisons of the study given on the command line."""
    arguments = _parse_arguments()
    study = StudyDirectory(arguments.study_dir)
    done = read_done_runs(study, frozenset({DATA_DIR_COLUMN, KAPPA_COLUMN, TAU_COLUMN}))
    has_seeds = SEED_COLUMN in done.columns
    (study.summary_dir / "comparison").mkdir(exist_ok=True)
    _write_metrics_summary(done, study.summary_dir / "metrics_summary.csv", has_seeds)

    heldout_scores = (
        read_heldout_scores(StudyDirectory(arguments.cv_study_dir))
        if arguments.cv_study_dir is not None
        else None
    )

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
        if heldout_scores is not None:
            _plot_heldout_heatmaps(
                heldout_scores[heldout_scores[DATA_DIR_COLUMN] == data_dir],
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
    print(f"Wrote the plots into {study.summary_dir}")


def _parse_arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("study_dir", type=Path, help="The directory of the study.")
    parser.add_argument(
        "--cv-study-dir",
        type=Path,
        default=None,
        help="The cross-validation study of the same data sets and the whole grid: adds heatmaps "
        "of the held-out score.",
    )
    parser.add_argument("--mesh-path", type=Path, default=None, help="Replaces the mesh file.")
    parser.add_argument(
        "--data-root",
        type=Path,
        default=None,
        help="Directory with the preprocessing runs, used if a data directory does not exist.",
    )
    return parser.parse_args()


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
if __name__ == "__main__":
    main()

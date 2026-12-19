"""Plots of the best priors of a MAP study: error distributions, CDFs and MAP fields.

Reads `<study>/summary/run_table.csv` (written by `bcep-study collect`) and the run directories of
a MAP study over kappa, tau (and optionally initial-guess seeds), and writes into
`<study>/summary/best_priors/`. The data sets of the study are the preprocessing runs, one per
noise model (named like `n1000_var0.001`: number of observations and noise variance); the study
must sweep `problem.data_dir`, `problem.prior.kappa` and `problem.prior.tau`, and the runs must
have written their error arrays (`axial_error.npy` and `activation_time_error.npy`).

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
  their heights. For the spread over the whole grid of priors, see the heatmaps of `map_study.py`.
- `noise_models_<criterion>_violins.pdf`: the same for the best prior of each data set, in one
  plot, each next to the prior mean of its data set.
- `noise_models_<criterion>_error_cdf.pdf`: the cumulative distribution of the axial error of the
  best prior of each data set.
- `noise_models_<criterion>_fields.pdf`: the ground truth and the MAP estimate of the best prior of
  each data set on the mesh. The data sets must observe the same ground truth (the one of the
  first is shown).
- `best_priors.csv`: for every data set and criterion, the prior, its mean error and the run whose
  estimate is shown.

Only runs in the state `done` are used.

Usage: pixi run python scripts/postprocess/map_best_priors_study.py STUDY_DIR
    [--cv-study-dir DIR] [--prior KAPPA:TAU ...]
    [--mesh-path FILE] [--data-root DIR]

The configurations of a study that ran on a cluster may name files there. `--mesh-path` replaces
the mesh of the runs, and `--data-root` is a directory holding the preprocessing runs (`<run id>/
results`), used when the data directory of a run does not exist.
"""

import argparse
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from pystuds.directories import CONFIG_RECORD, StudyDirectory

from bayes_cep.mesh.io import load_pyvista_mesh
from bayes_cep.statistics.axial_error_metrics import (
    ERROR_THRESHOLDS_DEGREES,
    compute_empirical_cdf,
)
from bayes_cep.visualization import plot_labels
from bayes_cep.visualization.distribution_plots import StripPanel, ViolinPanel
from bayes_cep.visualization.line_plots import Line, LinePanel
from bayes_cep.visualization.mesh_plots import build_axial_angle_panel, plot_fields
from bayes_cep.visualization.panel_plots import plot_panels
from runs.run_types.map import MapErrors, MapResults, MapRunConfig
from runs.shared.preprocessed_data import PreprocessedData
from runs.shared.project import PROJECT
from runs.shared.study_summary import (
    DATA_DIR_COLUMN,
    KAPPA_COLUMN,
    SEED_COLUMN,
    TAU_COLUMN,
    find_best_seed_run_id,
    label_data_set,
    locate_data_dir,
    rank_priors,
    read_done_runs,
    read_heldout_scores,
)

ERROR_CRITERION = "error"
HELDOUT_CRITERION = "heldout"
OUTPUT_DIRECTORY_NAME = "best_priors"
VIOLIN_PANEL_SIZE = (5.0, 4.5)

Prior = tuple[float, float]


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
def main() -> None:
    """Write the plots of the best priors of the study given on the command line."""
    arguments = _parse_arguments()
    study = StudyDirectory(arguments.study_dir)
    output_directory = study.summary_dir / OUTPUT_DIRECTORY_NAME
    output_directory.mkdir(exist_ok=True)
    done = read_done_runs(
        study,
        frozenset({DATA_DIR_COLUMN, KAPPA_COLUMN, TAU_COLUMN, "error_mean_deg", "loss_final"}),
    )
    heldout_scores = (
        read_heldout_scores(StudyDirectory(arguments.cv_study_dir))
        if arguments.cv_study_dir is not None
        else None
    )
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
    print(f"Wrote the plots into {output_directory}")


def _parse_arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("study_dir", type=Path, help="The directory of the MAP study.")
    parser.add_argument(
        "--cv-study-dir",
        type=Path,
        default=None,
        help="The cross-validation study of the same data sets and priors: adds the best prior "
        "by the held-out score.",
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


def find_grid_center(runs: pd.DataFrame) -> Prior:
    """The center of the grid of $\\kappa$ and $\\tau$ of the runs: the middle value of each (the
    upper one for an even number)."""
    kappas = np.sort(runs[KAPPA_COLUMN].unique())
    taus = np.sort(runs[TAU_COLUMN].unique())
    return float(kappas[len(kappas) // 2]), float(taus[len(taus) // 2])


def name_selected_priors(runs: pd.DataFrame, extra_priors: list[Prior]) -> dict[Prior, str]:
    """The priors to show in the violins of a data set, with their names.

    These are the center and the four corners of the grid of $\\kappa$ and $\\tau$ (the middle
    and the extreme values of each; they do not depend on the results) and the priors given on the
    command line. Grid points missing in `runs` are left out. A prior with several roles (on a grid
    of two values per axis the center is a corner) gets all of them in its name.

    Args:
        runs (pd.DataFrame): The runs of the data set.
        extra_priors (list[Prior]): Further priors; each must be in `runs`.

    Returns:
        dict[Prior, str]: The name of each selected prior, in the order of the roles.

    Raises:
        SystemExit: If an extra prior has no run.
    """
    kappas = np.sort(runs[KAPPA_COLUMN].unique())
    taus = np.sort(runs[TAU_COLUMN].unique())
    center = find_grid_center(runs)
    existing = {
        (float(kappa), float(tau))
        for kappa, tau in zip(runs[KAPPA_COLUMN], runs[TAU_COLUMN], strict=True)
    }
    grid_roles = {
        "Center": center,
        rf"Low {plot_labels.KAPPA}, low {plot_labels.TAU}": (kappas[0], taus[0]),
        rf"Low {plot_labels.KAPPA}, high {plot_labels.TAU}": (kappas[0], taus[-1]),
        rf"High {plot_labels.KAPPA}, low {plot_labels.TAU}": (kappas[-1], taus[0]),
        rf"High {plot_labels.KAPPA}, high {plot_labels.TAU}": (kappas[-1], taus[-1]),
    }
    roles: dict[Prior, list[str]] = {}
    for role, (kappa, tau) in grid_roles.items():
        if (float(kappa), float(tau)) in existing:
            roles.setdefault((float(kappa), float(tau)), []).append(role)
    for prior in extra_priors:
        if prior not in existing:
            raise SystemExit(f"The study has no run with kappa {prior[0]:g}, tau {prior[1]:g}.")
        roles.setdefault(prior, [])
    return {
        prior: f"{' = '.join(names)}\n{plot_labels.format_prior(*prior)}"
        if names
        else plot_labels.format_prior(*prior)
        for prior, names in roles.items()
    }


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
        is_observed = np.zeros(activation_time_error.shape, dtype=bool)
        is_observed[observed_vertex_indices] = True
        # The axial difference is at most pi/2 up to rounding
        axial.append(np.clip(np.degrees(np.abs(axial_error.astype(np.float64))), 0.0, 90.0))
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
if __name__ == "__main__":
    main()

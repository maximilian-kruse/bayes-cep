"""Summarize a prior selection study for one ground truth: which (kappa, tau) is best.

Reads `<study>/summary/run_table.csv` (written by `bcep-study collect`) of a MAP study over a
(kappa, tau) grid and, optionally, of the Laplace study of its MAP estimates and of the
cross-validation study (held-out MAP runs over the same grid and data sets), and writes into
`<map study>/summary/`. The data sets of the study are the preprocessing runs, which must all
observe the same ground truth (they differ in the observation seed or the number of observations);
the summaries average over them. The choice by the known ground truth:
- `prior_selection_known_truth.csv`: for every (kappa, tau), the mean and the standard deviation
  over the data sets of the skill score and the mean over them of the mean axial error.
- `heatmap_mean_skill.pdf` and `heatmap_mean_error.pdf`.

With `--laplace-study-dir` (the choice without the truth, read from the Laplace study):
- `prior_selection_evidence.csv`: the log evidence relative to the best pair of each data set,
  averaged over the data sets, per (kappa, tau). The log evidence is
  `-loss_final(MAP) + 1/2 log_determinant_ratio(Laplace)` (see
  `bayes_cep.prior_calibration.selection.compute_laplace_log_evidence`).
- `prior_selection_evidence_validation.csv`: for every data set the pair of highest evidence, the
  pair of highest skill, the skill lost by following the evidence (regret) and the rank correlation
  of evidence and skill over the grid.
- `heatmap_mean_evidence.pdf`.

With `--cv-study-dir` (the choice without the truth, by prediction, read from the cross-validation
study):
- `prior_selection_cross_validation.csv`, `prior_selection_cross_validation_validation.csv` and
  `heatmap_mean_cross_validation.pdf`: the same, with the score
  `-mean negative log predictive density` of the held-out observations averaged over the folds
  (pairs that miss a fold are left out).

All runs in the state `done` are used, converged or not. Every study must sweep
`problem.data_dir` (over the results directories of the preprocessing runs), `problem.prior.kappa`
and `problem.prior.tau`. The best pairs found are printed.

Usage: pixi run python scripts/postprocess/prior_selection_study.py MAP_STUDY_DIR
           [--laplace-study-dir DIR] [--cv-study-dir DIR] [--data-root DIR]

The configurations of a study that ran on a cluster name directories there. `--data-root` is a
directory holding the preprocessing runs (`<run id>/results`), used when a data directory does not
exist, to read the configuration of the preprocessing run.
"""

import argparse
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from pystuds.directories import StudyDirectory

from bayes_cep.prior_calibration.selection import compute_laplace_log_evidence, validate_selection
from runs.shared.study_summary import (
    DATA_DIR_COLUMN,
    KAPPA_COLUMN,
    TAU_COLUMN,
    pivot_over_prior_grid,
    plot_prior_grid,
    read_done_runs,
    read_preprocessing_config,
)

DATA_SET = "data_set"


# ==================================================================================================
@dataclass(frozen=True)
class DataSetInfo:
    """What the preprocessing run of a data directory says about its data set.

    Attributes:
        label (str): Name of the data set (number of observations and seed; the name of the
            directory if the configuration cannot be read).
        num_observations (int | None): Number of observations, `None` if the configuration cannot
            be read.
        ground_truth_path (str | None): The ground truth file the observations come from, `None`
            if the configuration cannot be read.
    """

    label: str
    num_observations: int | None
    ground_truth_path: str | None


@dataclass(frozen=True)
class Selection:
    """A way to select the prior parameters without the truth.

    Attributes:
        name (str): Used in the file names, e.g. `evidence`.
        score_label (str): Names the score (larger is better) in the color bars.
        print_label (str): Names the averaged relative score in the printed best pair.
    """

    name: str
    score_label: str
    print_label: str


EVIDENCE = Selection("evidence", "log evidence", "mean relative log evidence")
CROSS_VALIDATION = Selection("cross_validation", "cross-validation score", "mean relative CV score")


def main() -> None:
    """Write the summaries of the study given on the command line."""
    arguments = _parse_arguments()
    map_study = StudyDirectory(arguments.map_study_dir)
    runs = _keep_best_start(
        read_done_runs(
            map_study,
            frozenset({DATA_DIR_COLUMN, KAPPA_COLUMN, TAU_COLUMN, "loss_final", "skill_score"}),
        )
    )
    infos = {
        data_dir: _describe_data_set(Path(str(data_dir)), arguments.data_root)
        for data_dir in runs[DATA_DIR_COLUMN].unique()
    }
    ground_truths = {info.ground_truth_path for info in infos.values() if info.ground_truth_path}
    if len(ground_truths) > 1:
        raise SystemExit(
            f"The data sets observe {len(ground_truths)} ground truths {sorted(ground_truths)}; "
            "a study must use one."
        )
    runs[DATA_SET] = runs[DATA_DIR_COLUMN].map(lambda data_dir: infos[data_dir].label)
    runs["num_observations"] = runs[DATA_DIR_COLUMN].map(
        lambda data_dir: infos[data_dir].num_observations
    )
    not_converged = int((~runs["success"].astype(bool)).sum())
    print(
        f"{len(runs)} MAP runs, {not_converged} of them stopped before the gradient norm "
        "tolerance; all are used"
    )

    output_dir = map_study.summary_dir
    print("Best pair by the skill of the MAP estimate (known ground truth):")
    _write_known_truth(runs, output_dir)
    if arguments.laplace_study_dir is not None:
        print("Best pair by the Laplace evidence:")
        scored = _score_by_evidence(runs, StudyDirectory(arguments.laplace_study_dir))
        _write_selection(scored, output_dir, EVIDENCE)
    if arguments.cv_study_dir is not None:
        print("Best pair by cross-validation:")
        scored = _score_by_cross_validation(runs, StudyDirectory(arguments.cv_study_dir))
        _write_selection(scored, output_dir, CROSS_VALIDATION)
    print(f"Wrote the summaries into {output_dir}")


def _parse_arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("map_study_dir", type=Path, help="The directory of the MAP study.")
    parser.add_argument(
        "--laplace-study-dir",
        type=Path,
        default=None,
        help="The directory of the Laplace study of the MAP estimates.",
    )
    parser.add_argument(
        "--cv-study-dir",
        type=Path,
        default=None,
        help="The directory of the cross-validation study (held-out MAP runs over the folds).",
    )
    parser.add_argument(
        "--data-root",
        type=Path,
        default=None,
        help="Directory with the preprocessing runs, used if a data directory does not exist.",
    )
    return parser.parse_args()


def _keep_best_start(runs: pd.DataFrame) -> pd.DataFrame:
    """One run per (data set, kappa, tau): the one with the lowest final loss.

    A MAP study with several initial guesses has several runs per pair; the best optimum is the
    one to judge the pair by (and the one the Laplace approximation should be centered at).
    """
    keys = [DATA_DIR_COLUMN, KAPPA_COLUMN, TAU_COLUMN]
    best = runs.sort_values("loss_final").drop_duplicates(keys, keep="first")
    if len(best) < len(runs):
        print(
            f"Kept the run of lowest final loss for each of {len(best)} pairs "
            f"and dropped {len(runs) - len(best)} others"
        )
    return best.sort_index()


def _describe_data_set(data_dir: Path, data_root: Path | None) -> DataSetInfo:
    """Name the data set of a data directory from its preprocessing run."""
    config = read_preprocessing_config(data_dir, data_root)
    if config is None:
        return DataSetInfo(data_dir.parent.name, None, None)
    observations = config["observations"]
    num_observations = int(observations["num_observations"])
    return DataSetInfo(
        f"n{num_observations}_seed{observations['seed']}",
        num_observations,
        str(config["ground_truth_path"]),
    )


def _average_over_data_sets(frame: pd.DataFrame, column: str) -> pd.DataFrame:
    """Mean and standard deviation of `column` over the data sets per (kappa, tau), only for pairs
    that have a finite value in every data set of the frame."""
    num_data_sets = frame[DATA_SET].nunique()
    finite = frame[np.isfinite(frame[column])]
    grouped = finite.groupby([KAPPA_COLUMN, TAU_COLUMN])[column].agg(["mean", "std", "count"])
    complete = grouped[grouped["count"] == num_data_sets].copy()
    complete["std"] = complete["std"].fillna(0.0)
    return complete.reset_index()


def _write_known_truth(runs: pd.DataFrame, output_dir: Path) -> None:
    """Average the skill and the error over the data sets and write them."""
    skill = _average_over_data_sets(runs, "skill_score")
    error = _average_over_data_sets(runs, "error_mean_deg")
    table = skill.merge(error, on=[KAPPA_COLUMN, TAU_COLUMN], suffixes=("_skill", "_error"))
    table = table.rename(
        columns={"mean_error": "mean_error_mean_deg", "count_skill": "num_data_sets"}
    ).drop(columns=["std_error", "count_error"])
    for column, label, name in (
        ("mean_skill", "mean skill score", "mean_skill"),
        ("mean_error_mean_deg", "mean axial error [deg]", "mean_error"),
    ):
        taus, kappas, values = pivot_over_prior_grid(table, column, pd.Series.mean)
        plot_prior_grid(
            values,
            taus,
            kappas,
            label,
            output_dir / f"heatmap_{name}.pdf",
            f"{runs[DATA_SET].nunique()} data sets",
        )
    _print_best(table, "mean_skill", "mean skill")
    table.to_csv(output_dir / "prior_selection_known_truth.csv", index=False)


def _print_best(table: pd.DataFrame, column: str, name: str) -> None:
    """Print the pair with the largest value of `column`."""
    if table.empty:
        print("No pair has a finite value in every data set")
        return
    best = table.loc[table[column].idxmax()]
    print(f"kappa {best[KAPPA_COLUMN]:g}, tau {best[TAU_COLUMN]:g}, {name} {best[column]:.3f}")


def _score_by_evidence(map_runs: pd.DataFrame, study: StudyDirectory) -> pd.DataFrame:
    """The MAP runs with the column `score`: the log evidence formed from their Laplace run."""
    laplace = read_done_runs(study, frozenset({"map_estimate_path", "log_determinant_ratio"}))
    # The Laplace run names the MAP estimate it started at: <map study>/runs/<run id>/results/...
    laplace["map_run_id"] = laplace["map_estimate_path"].map(
        lambda path: Path(path).parent.parent.name
    )
    laplace["num_eigenvalues"] = [
        study.run_directory(run_id).read_config()["laplace"]["num_eigenvalues"]
        for run_id in laplace["run_id"]
    ]
    scored = map_runs.merge(
        laplace[["map_run_id", "log_determinant_ratio", "num_eigenvalues"]],
        left_on="run_id",
        right_on="map_run_id",
        how="inner",
    )
    if scored.empty:
        raise SystemExit("No Laplace run belongs to a finished run of the MAP study.")
    too_small = scored["num_eigenvalues"] < scored["num_observations"]
    if too_small.any():
        print(
            f"WARNING: {int(too_small.sum())} Laplace runs keep fewer eigenpairs than there are "
            "observations; their log-determinant ratio is truncated and the evidence too high"
        )
    scored["score"] = compute_laplace_log_evidence(
        scored["loss_final"].to_numpy(), scored["log_determinant_ratio"].to_numpy()
    )
    return scored


def _score_by_cross_validation(map_runs: pd.DataFrame, study: StudyDirectory) -> pd.DataFrame:
    """The MAP runs with the column `score`: the held-out score averaged over the folds."""
    folds = read_done_runs(
        study,
        frozenset({DATA_DIR_COLUMN, KAPPA_COLUMN, TAU_COLUMN, "heldout_negative_log_predictive"}),
    )
    keys = [DATA_DIR_COLUMN, KAPPA_COLUMN, TAU_COLUMN]
    per_pair = folds.groupby(keys).agg(
        mean_negative_log_predictive=("heldout_negative_log_predictive", "mean"),
        mean_heldout_rmse=("heldout_rmse", "mean"),
        num_folds=("run_id", "count"),
    )
    # A pair with a missing fold is not comparable with the others
    per_pair = per_pair[per_pair["num_folds"] == per_pair["num_folds"].max()].reset_index()
    scored = map_runs.merge(per_pair, on=keys, how="inner")
    if scored.empty:
        raise SystemExit("No cross-validated pair belongs to a finished run of the MAP study.")
    # Larger is better, as for the evidence
    scored["score"] = -scored["mean_negative_log_predictive"]
    return scored


def _write_selection(scored: pd.DataFrame, output_dir: Path, selection: Selection) -> None:
    """Rank the pairs of each data set by `score`, average the ranking over the data sets, write
    it and check it against the skill of the MAP estimates.

    Args:
        scored (pd.DataFrame): The runs of the MAP study with the column `score` (larger is
            better) of the pair, one row per pair and data set.
        output_dir (Path): The directory the summary is written into.
        selection (Selection): Names of the way to select.
    """
    # Relative to the best pair of the data set, so that data sets can be averaged
    scored["score_relative"] = scored["score"] - scored.groupby(DATA_DIR_COLUMN)["score"].transform(
        "max"
    )
    mean_column = f"mean_{selection.name}_score_relative_to_best"
    table = _average_over_data_sets(scored, "score_relative").rename(
        columns={
            "mean": mean_column,
            "std": f"std_{selection.name}_score_relative_to_best",
            "count": "num_data_sets",
        }
    )
    taus, kappas, values = pivot_over_prior_grid(table, mean_column, pd.Series.mean)
    plot_prior_grid(
        values,
        taus,
        kappas,
        f"mean {selection.score_label} relative to the best pair",
        output_dir / f"heatmap_mean_{selection.name}.pdf",
        f"{scored[DATA_SET].nunique()} data sets",
    )
    _print_best(table, mean_column, selection.print_label)
    validations = [
        row
        for data_set, data_runs in scored.groupby(DATA_SET)
        if (row := _validate_data_set(str(data_set), data_runs)) is not None
    ]
    table.to_csv(output_dir / f"prior_selection_{selection.name}.csv", index=False)
    validation = pd.DataFrame(validations)
    validation.to_csv(output_dir / f"prior_selection_{selection.name}_validation.csv", index=False)


def _validate_data_set(data_set: str, runs: pd.DataFrame) -> dict[str, object] | None:
    """Check the choice by the score against the choice by the skill for one data set.

    Pairs without a finite score or skill are left out. Returns `None`, with a message, if fewer
    than three pairs remain.
    """
    runs = runs[np.isfinite(runs["score"]) & np.isfinite(runs["skill_score"])].reset_index(
        drop=True
    )
    if len(runs) < 3:
        print(f"Skipped the validation of {data_set}: fewer than 3 pairs with a finite skill")
        return None
    result = validate_selection(
        runs["score"].to_numpy(dtype=float), runs["skill_score"].to_numpy(dtype=float)
    )
    selected_run, skill_run = runs.loc[result.selected_index], runs.loc[result.skill_index]
    return {
        DATA_SET: data_set,
        "selected_kappa": selected_run[KAPPA_COLUMN],
        "selected_tau": selected_run[TAU_COLUMN],
        "skill_kappa": skill_run[KAPPA_COLUMN],
        "skill_tau": skill_run[TAU_COLUMN],
        "skill_at_selected_pair": selected_run["skill_score"],
        "best_skill": skill_run["skill_score"],
        "regret": result.regret,
        "rank_correlation": result.rank_correlation,
    }


# ==================================================================================================
if __name__ == "__main__":
    main()

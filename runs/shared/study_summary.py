"""What the post-processing scripts of `scripts/` share to read a study and summarize it.

The studies they read sweep `problem.data_dir` (the results directory of a preprocessing run) and
the prior parameters `problem.prior.kappa` and `problem.prior.tau`; the columns of the run table
that `bcep-study collect` writes carry these dotted config paths.

Functions:
    read_done_runs: The runs of a study in the state done, from its run table.
    locate_data_dir: The directory with the preprocessed data of a run, also on another machine.
    read_preprocessing_config: The stored configuration of the preprocessing run of a data set.
    label_data_set: A short name of a data set (preprocessing run), from its observations.
    read_heldout_scores: The held-out score of every (data set, kappa, tau) of a cross-validation
        study.
    rank_priors: The pairs of kappa and tau ordered by the mean of a column.
    find_best_seed_run_id: The run of one prior with the lowest final loss.
    pivot_over_prior_grid: Values of runs on the (tau, kappa) grid.
    plot_prior_grid: Heatmap of the values on the (tau, kappa) grid.
    find_grid_center: The middle prior of the grid of a data set.
    name_selected_priors: The center and corners of the grid, and further priors, with names.
"""

import json
from collections.abc import Callable
from pathlib import Path

import numpy as np
import pandas as pd
from numpy.typing import NDArray
from pystuds.directories import CONFIG_RECORD, StudyDirectory

from bayes_cep.visualization import plot_labels
from bayes_cep.visualization.heatmap_plots import TablePanel
from bayes_cep.visualization.panel_plots import plot_panels
from runs.shared.project import PROJECT

KAPPA_COLUMN = "problem.prior.kappa"
TAU_COLUMN = "problem.prior.tau"
DATA_DIR_COLUMN = "problem.data_dir"
SEED_COLUMN = "initial_guess.seed"

Prior = tuple[float, float]  # (kappa, tau)


def read_done_runs(study: StudyDirectory, required_columns: frozenset[str]) -> pd.DataFrame:
    """The runs of a study in the state done, from its run table.

    Args:
        study (StudyDirectory): A study on which `bcep-study collect` ran.
        required_columns (frozenset[str]): Columns the run table must have (swept parameters or
            metrics).

    Returns:
        pd.DataFrame: The rows of the runs in the state `done`.

    Raises:
        SystemExit: If no run is done or a required column is missing.
    """
    table = pd.read_csv(study.summary_dir / "run_table.csv")
    done = table[table["state"] == "done"].copy()
    if done.empty:
        raise SystemExit(f"The study {study.path} has no run in the state done.")
    missing = required_columns - set(done.columns)
    if missing:
        raise SystemExit(
            f"The study {study.path} needs the columns {sorted(missing)} "
            "(swept parameters or metrics)."
        )
    return done


def locate_data_dir(data_dir: Path, data_root: Path | None) -> Path:
    """The directory with the preprocessed data of a run.

    The configurations of a study that ran on a cluster name directories there. If the directory
    does not exist, it is looked up as `<data_root>/<run id>/results`.

    Args:
        data_dir (Path): `problem.data_dir` of the run, `<preprocessing run>/results`.
        data_root (Path | None): Directory holding the preprocessing runs, `None` for none.

    Returns:
        Path: The directory to read.
    """
    data_dir = PROJECT.resolve_path(data_dir)
    if data_dir.exists() or data_root is None:
        return data_dir
    return data_root / data_dir.parent.name / data_dir.name


def read_preprocessing_config(data_dir: Path, data_root: Path | None) -> dict | None:
    """The stored configuration of the preprocessing run that wrote a data directory.

    Args:
        data_dir (Path): `problem.data_dir` of a run.
        data_root (Path | None): See `locate_data_dir`.

    Returns:
        dict | None: The configuration as JSON, `None` if the run directory has none.
    """
    config_path = locate_data_dir(data_dir, data_root).parent / CONFIG_RECORD
    return json.loads(config_path.read_text()) if config_path.exists() else None


def pivot_over_prior_grid(
    runs: pd.DataFrame, column: str, reduce: Callable[[pd.Series], float]
) -> tuple[list[float], list[float], NDArray[np.float64]]:
    """The values of `column` of runs on the grid of the prior parameters.

    Args:
        runs (pd.DataFrame): Runs with the columns `KAPPA_COLUMN`, `TAU_COLUMN` and `column`.
        column (str): The column to show.
        reduce (Callable[[pd.Series], float]): Reduces the values of the runs of one pair, e.g.
            the seeds of the initial guess, to one number.

    Returns:
        tuple: The sorted taus (rows), the sorted kappas (columns) and the values with shape
            `(len(taus), len(kappas))`, `nan` where there is no run.
    """
    kappas = sorted(runs[KAPPA_COLUMN].unique())
    taus = sorted(runs[TAU_COLUMN].unique())
    values = np.full((len(taus), len(kappas)), np.nan)
    for (kappa, tau), pair_runs in runs.groupby([KAPPA_COLUMN, TAU_COLUMN]):
        values[taus.index(tau), kappas.index(kappa)] = reduce(pair_runs[column])
    return taus, kappas, values


def plot_prior_grid(
    values: NDArray[np.float64],
    taus: list[float],
    kappas: list[float],
    color_label: str,
    path: Path,
    title: str,
    log_color: bool = False,
) -> None:
    """Write a heatmap of `values` over kappa (columns) and tau (rows).

    Args:
        values (np.ndarray): Shape `(len(taus), len(kappas))`, from `pivot_over_prior_grid`.
        taus (list[float]): The rows.
        kappas (list[float]): The columns.
        color_label (str): Label of the color bar.
        path (Path): The file to write.
        title (str): Title of the panel.
        log_color (bool): Whether the color scale is logarithmic. Defaults to `False`.
    """
    table_panel = TablePanel(
        values,
        np.asarray(kappas, dtype=np.float64),
        np.asarray(taus, dtype=np.float64),
        title=title,
        x_label=plot_labels.KAPPA,
        y_label=plot_labels.TAU,
        color_label=color_label,
        log_color=log_color,
    )
    plot_panels([table_panel], path)


def label_data_set(data_dir: Path, data_root: Path | None) -> str:
    """Name a preprocessing run by its number of observations and noise variance if its
    configuration can be read, else by the name of its directory.

    Args:
        data_dir (Path): `problem.data_dir` of a run.
        data_root (Path | None): See `locate_data_dir`.

    Returns:
        str: E.g. `n1000_var0.001`.
    """
    config = read_preprocessing_config(data_dir, data_root)
    observations = {} if config is None else config.get("observations", {})
    if observations:
        return f"n{observations['num_observations']}_var{observations['noise_variance']:g}"
    return data_dir.parent.name


def read_heldout_scores(study: StudyDirectory) -> pd.DataFrame:
    """The held-out score of every (data set, kappa, tau) of a cross-validation study.

    The runs of the study are MAP runs with a held-out `split`; the score of a pair is the mean over
    its folds. A pair that misses a fold is left out, as it is not comparable with the others.

    Args:
        study (StudyDirectory): A cross-validation study on which `bcep-study collect` ran.

    Returns:
        pd.DataFrame: One row per pair with `DATA_DIR_COLUMN`, `KAPPA_COLUMN`, `TAU_COLUMN`,
            `mean_negative_log_predictive` (lower is better), `mean_heldout_rmse` and `num_folds`.
    """
    folds = read_done_runs(
        study,
        frozenset({DATA_DIR_COLUMN, KAPPA_COLUMN, TAU_COLUMN, "heldout_negative_log_predictive"}),
    )
    per_pair = folds.groupby([DATA_DIR_COLUMN, KAPPA_COLUMN, TAU_COLUMN]).agg(
        mean_negative_log_predictive=("heldout_negative_log_predictive", "mean"),
        mean_heldout_rmse=("heldout_rmse", "mean"),
        num_folds=("run_id", "count"),
    )
    return per_pair[per_pair["num_folds"] == per_pair["num_folds"].max()].reset_index()


def rank_priors(runs: pd.DataFrame, score_column: str) -> pd.Series:
    """The priors of one data set ordered by the mean of `score_column`, the lowest first.

    Args:
        runs (pd.DataFrame): Runs of one data set, with `KAPPA_COLUMN`, `TAU_COLUMN` and
            `score_column`; several runs of a pair (e.g. of initial guesses) are averaged, and
            non-finite values are ignored.
        score_column (str): The column to minimize, e.g. `error_mean_deg`.

    Returns:
        pd.Series: The mean score, indexed by `(kappa, tau)`. The first index is the best prior,
            the last the worst.

    Raises:
        ValueError: If no run has a finite score.
    """
    finite = runs[np.isfinite(runs[score_column])]
    if finite.empty:
        raise ValueError(f"No run has a finite {score_column}.")
    return finite.groupby([KAPPA_COLUMN, TAU_COLUMN])[score_column].mean().sort_values()


def find_best_seed_run_id(runs: pd.DataFrame, kappa: float, tau: float) -> str:
    """The run of one prior with the lowest final loss, i.e. the best optimum found.

    The runs of a prior differ in their initial guess and optimize the same posterior, so their
    final losses are comparable (those of different priors are not), and no ground truth is needed.

    Args:
        runs (pd.DataFrame): Runs of one data set, with `KAPPA_COLUMN`, `TAU_COLUMN`, `loss_final`
            and `run_id`.
        kappa (float): Kappa of the prior.
        tau (float): Tau of the prior.

    Returns:
        str: The run id.

    Raises:
        ValueError: If the prior has no run with a finite final loss.
    """
    of_prior = runs[(runs[KAPPA_COLUMN] == kappa) & (runs[TAU_COLUMN] == tau)]
    finite = of_prior[np.isfinite(of_prior["loss_final"])]
    if finite.empty:
        raise ValueError(f"No run of kappa {kappa:g}, tau {tau:g} has a finite final loss.")
    return str(finite.loc[finite["loss_final"].idxmin(), "run_id"])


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

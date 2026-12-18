"""What the post-processing scripts of `scripts/` share to read a study and summarize it.

The studies they read sweep `problem.data_dir` (the results directory of a preprocessing run) and
the prior parameters `problem.prior.kappa` and `problem.prior.tau`; the columns of the run table
that `bcep-study collect` writes carry these dotted config paths.

Functions:
    read_done_runs: The runs of a study in the state done, from its run table.
    locate_data_dir: The directory with the preprocessed data of a run, also on another machine.
    read_preprocessing_config: The stored configuration of the preprocessing run of a data set.
    pivot_over_prior_grid: Values of runs on the (tau, kappa) grid.
    plot_prior_grid: Heatmap of the values on the (tau, kappa) grid.
"""

import json
from collections.abc import Callable
from pathlib import Path

import numpy as np
import pandas as pd
from numpy.typing import NDArray
from pystuds.directories import CONFIG_RECORD, StudyDirectory

from bayes_cep.visualization.heatmap_plots import TablePanel
from bayes_cep.visualization.panel_plots import plot_panels
from runs.shared.project import PROJECT

KAPPA_COLUMN = "problem.prior.kappa"
TAU_COLUMN = "problem.prior.tau"
DATA_DIR_COLUMN = "problem.data_dir"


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
        x_label="kappa",
        y_label="tau",
        color_label=color_label,
        log_color=log_color,
    )
    plot_panels([table_panel], path)

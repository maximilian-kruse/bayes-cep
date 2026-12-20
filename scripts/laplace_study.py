"""Plots of the calibration of the Laplace approximations of a study over kappa, tau.

Reads `<study>/summary/run_table.csv` (written by `bcep-study collect`) and the run directories of
a Laplace study (one run per prior and data set), and writes into `<study>/summary/laplace/`. The
data sets of the study are the preprocessing runs, one per noise model (named like
`n1000_var0.001`); the study must sweep `problem.data_dir`, `problem.prior.kappa` and
`problem.prior.tau`. The posterior mean is the axial mean of the samples of the approximation and
the standard deviation $s$ its axial standard deviation, both compared with the ground truth.

- `heatmaps_<data>.pdf`: over kappa and tau, one panel per metric the Laplace run reports: the
  coverage of the truth by one and two standard deviations (over all vertices and over those
  without an observation), the median of the absolute error in units of the standard deviation
  and the mean standard deviation. A calibrated Gaussian posterior covers 68.3 % and 95.4 %, and
  has the median 0.67; less coverage means that the posterior is overconfident.
- `calibration_curves.pdf`: one panel per data set, the observed coverage against the nominal
  level of a Gaussian for the center and the four corners of the grid of the prior parameters
  (independent of the results) and the priors given by `--prior`. A calibrated posterior is on the
  diagonal, an overconfident one below it.
- `std_violins_<data>.pdf`: the distribution of the axial standard deviation over the vertices
  with and without an observation, for the same selected priors.
- `std_violins_noise_models.pdf`: the same for the center prior, one violin per data set (noise
  model).
- `fields_<data>.pdf`: the ground truth, the posterior mean, the standard deviation and the
  absolute error in units of the standard deviation on the mesh, for the center prior of the grid.

Only runs in the state `done` are used; the vertices of one field are strongly correlated, so a
coverage is the calibration of one realization, not of many independent ones.

Usage: pixi run python scripts/laplace_study.py STUDY_DIR [--prior KAPPA:TAU ...]
    [--mesh-path FILE] [--data-root DIR]

`--mesh-path` replaces the mesh of the runs, and `--data-root` is a directory holding the
preprocessing runs (`<run id>/results`), used when the data directory of a run does not exist.
"""

import argparse
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from pystuds.directories import CONFIG_RECORD, StudyDirectory

from bayes_cep.mesh.io import load_pyvista_mesh
from bayes_cep.statistics.axial_statistics import compute_axial_data_diff
from bayes_cep.statistics.posterior_calibration import (
    compute_calibration_curve,
    compute_standardized_axial_error,
)
from bayes_cep.visualization import plot_labels
from bayes_cep.visualization.distribution_plots import ViolinPanel
from bayes_cep.visualization.heatmap_plots import TablePanel
from bayes_cep.visualization.line_plots import Line, LinePanel
from bayes_cep.visualization.mesh_plots import FieldPanel, build_axial_angle_panel, plot_fields
from bayes_cep.visualization.panel_plots import plot_panels
from runs.run_types.laplace import LaplaceRunConfig
from runs.shared.posterior_summary import PosteriorSummary, split_at_observed_vertices
from runs.shared.preprocessed_data import PreprocessedData
from runs.shared.project import PROJECT
from runs.shared.study_summary import (
    DATA_DIR_COLUMN,
    KAPPA_COLUMN,
    TAU_COLUMN,
    Prior,
    find_grid_center,
    label_data_set,
    locate_data_dir,
    name_selected_priors,
    pivot_over_prior_grid,
    read_done_runs,
)

OUTPUT_DIRECTORY_NAME = "laplace"
NOMINAL_LEVELS = np.linspace(0.0, 0.99, 100)
# Color range of the standardized error: three standard deviations is far out for a Gaussian
STANDARDIZED_ERROR_COLOR_LIMIT = 3.0
HEATMAP_COLUMNS = 3

# (column of the run table, color bar label)
HEATMAP_METRICS = (
    ("coverage_1sigma", "Coverage of 1 $s$"),
    ("coverage_2sigma", "Coverage of 2 $s$"),
    ("standardized_error_median", f"Median {plot_labels.STANDARDIZED_ABSOLUTE_ERROR}"),
    ("coverage_1sigma_unobserved", "Coverage of 1 $s$, unobserved"),
    ("coverage_2sigma_unobserved", "Coverage of 2 $s$, unobserved"),
    ("axial_std_mean_deg", f"Mean {plot_labels.AXIAL_STANDARD_DEVIATION}"),
)


@dataclass(frozen=True)
class DataSet:
    """The Laplace runs of one data set (noise model) of the study.

    Attributes:
        label (str): Name of the data set.
        data (PreprocessedData): The preprocessed data, with the ground truth.
        runs (pd.DataFrame): The runs of the data set, one per prior.
    """

    label: str
    data: PreprocessedData
    runs: pd.DataFrame


# ==================================================================================================
def main() -> None:
    """Write the plots of the Laplace study given on the command line."""
    arguments = _parse_arguments()
    study = StudyDirectory(arguments.study_dir)
    output_directory = study.summary_dir / OUTPUT_DIRECTORY_NAME
    output_directory.mkdir(exist_ok=True)
    required = frozenset({DATA_DIR_COLUMN, KAPPA_COLUMN, TAU_COLUMN}) | {
        column for column, _ in HEATMAP_METRICS
    }
    done = read_done_runs(study, required)
    data_sets = [
        DataSet(
            label_data_set(Path(str(data_dir)), arguments.data_root),
            PreprocessedData.load(locate_data_dir(Path(str(data_dir)), arguments.data_root)),
            group,
        )
        for data_dir, group in done.groupby(DATA_DIR_COLUMN)
    ]
    for data_set in data_sets:
        _plot_heatmaps(data_set, output_directory)
    selected_priors = [
        name_selected_priors(data_set.runs, arguments.prior) for data_set in data_sets
    ]
    _plot_calibration_curves(study, data_sets, selected_priors, output_directory)
    for data_set, selected in zip(data_sets, selected_priors, strict=True):
        _plot_std_violins(study, data_set, selected, output_directory)
    _plot_std_violins_of_noise_models(study, data_sets, output_directory)
    for data_set in data_sets:
        _plot_center_fields(study, data_set, arguments, output_directory)
    print(f"Wrote the plots into {output_directory}")


def _parse_arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("study_dir", type=Path, help="The directory of the Laplace study.")
    parser.add_argument(
        "--prior",
        action="append",
        default=[],
        type=_parse_prior,
        metavar="KAPPA:TAU",
        help="A prior to show in the calibration curves of every data set; may be repeated.",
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
def _plot_heatmaps(data_set: DataSet, directory: Path) -> None:
    """The metrics of the Laplace runs over the prior grid of a data set, into
    `heatmaps_<data>.pdf`."""
    panels = []
    for column, label in HEATMAP_METRICS:
        taus, kappas, values = pivot_over_prior_grid(
            data_set.runs, column, lambda pair: float(pair.mean())
        )
        panels.append(
            TablePanel(
                values,
                np.asarray(kappas, dtype=np.float64),
                np.asarray(taus, dtype=np.float64),
                title=label,
                x_label=plot_labels.KAPPA,
                y_label=plot_labels.TAU,
            )
        )
    plot_panels(
        panels,
        directory / f"heatmaps_{data_set.label}.pdf",
        max_num_columns=HEATMAP_COLUMNS,
        title=data_set.label,
    )


def _load_posterior(
    study: StudyDirectory, data_set: DataSet, prior: Prior
) -> tuple[PosteriorSummary, np.ndarray]:
    """The posterior summary of the run of a prior and its signed axial error at the vertices.

    Raises:
        SystemExit: If the data set has no run with the prior.
    """
    runs = data_set.runs[
        (data_set.runs[KAPPA_COLUMN] == prior[0]) & (data_set.runs[TAU_COLUMN] == prior[1])
    ]
    if runs.empty:
        raise SystemExit(f"{data_set.label} has no run with kappa {prior[0]:g}, tau {prior[1]:g}.")
    results = study.run_directory(str(runs["run_id"].iloc[0])).path / "results"
    summary = PosteriorSummary.load(results)
    return summary, compute_axial_data_diff(summary.axial_mean, data_set.data.ground_truth)


def _plot_calibration_curves(
    study: StudyDirectory,
    data_sets: list[DataSet],
    selected_priors: list[dict[Prior, str]],
    directory: Path,
) -> None:
    """The calibration curve of the selected priors, one panel per data set, into
    `calibration_curves.pdf`."""
    panels = []
    for data_set, selected in zip(data_sets, selected_priors, strict=True):
        lines = []
        for prior, name in selected.items():
            summary, error = _load_posterior(study, data_set, prior)
            observed = compute_calibration_curve(error, summary.axial_std, NOMINAL_LEVELS)
            lines.append(Line(NOMINAL_LEVELS, observed, name.replace("\n", ", ")))
        lines.append(Line(NOMINAL_LEVELS, NOMINAL_LEVELS, "Calibrated", style="k--"))
        panels.append(
            LinePanel(
                lines,
                title=data_set.label,
                x_label="Nominal coverage",
                y_label="Observed coverage",
            )
        )
    plot_panels(panels, directory / "calibration_curves.pdf", max_num_columns=2)


def _split_std_degrees(
    summary: PosteriorSummary, observed_vertex_indices: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """The axial standard deviation [deg] at the observed and at the unobserved vertices."""
    return split_at_observed_vertices(np.degrees(summary.axial_std), observed_vertex_indices)


def _build_std_violin_panel(
    observed: list[np.ndarray], unobserved: list[np.ndarray], labels: list[str], title: str
) -> ViolinPanel:
    """Violins of the standard deviation, observed and unobserved vertices side by side."""
    return ViolinPanel(
        observed,
        labels,
        second_values=unobserved,
        series_labels=("Observed", "Unobserved"),
        y_label=plot_labels.AXIAL_STANDARD_DEVIATION,
        title=title,
        lower_bound=0.0,
        x_tick_rotation=30.0,
    )


def _plot_std_violins(
    study: StudyDirectory, data_set: DataSet, selected: dict[Prior, str], directory: Path
) -> None:
    """The distribution of the axial standard deviation of the selected priors of a data set, into
    `std_violins_<data>.pdf`."""
    observed, unobserved = [], []
    for prior in selected:
        summary, _ = _load_posterior(study, data_set, prior)
        prior_observed, prior_unobserved = _split_std_degrees(
            summary, data_set.data.observed_vertex_indices
        )
        observed.append(prior_observed)
        unobserved.append(prior_unobserved)
    panel = _build_std_violin_panel(
        observed, unobserved, list(selected.values()), "Axial standard deviation"
    )
    plot_panels(
        [panel],
        directory / f"std_violins_{data_set.label}.pdf",
        panel_size=(max(5.0, 1.3 * len(selected)), 4.5),
        title=data_set.label,
    )


def _plot_std_violins_of_noise_models(
    study: StudyDirectory, data_sets: list[DataSet], directory: Path
) -> None:
    """The distribution of the axial standard deviation of the center prior of every data set,
    into `std_violins_noise_models.pdf`."""
    observed, unobserved = [], []
    for data_set in data_sets:
        summary, _ = _load_posterior(study, data_set, find_grid_center(data_set.runs))
        data_observed, data_unobserved = _split_std_degrees(
            summary, data_set.data.observed_vertex_indices
        )
        observed.append(data_observed)
        unobserved.append(data_unobserved)
    panel = _build_std_violin_panel(
        observed, unobserved, [data_set.label for data_set in data_sets], "Center prior"
    )
    plot_panels(
        [panel],
        directory / "std_violins_noise_models.pdf",
        panel_size=(max(5.0, 1.3 * len(data_sets)), 4.5),
    )


def _plot_center_fields(
    study: StudyDirectory, data_set: DataSet, arguments: argparse.Namespace, directory: Path
) -> None:
    """The truth, the posterior mean, the standard deviation and the standardized error of the
    center prior of a data set on the mesh, into `fields_<data>.pdf`."""
    prior = find_grid_center(data_set.runs)
    summary, error = _load_posterior(study, data_set, prior)
    run_id = str(
        data_set.runs[
            (data_set.runs[KAPPA_COLUMN] == prior[0]) & (data_set.runs[TAU_COLUMN] == prior[1])
        ]["run_id"].iloc[0]
    )
    run_path = study.run_directory(run_id).path
    config = LaplaceRunConfig.from_json_dict(json.loads((run_path / CONFIG_RECORD).read_text()))
    mesh = load_pyvista_mesh(arguments.mesh_path or PROJECT.resolve_path(config.problem.mesh_path))
    standardized = compute_standardized_axial_error(error, summary.axial_std)
    panels = [
        build_axial_angle_panel(mesh, data_set.data.ground_truth, "Ground truth"),
        build_axial_angle_panel(mesh, summary.axial_mean, "Posterior mean"),
        FieldPanel(
            mesh,
            np.degrees(summary.axial_std),
            "Axial standard deviation",
            plot_labels.AXIAL_STANDARD_DEVIATION,
        ),
        FieldPanel(
            mesh,
            np.minimum(standardized, STANDARDIZED_ERROR_COLOR_LIMIT),
            f"Error in units of $s$, {plot_labels.format_prior(*prior)}",
            plot_labels.STANDARDIZED_ABSOLUTE_ERROR,
            cmap="magma",
            clim=(0.0, STANDARDIZED_ERROR_COLOR_LIMIT),
        ),
    ]
    plot_fields(panels, directory / f"fields_{data_set.label}.pdf")


# ==================================================================================================
if __name__ == "__main__":
    main()

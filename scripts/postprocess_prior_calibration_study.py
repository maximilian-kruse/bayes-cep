r"""Pool the moment fits of a study over the patients: the prior parameters of an ensemble.

Reads a study of moment fit runs (`runs.run_types.moment_fit`) that sweeps the field of the
patients, and writes into its `summary/` directory:

- `prior_calibration_best_pairs.csv`: for every patient the pair $(\kappa, \tau)$ of the smallest
  loss, the product $\kappa\tau$ (expected to agree between the patients better than the two
  parameters individually), and the region within a factor of two of the minimum.
- `prior_calibration_out_of_sample.csv`: for every patient the pair that the sum of the loss
  surfaces of the other patients selects, the patient's own loss there against its own minimum
  (the ratio) and the rank of the pair among the grid values. A ratio within a factor of a few and
  a low rank mean that the ensemble gives a usable estimate for a patient that is not fitted.
- `prior_calibration_loss_surfaces.pdf`: the loss surface of every patient and the sum of all.

The pair of the sum of all loss surfaces is printed: the choice for a patient that is not in the
data. A patient is named by the directory of its mesh. Only runs in the state `done` are used.

Usage: pixi run python scripts/postprocess_prior_calibration_study.py STUDY_DIR
"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from pystuds.directories import StudyDirectory

from bayes_cep.prior_calibration.moment_fit import MomentFitResult, pool_losses
from bayes_cep.visualization.panel_plots import plot_panels
from runs.run_types.moment_fit import MOMENT_FIT_RESULT_FILE_NAME, build_loss_surface_panel


def main() -> None:
    arguments = _parse_arguments()
    study = StudyDirectory(arguments.study_dir)
    table = pd.read_csv(study.summary_dir / "run_table.csv")
    results = _read_results(study, table[table["state"] == "done"]["run_id"])
    if len(results) < 2:
        raise SystemExit(f"At least two finished runs are needed, found {len(results)}.")
    first = next(iter(results.values()))
    for label, result in results.items():
        if not (
            np.array_equal(result.kappas, first.kappas) and np.array_equal(result.taus, first.taus)
        ):
            raise SystemExit(f"The grid of {label} differs from the others; they cannot be pooled.")

    pd.DataFrame(_best_pairs(results)).to_csv(
        study.summary_dir / "prior_calibration_best_pairs.csv", index=False
    )
    pd.DataFrame(_out_of_sample(results)).to_csv(
        study.summary_dir / "prior_calibration_out_of_sample.csv", index=False
    )
    pooled = pool_losses(list(results.values()))
    row, column = np.unravel_index(np.argmin(pooled), pooled.shape)
    pooled_kappa, pooled_tau = first.kappas[row], first.taus[column]
    print(f"all {len(results)} patients pooled: kappa {pooled_kappa:g}, tau {pooled_tau:g}")
    panels = [
        build_loss_surface_panel(result.loss, first.kappas, first.taus, label)
        for label, result in results.items()
    ]
    panels.append(build_loss_surface_panel(pooled, first.kappas, first.taus, "sum of all"))
    plot_panels(panels, study.summary_dir / "prior_calibration_loss_surfaces.pdf")
    print(f"Wrote the summary into {study.summary_dir}")


def _parse_arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("study_dir", type=Path, help="The directory of the moment fit study.")
    return parser.parse_args()


def _read_results(study: StudyDirectory, run_ids: pd.Series[str]) -> dict[str, MomentFitResult]:
    """The result of every finished run, by the name of the directory of its mesh."""
    results = {}
    for run_id in run_ids:
        directory = study.run_directory(run_id)
        label = Path(directory.read_config()["mesh_path"]).parent.name
        if label in results:
            raise SystemExit(f"Two runs have the mesh directory {label}; the patients differ.")
        results[label] = MomentFitResult.load(directory.results_path / MOMENT_FIT_RESULT_FILE_NAME)
    return results


def _best_pairs(results: dict[str, MomentFitResult]) -> list[dict[str, object]]:
    """The best pair of every patient and the region within a factor of two of its minimum."""
    rows = []
    for label, result in results.items():
        kappa, tau = result.best_parameters()
        grid_rows, grid_columns = np.nonzero(result.loss <= 2 * result.loss.min())
        products = result.kappas[grid_rows] * result.taus[grid_columns]
        rows.append(
            {
                "patient": label,
                "kappa": kappa,
                "tau": tau,
                "kappa_tau_product": kappa * tau,
                "loss": float(result.loss.min()),
                "kappa_min_within_2x": float(result.kappas[grid_rows].min()),
                "kappa_max_within_2x": float(result.kappas[grid_rows].max()),
                "product_min_within_2x": float(products.min()),
                "product_max_within_2x": float(products.max()),
            }
        )
    return rows


def _out_of_sample(results: dict[str, MomentFitResult]) -> list[dict[str, object]]:
    """For every patient, the pair of the other patients and its quality for the patient."""
    rows = []
    for held_out, held_out_result in results.items():
        pooled = pool_losses([result for label, result in results.items() if label != held_out])
        row, column = np.unravel_index(np.argmin(pooled), pooled.shape)
        own_loss = held_out_result.loss
        loss_there = float(own_loss[row, column])
        rows.append(
            {
                "held_out": held_out,
                "pooled_kappa": float(held_out_result.kappas[row]),
                "pooled_tau": float(held_out_result.taus[column]),
                "own_loss_there": loss_there,
                "own_minimum": float(own_loss.min()),
                "ratio": loss_there / float(own_loss.min()),
                "rank": int(np.sum(own_loss < loss_there)) + 1,
                "num_grid_values": own_loss.size,
            }
        )
    return rows


if __name__ == "__main__":
    main()

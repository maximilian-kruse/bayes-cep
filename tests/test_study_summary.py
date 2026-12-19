"""The helpers the post-processing scripts share, in `runs/shared/study_summary.py`."""

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from pystuds.directories import CONFIG_RECORD, StudyDirectory

from runs.shared.study_summary import (
    DATA_DIR_COLUMN,
    KAPPA_COLUMN,
    TAU_COLUMN,
    find_best_seed_run_id,
    label_data_set,
    locate_data_dir,
    pivot_over_prior_grid,
    rank_priors,
    read_done_runs,
    read_heldout_scores,
)


def _study_with_table(root: Path, table: pd.DataFrame) -> StudyDirectory:
    (root / "summary").mkdir(parents=True)
    table.to_csv(root / "summary" / "run_table.csv", index=False)
    return StudyDirectory(root)


def test_only_the_done_runs_of_a_study_are_read(tmp_path: Path) -> None:
    table = pd.DataFrame({"run_id": ["a", "b"], "state": ["done", "failed"], "loss": [1.0, 2.0]})
    study = _study_with_table(tmp_path / "study", table)

    done = read_done_runs(study, frozenset({"loss"}))

    assert list(done["run_id"]) == ["a"]


def test_a_study_without_done_runs_or_a_required_column_is_reported(tmp_path: Path) -> None:
    pending = _study_with_table(
        tmp_path / "pending", pd.DataFrame({"run_id": ["a"], "state": ["pending"]})
    )
    done = _study_with_table(tmp_path / "done", pd.DataFrame({"run_id": ["a"], "state": ["done"]}))

    with pytest.raises(SystemExit, match="no run in the state done"):
        read_done_runs(pending, frozenset())
    with pytest.raises(SystemExit, match="loss"):
        read_done_runs(done, frozenset({"loss"}))


def test_a_missing_data_directory_is_looked_up_in_the_data_root(tmp_path: Path) -> None:
    missing = Path("/cluster/preprocessing/abcd1234/results")

    assert locate_data_dir(missing, tmp_path) == tmp_path / "abcd1234" / "results"
    assert locate_data_dir(missing, None) == missing
    assert locate_data_dir(tmp_path, tmp_path / "elsewhere") == tmp_path


def test_values_are_placed_on_the_grid_of_the_prior_parameters() -> None:
    runs = pd.DataFrame(
        {
            KAPPA_COLUMN: [0.1, 0.1, 0.2, 0.2, 0.2],
            TAU_COLUMN: [1.0, 2.0, 1.0, 2.0, 2.0],
            "value": [1.0, 2.0, 3.0, 4.0, 6.0],
        }
    )

    taus, kappas, values = pivot_over_prior_grid(runs, "value", pd.Series.mean)

    assert taus == [1.0, 2.0]
    assert kappas == [0.1, 0.2]
    np.testing.assert_array_equal(values, [[1.0, 3.0], [2.0, 5.0]])


def _runs_over_priors_and_seeds() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "run_id": list("abcdef"),
            KAPPA_COLUMN: [0.1, 0.1, 0.2, 0.2, 0.3, 0.3],
            TAU_COLUMN: [1.0, 1.0, 1.0, 1.0, 1.0, 1.0],
            "error_mean_deg": [4.0, 6.0, 3.0, np.nan, 9.0, 11.0],
            "loss_final": [10.0, 8.0, 7.0, 5.0, 3.0, 2.0],
        }
    )


def test_priors_are_ranked_by_the_mean_over_their_seeds_ignoring_non_finite_values() -> None:
    ranking = rank_priors(_runs_over_priors_and_seeds(), "error_mean_deg")

    # kappa 0.2 has one finite error (3), kappa 0.1 has the mean 5, kappa 0.3 the mean 10
    assert list(ranking.index) == [(0.2, 1.0), (0.1, 1.0), (0.3, 1.0)]
    assert list(ranking) == [3.0, 5.0, 10.0]
    with pytest.raises(ValueError, match="finite"):
        rank_priors(_runs_over_priors_and_seeds().assign(error_mean_deg=np.nan), "error_mean_deg")


def test_the_best_seed_of_a_prior_is_its_run_of_the_lowest_final_loss() -> None:
    runs = _runs_over_priors_and_seeds()

    assert find_best_seed_run_id(runs, 0.1, 1.0) == "b"
    assert find_best_seed_run_id(runs, 0.2, 1.0) == "d"
    with pytest.raises(ValueError, match="finite final loss"):
        find_best_seed_run_id(runs, 0.5, 1.0)


def test_the_held_out_score_of_a_pair_is_the_mean_over_its_folds_and_needs_every_fold(
    tmp_path: Path,
) -> None:
    folds = pd.DataFrame(
        {
            "run_id": list("abcde"),
            "state": ["done"] * 5,
            DATA_DIR_COLUMN: ["d"] * 5,
            KAPPA_COLUMN: [0.1, 0.1, 0.2, 0.2, 0.3],
            TAU_COLUMN: [1.0] * 5,
            "heldout_negative_log_predictive": [1.0, 3.0, 5.0, 7.0, 0.0],
            "heldout_rmse": [0.1, 0.3, 0.5, 0.7, 0.0],
        }
    )
    study = _study_with_table(tmp_path / "cv", folds)

    scores = read_heldout_scores(study)

    # kappa 0.3 has one fold of two: it is not comparable and left out
    assert list(scores[KAPPA_COLUMN]) == [0.1, 0.2]
    assert list(scores["mean_negative_log_predictive"]) == [2.0, 6.0]
    assert list(scores["num_folds"]) == [2, 2]


def test_a_data_set_is_named_by_its_observations_or_else_by_its_directory(tmp_path: Path) -> None:
    run = tmp_path / "abcd1234"
    (run / "results").mkdir(parents=True)

    assert label_data_set(run / "results", None) == "abcd1234"

    observations = {"num_observations": 1000, "noise_variance": 1e-3}
    (run / CONFIG_RECORD).write_text(json.dumps({"observations": observations}))

    assert label_data_set(run / "results", None) == "n1000_var0.001"

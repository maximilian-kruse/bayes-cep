"""The helpers the post-processing scripts share, in `runs/shared/study_summary.py`."""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from pystuds.directories import StudyDirectory

from runs.shared.study_summary import (
    KAPPA_COLUMN,
    TAU_COLUMN,
    locate_data_dir,
    pivot_over_prior_grid,
    read_done_runs,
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

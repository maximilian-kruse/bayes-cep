"""The post-processing scripts of `scripts/postprocess/` on small fabricated studies."""

import argparse
import importlib.util
import json
from pathlib import Path
from types import ModuleType

import numpy as np
import pandas as pd
import pytest
from pystuds.directories import StudyDirectory

from bayes_cep.mcmc.diagnostics import ChainMoments, pool_chain_moments
from runs.shared.study_summary import (
    DATA_DIR_COLUMN,
    KAPPA_COLUMN,
    TAU_COLUMN,
    locate_data_dir,
    pivot_over_prior_grid,
    read_done_runs,
)

SCRIPTS = Path(__file__).resolve().parents[1] / "scripts" / "postprocess"


def _load_script(name: str) -> ModuleType:
    spec = importlib.util.spec_from_file_location(name, SCRIPTS / f"{name}.py")
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


# ==================================================================================================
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


# ==================================================================================================
def _map_runs(rng: np.random.Generator) -> pd.DataFrame:
    rows = [
        {
            DATA_DIR_COLUMN: data_dir,
            "data_set": f"n_{data_dir}",
            KAPPA_COLUMN: kappa,
            TAU_COLUMN: tau,
            "skill_score": rng.normal(),
            "error_mean_deg": abs(rng.normal()) * 10,
            "score": rng.normal(),
            "num_observations": 10,
        }
        for data_dir in ("a", "b")
        for kappa in (0.1, 0.5, 1.0)
        for tau in (1.0, 5.0, 10.0)
    ]
    return pd.DataFrame(rows)


def test_selection_script_writes_one_summary_per_way_to_select(
    tmp_path: Path, rng: np.random.Generator
) -> None:
    script = _load_script("prior_selection_study")
    runs = _map_runs(rng)

    script._write_known_truth(runs, tmp_path)
    script._write_selection(runs, tmp_path, script.EVIDENCE)

    written = {path.name for path in tmp_path.iterdir()}
    assert written == {
        "prior_selection_known_truth.csv",
        "heatmap_mean_skill.pdf",
        "heatmap_mean_error.pdf",
        "prior_selection_evidence.csv",
        "prior_selection_evidence_validation.csv",
        "heatmap_mean_evidence.pdf",
    }
    validation = pd.read_csv(tmp_path / "prior_selection_evidence_validation.csv")
    assert len(validation) == 2  # one row per data set


def test_the_summary_of_a_pair_needs_a_finite_value_in_every_data_set(
    rng: np.random.Generator,
) -> None:
    script = _load_script("prior_selection_study")
    runs = _map_runs(rng)
    runs.loc[(runs[DATA_DIR_COLUMN] == "b") & (runs[KAPPA_COLUMN] == 0.1), "skill_score"] = np.nan

    averaged = script._average_over_data_sets(runs, "skill_score")

    assert 0.1 not in set(averaged[KAPPA_COLUMN])
    assert len(averaged) == 6


# ==================================================================================================
def _fake_finished_chain(
    run_dir: Path, chain: np.ndarray, burn_in: int, data_dir: Path
) -> ChainMoments:
    """The files of a finished MCMC run that the pooling reads, from the moments of `chain`."""
    results = run_dir / "results"
    results.mkdir(parents=True)
    kept = chain[burn_in:]
    resultant = np.exp(2j * kept).mean(axis=0)
    mean, std = np.angle(resultant) / 2, 0.5 * np.sqrt(-2.0 * np.log(np.abs(resultant)))
    effective = np.full(chain.shape[1], 10.0)
    script = _load_script("mcmc_study")
    np.save(results / script.MEAN_FILE, mean)
    np.save(results / script.STD_FILE, std)
    np.save(results / script.ESS_FILE, effective)
    (run_dir / "status.json").write_text(json.dumps({"state": "done"}))
    (run_dir / "config.json").write_text(
        json.dumps(
            {
                "diagnostics": {"burn_in": burn_in},
                "num_samples": chain.shape[0],
                "problem": {"data_dir": str(data_dir)},
            }
        )
    )
    return ChainMoments(kept.shape[0], mean, std**2, effective)


def test_the_pooled_files_are_those_of_pooling_the_recorded_moments(
    tmp_path: Path, rng: np.random.Generator
) -> None:
    script = _load_script("mcmc_study")
    data_dir = tmp_path / "data"
    data_dir.mkdir()
    np.save(data_dir / script.GROUND_TRUTH_FILE, np.full(6, 0.3))
    chains = [0.3 + 0.1 * rng.normal(size=(60, 6)) for _ in range(2)]
    moments = [
        _fake_finished_chain(tmp_path / f"run{index}", chain, 10, data_dir)
        for index, chain in enumerate(chains)
    ]
    group = pd.DataFrame({"run_dir": [tmp_path / "run0", tmp_path / "run1"]})
    output = tmp_path / "pooled"

    script._pool_group(group, output, argparse.Namespace(samples=False))

    expected = pool_chain_moments(moments)
    np.testing.assert_allclose(np.load(output / "pooled_axial_mean.npy"), expected.axial_mean)
    np.testing.assert_allclose(np.load(output / "rhat_summary.npy"), expected.rhat_between_within)
    summary = json.loads((output / "pooled_summary.json").read_text())
    assert summary["num_chains"] == 2
    assert summary["num_samples"] == 100


def test_a_group_of_one_chain_is_not_pooled() -> None:
    script = _load_script("mcmc_study")
    table = pd.DataFrame(
        {"algorithm": ["PCN", "PCN", "MALA"], "step_width": [0.1, 0.1, 0.1], "run_id": list("abc")}
    )

    groups = script._group_by_seed({"study": table})

    assert [key for key, _ in groups] == [("study", "PCN", 0.1)]

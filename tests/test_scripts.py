"""The post-processing scripts of `scripts/postprocess/` on small fabricated studies."""

import argparse
import json
from pathlib import Path
from types import ModuleType

import numpy as np
import pandas as pd

from bayes_cep.mcmc.diagnostics import ChainMoments, pool_chain_moments
from runs.shared.study_summary import DATA_DIR_COLUMN, KAPPA_COLUMN, TAU_COLUMN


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
    prior_selection_script: ModuleType, tmp_path: Path, rng: np.random.Generator
) -> None:
    script = prior_selection_script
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
    prior_selection_script: ModuleType, rng: np.random.Generator
) -> None:
    script = prior_selection_script
    runs = _map_runs(rng)
    runs.loc[(runs[DATA_DIR_COLUMN] == "b") & (runs[KAPPA_COLUMN] == 0.1), "skill_score"] = np.nan

    averaged = script._average_over_data_sets(runs, "skill_score")

    assert 0.1 not in set(averaged[KAPPA_COLUMN])
    assert len(averaged) == 6


# ==================================================================================================
def _fake_finished_chain(
    script: ModuleType, run_dir: Path, chain: np.ndarray, burn_in: int, data_dir: Path
) -> ChainMoments:
    """The files of a finished MCMC run that the pooling reads, from the moments of `chain`."""
    results = run_dir / "results"
    results.mkdir(parents=True)
    kept = chain[burn_in:]
    resultant = np.exp(2j * kept).mean(axis=0)
    mean, std = np.angle(resultant) / 2, 0.5 * np.sqrt(-2.0 * np.log(np.abs(resultant)))
    effective = np.full(chain.shape[1], 10.0)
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
    mcmc_study_script: ModuleType, tmp_path: Path, rng: np.random.Generator
) -> None:
    script = mcmc_study_script
    data_dir = tmp_path / "data"
    data_dir.mkdir()
    np.save(data_dir / script.GROUND_TRUTH_FILE, np.full(6, 0.3))
    chains = [0.3 + 0.1 * rng.normal(size=(60, 6)) for _ in range(2)]
    moments = [
        _fake_finished_chain(script, tmp_path / f"run{index}", chain, 10, data_dir)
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


def test_a_group_of_one_chain_is_not_pooled(mcmc_study_script: ModuleType) -> None:
    script = mcmc_study_script
    table = pd.DataFrame(
        {"algorithm": ["PCN", "PCN", "MALA"], "step_width": [0.1, 0.1, 0.1], "run_id": list("abc")}
    )

    groups = script._group_by_seed({"study": table})

    assert [key for key, _ in groups] == [("study", "PCN", 0.1)]

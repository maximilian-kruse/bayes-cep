"""The post-processing scripts of `scripts/` on small fabricated studies."""

import argparse
import json
from pathlib import Path
from types import ModuleType

import numpy as np
import pandas as pd
import pytest
from pystuds.directories import StudyDirectory

from bayes_cep.mcmc.diagnostics import ChainMoments, pool_chain_moments
from runs.run_types.map import MapErrors
from runs.shared.posterior_summary import PosteriorSummary
from runs.shared.preprocessed_data import PreprocessedData
from runs.shared.study_summary import (
    DATA_DIR_COLUMN,
    KAPPA_COLUMN,
    TAU_COLUMN,
    name_selected_priors,
)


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


# ==================================================================================================
def _runs_of_two_priors_and_seeds(rng: np.random.Generator) -> pd.DataFrame:
    rows = [
        {
            "run_id": f"{kappa}_{tau}_{seed}",
            KAPPA_COLUMN: kappa,
            TAU_COLUMN: tau,
            "initial_guess.seed": seed,
            "loss_final": 100.0 * kappa + rng.uniform(0.0, 1.0),
            "error_mean_deg": 5.0 * tau + kappa + 0.01 * seed,  # lowest for tau 1, then kappa 0.1
            "error_median_deg": 3.0 * tau,
            "error_p90_deg": 8.0 * tau,
            "error_p99_deg": 12.0 * tau,
        }
        for kappa in (0.1, 0.2)
        for tau in (1.0, 2.0)
        for seed in (0, 1, 2)
    ]
    return pd.DataFrame(rows)


def test_the_map_study_writes_the_heldout_heatmaps(
    map_study_script: ModuleType, tmp_path: Path
) -> None:
    folds = pd.DataFrame(
        {
            KAPPA_COLUMN: [0.1, 0.1, 0.2, 0.2],
            TAU_COLUMN: [1.0, 2.0, 1.0, 2.0],
            "mean_negative_log_predictive": [1.0, 2.0, 3.0, 4.0],
            "mean_heldout_rmse": [0.1, 0.2, 0.3, 0.4],
        }
    )

    map_study_script._plot_heldout_heatmaps(folds, "data", tmp_path)

    assert {path.name for path in tmp_path.glob("*.pdf")} == {
        "heatmap_data_heldout_negative_log_predictive.pdf",
        "heatmap_data_heldout_rmse.pdf",
    }


def test_the_map_study_writes_the_error_band_plot(
    map_study_script: ModuleType, tmp_path: Path, rng: np.random.Generator
) -> None:
    map_study_script._plot_error_bands(_runs_of_two_priors_and_seeds(rng), "data", tmp_path)

    assert [path.name for path in tmp_path.iterdir()] == ["error_bands_data.pdf"]


def test_the_seed_spread_of_the_selected_priors_is_one_figure_per_metric(
    map_study_script: ModuleType, tmp_path: Path, rng: np.random.Generator
) -> None:
    script = map_study_script
    runs = _runs_of_two_priors_and_seeds(rng).assign(**{DATA_DIR_COLUMN: "d"})
    data = PreprocessedData(
        np.zeros(2), np.zeros(2), np.array([0]), np.array([0.0]), noise_variance=1e-3
    )
    data_sets = [script.DataSet(label, "d", data, runs) for label in ("first", "second")]
    selected = [{(0.1, 1.0): "best: 0.1, 1", (0.2, 2.0): "worst: 0.2, 2"}] * 2

    script._plot_seed_spread(data_sets, selected, tmp_path)

    assert {path.name for path in tmp_path.iterdir()} == {
        "seed_spread_final_loss.pdf",
        "seed_spread_mean_error.pdf",
    }


def test_the_selected_priors_are_the_center_and_the_corners_of_the_grid(
    map_study_script: ModuleType,
) -> None:
    grid = pd.DataFrame(
        [(kappa, tau) for kappa in (0.1, 0.2, 0.4) for tau in (1.0, 2.0, 4.0)],
        columns=[KAPPA_COLUMN, TAU_COLUMN],
    )

    names = name_selected_priors(grid, [(0.1, 2.0)])

    assert list(names)[0] == (0.2, 2.0)
    assert set(names) == {(0.2, 2.0), (0.1, 1.0), (0.1, 4.0), (0.4, 1.0), (0.4, 4.0), (0.1, 2.0)}
    assert "Center" in names[(0.2, 2.0)]
    assert "Center" not in names[(0.1, 2.0)]  # an extra prior has no role


def test_the_whole_grid_must_be_cross_validated(map_study_script: ModuleType) -> None:
    grid = pd.DataFrame(
        [(kappa, tau) for kappa in (0.1, 0.2) for tau in (1.0, 2.0)],
        columns=[KAPPA_COLUMN, TAU_COLUMN],
    ).assign(**{DATA_DIR_COLUMN: "dir"})
    data_set = map_study_script.DataSet("data", "dir", None, grid)

    map_study_script._check_grid_is_cross_validated([data_set], grid)
    with pytest.raises(SystemExit, match="whole grid"):
        map_study_script._check_grid_is_cross_validated([data_set], grid.iloc[1:])


def test_a_prior_with_several_roles_is_named_once_with_all_of_them(
    map_study_script: ModuleType, rng: np.random.Generator
) -> None:
    runs = _runs_of_two_priors_and_seeds(rng)

    names = name_selected_priors(runs, [])

    # On a grid of two values per axis the center (the upper middle value) is also a corner
    assert set(names) == {(0.1, 1.0), (0.1, 2.0), (0.2, 1.0), (0.2, 2.0)}
    assert names[(0.2, 2.0)].startswith("Center = High")
    with pytest.raises(SystemExit, match="no run"):
        name_selected_priors(runs, [(0.9, 9.0)])


def test_the_errors_of_the_seeds_are_pooled_and_split_into_observed_and_unobserved(
    map_study_script: ModuleType, tmp_path: Path
) -> None:
    study = StudyDirectory(tmp_path)
    # Two runs on a mesh of four vertices, of which the second and the fourth are observed; the
    # axial error is at the three used vertices. The prior mean is the same in both runs.
    for run_id, offset in (("a", 0.0), ("b", 10.0)):
        MapErrors(
            axial_error=np.radians([-30.0, 0.0, 45.0]).astype(np.float32),
            activation_time_error=np.array([1.0, 2.0, 3.0, 4.0], dtype=np.float32) + offset,
            prior_mean_axial_error=np.radians([60.0, -80.0, 10.0]).astype(np.float32),
            prior_mean_activation_time_error=np.array([5.0, 6.0, 7.0, 8.0], dtype=np.float32),
        ).save(study.run_directory(run_id).path / "results")
    observed = np.array([1, 3])

    pooled = map_study_script.pool_errors(study, ["a", "b"], observed)
    prior_mean = map_study_script.read_prior_mean_errors(study, "a", observed)

    np.testing.assert_allclose(pooled.axial_error_degrees, [30, 0, 45, 30, 0, 45], atol=1e-4)
    np.testing.assert_array_equal(pooled.observed_activation_time_error, [2.0, 4.0, 12.0, 14.0])
    np.testing.assert_array_equal(pooled.unobserved_activation_time_error, [1.0, 3.0, 11.0, 13.0])
    np.testing.assert_allclose(prior_mean.axial_error_degrees, [60, 80, 10], atol=1e-4)
    np.testing.assert_array_equal(prior_mean.observed_activation_time_error, [6.0, 8.0])
    np.testing.assert_array_equal(prior_mean.unobserved_activation_time_error, [5.0, 7.0])
    with pytest.raises(SystemExit, match="Run the study again"):
        map_study_script.pool_errors(study, ["missing"], observed)


def test_the_best_prior_by_the_held_out_score_is_chosen_among_the_priors_of_the_study(
    map_study_script: ModuleType, rng: np.random.Generator
) -> None:
    script = map_study_script
    runs = _runs_of_two_priors_and_seeds(rng).assign(**{DATA_DIR_COLUMN: "d"})
    data = PreprocessedData(
        np.zeros(2), np.zeros(2), np.array([0]), np.array([0.0]), noise_variance=1e-3
    )
    data_set = script.DataSet("data", "d", data, runs)
    scores = pd.DataFrame(
        {
            DATA_DIR_COLUMN: ["d", "d", "d", "other"],
            KAPPA_COLUMN: [0.1, 0.2, 0.9, 0.2],
            TAU_COLUMN: [1.0, 2.0, 1.0, 2.0],
            # The lowest score of the data set is that of a pair that has no run, and the lowest
            # of all belongs to another data set
            "mean_negative_log_predictive": [3.0, 2.0, 0.5, -9.0],
        }
    )

    assert script._find_best_prior(data_set, script.ERROR_CRITERION, None) == (0.1, 1.0)
    assert script._find_best_prior(data_set, script.HELDOUT_CRITERION, scores) == (0.2, 2.0)


def test_the_violins_of_the_best_priors_show_the_prior_mean_next_to_each(
    map_study_script: ModuleType, tmp_path: Path, rng: np.random.Generator
) -> None:
    script = map_study_script
    study = StudyDirectory(tmp_path / "study")
    num_vertices, num_used = 40, 30
    data = PreprocessedData(
        np.zeros(num_vertices),
        np.zeros(num_vertices),
        np.arange(0, num_vertices, 4),
        np.zeros(10),
        noise_variance=1e-3,
    )
    runs = _runs_of_two_priors_and_seeds(rng).assign(**{DATA_DIR_COLUMN: "d"})
    for run_id in runs["run_id"]:
        MapErrors(
            axial_error=rng.uniform(-1.5, 1.5, num_used).astype(np.float32),
            activation_time_error=rng.normal(size=num_vertices).astype(np.float32),
            prior_mean_axial_error=rng.uniform(-1.5, 1.5, num_used).astype(np.float32),
            prior_mean_activation_time_error=rng.normal(size=num_vertices).astype(np.float32),
        ).save(study.run_directory(run_id).path / "results")
    data_sets = [script.DataSet(label, "d", data, runs) for label in ("first", "second")]
    best = [(0.1, 1.0), (0.2, 2.0)]
    selected = {(0.1, 1.0): "best error: 0.1, 1", (0.2, 2.0): "worst error: 0.2, 2"}

    script._plot_selected_priors(study, data_sets[0], selected, tmp_path)
    script._plot_noise_models(study, data_sets, best, "error", tmp_path)

    assert {path.name for path in tmp_path.glob("*.pdf")} == {
        "violins_first.pdf",
        "noise_models_error_violins.pdf",
        "noise_models_error_error_cdf.pdf",
    }


def test_the_laplace_study_writes_the_heatmaps_and_calibration_curves(
    laplace_study_script: ModuleType, tmp_path: Path, rng: np.random.Generator
) -> None:
    script = laplace_study_script
    study = StudyDirectory(tmp_path / "study")
    num_vertices = 50
    data = PreprocessedData(
        np.zeros(num_vertices),
        np.zeros(num_vertices),
        np.arange(0, num_vertices, 5),
        np.zeros(10),
        noise_variance=1e-3,
    )
    pairs = [(kappa, tau) for kappa in (0.1, 0.2) for tau in (1.0, 2.0)]
    rows = []
    for index, (kappa, tau) in enumerate(pairs):
        run_id = f"run{index}"
        PosteriorSummary(
            axial_mean=0.1 * rng.normal(size=num_vertices),
            axial_std=rng.uniform(0.05, 0.15, num_vertices),
        ).save(study.run_directory(run_id).path / "results")
        rows.append(
            {
                "run_id": run_id,
                KAPPA_COLUMN: kappa,
                TAU_COLUMN: tau,
                **{column: 0.5 for column, _ in script.HEATMAP_METRICS},
            }
        )
    data_sets = [script.DataSet(label, data, pd.DataFrame(rows)) for label in ("first", "second")]
    selected = [name_selected_priors(data_set.runs, []) for data_set in data_sets]

    script._plot_heatmaps(data_sets[0], tmp_path)
    script._plot_calibration_curves(study, data_sets, selected, tmp_path)
    script._plot_std_violins(study, data_sets[0], selected[0], tmp_path)
    script._plot_std_violins_of_noise_models(study, data_sets, tmp_path)

    assert {path.name for path in tmp_path.glob("*.pdf")} == {
        "heatmaps_first.pdf",
        "calibration_curves.pdf",
        "std_violins_first.pdf",
        "std_violins_noise_models.pdf",
    }

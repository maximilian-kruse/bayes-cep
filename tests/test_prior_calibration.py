import numpy as np
import pytest

from bayes_cep.prior_calibration.cross_validation import (
    HeldOutSplitSettings,
    compute_gaussian_negative_log_predictive,
)
from bayes_cep.prior_calibration.selection import compute_laplace_log_evidence, validate_selection


def test_log_evidence_is_the_negative_loss_plus_half_the_log_determinant_ratio() -> None:
    assert compute_laplace_log_evidence(10.0, -4.0) == -12.0


def test_a_score_that_ranks_like_the_skill_has_no_regret() -> None:
    skill = np.array([0.1, 0.5, 0.3, 0.9, 0.2])

    result = validate_selection(10.0 * skill, skill)

    assert result.selected_index == result.skill_index == 3
    assert result.regret == 0.0
    assert result.rank_correlation == pytest.approx(1.0)


def test_a_score_that_ranks_against_the_skill_loses_skill() -> None:
    skill = np.array([0.1, 0.5, 0.3, 0.9, 0.2])

    result = validate_selection(-skill, skill)

    assert result.rank_correlation == pytest.approx(-1.0)
    assert result.regret == pytest.approx(skill.max() - skill.min())


def test_selection_validation_needs_finite_vectors_of_three_cells() -> None:
    with pytest.raises(ValueError, match="at least 3"):
        validate_selection(np.ones(2), np.ones(2))
    with pytest.raises(ValueError, match="finite"):
        validate_selection(np.array([1.0, np.nan, 3.0]), np.ones(3))


def test_the_folds_are_disjoint_and_cover_all_observations() -> None:
    num_observations, num_folds = 23, 4
    held_out_folds, training_folds = [], []
    for fold_index in range(num_folds):
        training, held_out = HeldOutSplitSettings(num_folds, fold_index, seed=3).split(
            num_observations
        )
        held_out_folds.append(held_out)
        training_folds.append(training)
        assert set(training).isdisjoint(held_out)
        assert len(training) + len(held_out) == num_observations

    all_held_out = np.concatenate(held_out_folds)
    np.testing.assert_array_equal(np.sort(all_held_out), np.arange(num_observations))


def test_the_split_depends_on_the_seed_only() -> None:
    first = HeldOutSplitSettings(4, 1, seed=3).split(40)
    again = HeldOutSplitSettings(4, 1, seed=3).split(40)
    other = HeldOutSplitSettings(4, 1, seed=4).split(40)

    np.testing.assert_array_equal(first[1], again[1])
    assert not np.array_equal(first[1], other[1])


def test_split_settings_are_validated() -> None:
    with pytest.raises(ValueError, match="num_folds"):
        HeldOutSplitSettings(1, 0, 0)
    with pytest.raises(ValueError, match="fold_index"):
        HeldOutSplitSettings(4, 4, 0)
    with pytest.raises(ValueError, match="Cannot split"):
        HeldOutSplitSettings(4, 0, 0).split(3)


def test_negative_log_predictive_is_the_gaussian_density_of_the_residuals() -> None:
    residuals = np.array([0.1, -0.2, 0.3])
    variance = 0.04

    score = compute_gaussian_negative_log_predictive(residuals, variance)

    density = np.exp(-(residuals**2) / (2 * variance)) / np.sqrt(2 * np.pi * variance)
    assert score == pytest.approx(-np.log(density).mean())

"""Axial (mod pi) statistics: nothing may depend on the branch of an angle."""

import numpy as np

from bayes_cep.statistics.axial_error_metrics import (
    compute_absolute_axial_error_degrees,
    compute_axial_error_metrics,
    compute_empirical_cdf,
    compute_skill_score,
)
from bayes_cep.statistics.axial_statistics import (
    compute_axial_mean_and_std,
    wrap_axial_angles,
)


def test_wrapped_angles_lie_in_the_principal_branch(rng: np.random.Generator) -> None:
    wrapped = wrap_axial_angles(rng.uniform(-20.0, 20.0, size=1000))

    assert wrapped.max() <= np.pi / 2
    assert wrapped.min() > -np.pi / 2


def test_wrapping_is_invariant_to_shifts_by_pi(rng: np.random.Generator) -> None:
    angles = rng.uniform(-1.0, 1.0, size=100)

    np.testing.assert_allclose(
        wrap_axial_angles(angles + 3 * np.pi), wrap_axial_angles(angles), atol=1e-12
    )


def test_axial_mean_and_std_do_not_see_the_branch(rng: np.random.Generator) -> None:
    angles = 0.3 + 0.05 * rng.normal(size=(500, 4))
    flipped = angles + np.pi * rng.integers(0, 2, size=angles.shape)

    mean, std = compute_axial_mean_and_std(angles)
    mean_flipped, std_flipped = compute_axial_mean_and_std(flipped)

    np.testing.assert_allclose(wrap_axial_angles(mean - mean_flipped), 0.0, atol=1e-10)
    np.testing.assert_allclose(std, std_flipped, atol=1e-10)
    np.testing.assert_allclose(std, 0.05, rtol=0.15)


def test_empirical_cdf_is_sorted_and_runs_from_one_over_n_to_one() -> None:
    sorted_values, fractions = compute_empirical_cdf(np.array([3.0, 1.0, 2.0, 4.0]))

    np.testing.assert_array_equal(sorted_values, [1.0, 2.0, 3.0, 4.0])
    np.testing.assert_allclose(fractions, [0.25, 0.5, 0.75, 1.0])


def test_skill_score_is_one_for_no_error_and_zero_at_the_baseline() -> None:
    assert compute_skill_score(0.0, 20.0) == 1.0
    assert compute_skill_score(20.0, 20.0) == 0.0


def test_error_metrics_of_a_perfect_field_and_of_a_perpendicular_one() -> None:
    perfect = compute_axial_error_metrics(np.zeros(10))
    perpendicular = compute_axial_error_metrics(np.full(10, np.pi / 2))

    assert perfect["error_mean_deg"] == 0.0
    assert perfect["axial_concentration"] == 1.0
    assert perpendicular["error_max_deg"] == 90.0
    assert perpendicular["axial_concentration"] == -1.0


def test_the_absolute_axial_error_is_in_degrees_and_stays_within_its_bounds() -> None:
    # A single-precision difference can exceed pi/2 by rounding: the clip removes only that
    difference = np.array([-np.pi / 2 - 1e-6, -0.5 * np.pi / 2, 0.0, np.pi / 2], dtype=np.float32)

    error = compute_absolute_axial_error_degrees(difference)

    assert error.dtype == np.float64
    np.testing.assert_allclose(error, [90.0, 45.0, 0.0, 90.0], atol=1e-5)

"""The correlation length of a fiber-angle field estimated from samples.

The estimate is of our own making, so what is tested are its invariances and its ordering: the
branch of the angles does not matter, a smoother field has the longer correlation distance, and a
field without correlation has none. The fields are smoothed white noise on a unit-square mesh, so
nothing depends on a data file.
"""

import numpy as np
import pytest

from bayes_cep.mesh.topology import get_triangle_connectivity
from bayes_cep.statistics.correlation_length import (
    CorrelationLengthSettings,
    estimate_correlation_length,
)
from tests.helpers import build_unit_square_mesh

NUM_POINTS_PER_SIDE = 15
NUM_SAMPLES = 300


def build_settings(**changes: float) -> CorrelationLengthSettings:
    values = {
        "max_distance": 0.6,
        "num_base_vertices": 12,
        "num_bins": 6,
        "boundary_margin": 0.1,
        "noise_floor_scale": 3.0,
        "correlation_threshold": 0.5,
        "burn_in": 20,
        "seed": 0,
    }
    return CorrelationLengthSettings(**{**values, **changes})


def draw_smooth_samples(smoothing_width: float, seed: int = 0) -> tuple[np.ndarray, np.ndarray]:
    """The mesh coordinates and angle samples, white noise smoothed with a Gaussian kernel."""
    mesh = build_unit_square_mesh(NUM_POINTS_PER_SIDE)
    points = np.asarray(mesh.points)[:, :2]
    squared_distance = ((points[:, None, :] - points[None, :, :]) ** 2).sum(axis=-1)
    kernel = np.exp(-squared_distance / (2 * smoothing_width**2))
    noise = np.random.default_rng(seed).normal(size=(NUM_SAMPLES, points.shape[0]))
    angles = 0.3 * noise @ kernel / np.sqrt((kernel**2).sum(axis=1).mean())
    return np.asarray(mesh.points), angles


def estimate(smoothing_width: float, settings: CorrelationLengthSettings, shift: float = 0.0):
    points, angles = draw_smooth_samples(smoothing_width)
    mesh = build_unit_square_mesh(NUM_POINTS_PER_SIDE)
    return estimate_correlation_length(
        points, get_triangle_connectivity(mesh), angles + shift, settings
    )


# ==================================================================================================
@pytest.mark.parametrize(
    "changes",
    [
        {"max_distance": 0.0},
        {"num_bins": 1},
        {"correlation_threshold": 1.0},
        {"burn_in": -1},
    ],
)
def test_invalid_settings_are_rejected(changes: dict[str, float]) -> None:
    with pytest.raises(ValueError, match="must be"):
        build_settings(**changes)


def test_samples_that_do_not_match_the_mesh_are_rejected() -> None:
    points, angles = draw_smooth_samples(0.15)
    mesh = build_unit_square_mesh(NUM_POINTS_PER_SIDE)

    with pytest.raises(ValueError, match="components"):
        estimate_correlation_length(
            points, get_triangle_connectivity(mesh), angles[:, :-1], build_settings()
        )


def test_a_boundary_margin_that_excludes_every_vertex_is_rejected() -> None:
    with pytest.raises(ValueError, match="boundary|vertex|vertices"):
        estimate(0.15, build_settings(boundary_margin=5.0))


# ==================================================================================================
def test_the_correlation_falls_with_the_distance_of_a_smooth_field() -> None:
    result = estimate(0.15, build_settings())

    valid = result.bin_counts > 0
    assert result.bin_correlations[valid][0] > 0.8
    assert result.bin_correlations[valid][0] > result.bin_correlations[valid][-1]
    assert np.isfinite(result.correlation_distance_threshold)
    assert result.fit_succeeded
    assert np.all(np.diff(result.bin_distances[valid]) > 0.0)
    assert result.length > 0.0


def test_a_smoother_field_has_the_longer_correlation_distance() -> None:
    settings = build_settings(max_distance=0.9)

    short = estimate(0.1, settings)
    long = estimate(0.2, settings)

    assert long.correlation_distance_threshold > short.correlation_distance_threshold


def test_the_estimate_does_not_see_the_branch_of_the_angles() -> None:
    settings = build_settings()

    plain = estimate(0.15, settings)
    shifted = estimate(0.15, settings, shift=np.pi)

    np.testing.assert_allclose(shifted.bin_correlations, plain.bin_correlations, atol=1e-8)
    assert shifted.correlation_distance_threshold == pytest.approx(
        plain.correlation_distance_threshold
    )


def test_the_estimate_is_seeded() -> None:
    first = estimate(0.15, build_settings())
    second = estimate(0.15, build_settings())

    np.testing.assert_array_equal(first.base_vertices, second.base_vertices)
    np.testing.assert_array_equal(first.bin_correlations, second.bin_correlations)


def test_a_field_without_correlation_has_no_fit_and_warns() -> None:
    with pytest.warns(RuntimeWarning, match="fit failed"):
        result = estimate(1e-3, build_settings())  # a kernel narrower than the mesh: white noise

    assert not result.fit_succeeded
    assert np.isnan(result.length)
    assert np.all(np.isnan(result.fitted_correlations))

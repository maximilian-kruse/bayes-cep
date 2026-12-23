"""The moment fit of the prior parameters: the statistics of an angle field and the loss grid.

The SPDE prior is tested in `ls_bayesian`. What is tested here is our own mathematics: the two
correlations of a field on analytic cases, the sampling and binning of the simplex pairs, the
settings and the files, and that the fit of a small grid is reproducible. The correlations are
exact functions of the angles, so their tolerances are those of double precision.
"""

from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
import pyvista as pv

from bayes_cep.mesh.interpolation import LinearInterpolationStrategy
from bayes_cep.mesh.topology import get_triangle_connectivity
from bayes_cep.model.parametrization import DoubledAngleVectorParametrization, FiberParametrization
from bayes_cep.prior_calibration.moment_fit import (
    CorrelationType,
    DistanceMetric,
    MomentFitResult,
    MomentFitSettings,
    SimplexPairs,
    compute_axial_moments,
    compute_pair_distances,
    fit_prior_parameters,
    pool_losses,
    sample_distance_pairs,
    sample_simplex_pairs,
)

DOUBLE_PRECISION_TOLERANCE = 1e-12


def build_settings(**changes: object) -> MomentFitSettings:
    settings = MomentFitSettings(
        distance_bin_edges=(0.0, 0.25, 0.5, 2.0),
        num_fitted_bins=2,
        num_pairs=60,
        distance_metric=DistanceMetric.EUCLIDEAN,
        num_source_simplices=6,
        concentration_weight=1.0,
        num_prior_samples=2,
        seed=0,
        correlation_type=CorrelationType.COSINE,
    )
    return replace(settings, **changes)


# ==================================================================================================
@pytest.mark.parametrize(
    "changes",
    [
        {"distance_bin_edges": (0.0, 0.5, 0.5)},
        {"num_fitted_bins": 4},
        {"num_pairs": 0},
        {"concentration_weight": -1.0},
    ],
)
def test_invalid_settings_are_rejected(changes: dict[str, object]) -> None:
    with pytest.raises(ValueError, match="must be|got"):
        build_settings(**changes)


def test_the_number_of_bins_is_one_less_than_the_number_of_edges() -> None:
    assert build_settings().num_bins == 3


# ==================================================================================================
def test_the_cosine_correlation_is_the_mean_cosine_of_the_doubled_difference_per_bin() -> None:
    first = np.array([0.0, 0.0, 0.3, 1.0])
    second = np.array([np.pi, np.pi / 2, 0.3, 0.2])
    bins = np.array([0, 0, 1, 1])

    correlation = CorrelationType.COSINE.compute(first, second, bins, num_bins=3)

    expected_first_bin = np.mean([np.cos(2 * (0.0 - np.pi)), np.cos(2 * (0.0 - np.pi / 2))])
    assert correlation[0] == pytest.approx(expected_first_bin, abs=DOUBLE_PRECISION_TOLERANCE)
    assert correlation[1] == pytest.approx(
        np.mean([1.0, np.cos(2 * 0.8)]), abs=DOUBLE_PRECISION_TOLERANCE
    )
    assert np.isnan(correlation[2])  # no pairs in the last bin


@pytest.mark.parametrize("correlation_type", list(CorrelationType))
def test_the_correlation_does_not_see_the_branch_of_the_angles(
    correlation_type: CorrelationType, rng: np.random.Generator
) -> None:
    first, second = rng.uniform(-1.5, 1.5, size=(2, 40))
    bins = rng.integers(0, 3, size=40)

    shifted = correlation_type.compute(first + np.pi, second - np.pi, bins, 3)

    np.testing.assert_allclose(
        shifted,
        correlation_type.compute(first, second, bins, 3),
        atol=DOUBLE_PRECISION_TOLERANCE,
    )


def test_the_sine_correlation_is_one_for_equal_fields_and_minus_one_for_opposed_deviations() -> (
    None
):
    angles = np.array([0.1, 0.4, -0.3, 0.2, 0.0, -0.2])
    bins = np.zeros(6, dtype=np.int64)

    equal = CorrelationType.SINE.compute(angles, angles, bins, 1)
    opposed = CorrelationType.SINE.compute(angles, -angles, bins, 1)

    assert equal[0] == pytest.approx(1.0, abs=DOUBLE_PRECISION_TOLERANCE)
    assert opposed[0] == pytest.approx(-1.0, abs=DOUBLE_PRECISION_TOLERANCE)


def test_the_sine_correlation_is_undefined_where_an_angle_does_not_vary() -> None:
    bins = np.zeros(4, dtype=np.int64)

    correlation = CorrelationType.SINE.compute(
        np.full(4, 0.3), np.array([0.1, 0.5, 0.2, 0.4]), bins, 2
    )

    assert np.all(np.isnan(correlation))


# ==================================================================================================
def test_the_moments_of_a_constant_field_are_one(square_mesh: pv.UnstructuredGrid) -> None:
    num_simplices = get_triangle_connectivity(square_mesh).shape[0]
    pairs = sample_distance_pairs(square_mesh, build_settings())

    moments = compute_axial_moments(np.full(num_simplices, 0.7), pairs, 3, CorrelationType.COSINE)

    assert moments.concentration == pytest.approx(1.0, abs=DOUBLE_PRECISION_TOLERANCE)
    np.testing.assert_allclose(moments.correlation[~np.isnan(moments.correlation)], 1.0)


def test_the_concentration_of_perpendicular_halves_is_zero() -> None:
    pairs = SimplexPairs(np.array([0]), np.array([1]), np.array([0]))

    moments = compute_axial_moments(np.array([0.0, np.pi / 2]), pairs, 1, CorrelationType.COSINE)

    assert moments.concentration == pytest.approx(0.0, abs=DOUBLE_PRECISION_TOLERANCE)
    assert moments.correlation[0] == pytest.approx(-1.0, abs=DOUBLE_PRECISION_TOLERANCE)


def test_pairs_outside_the_bins_are_ignored() -> None:
    pairs = SimplexPairs(np.array([0, 0]), np.array([1, 1]), np.array([-1, 5]))

    moments = compute_axial_moments(np.array([0.0, 1.0]), pairs, 2, CorrelationType.COSINE)

    assert np.all(np.isnan(moments.correlation))


# ==================================================================================================
def test_euclidean_pairs_are_seeded_and_in_the_mesh(square_mesh: pv.UnstructuredGrid) -> None:
    num_simplices = get_triangle_connectivity(square_mesh).shape[0]
    settings = build_settings()

    first, second = sample_simplex_pairs(square_mesh, settings)

    assert first.shape == second.shape == (settings.num_pairs,)
    assert first.max() < num_simplices and second.max() < num_simplices
    np.testing.assert_array_equal(first, sample_simplex_pairs(square_mesh, settings)[0])
    assert not np.array_equal(first, sample_simplex_pairs(square_mesh, build_settings(seed=1))[0])


def test_geodesic_pairs_share_the_partners_of_a_few_sources(
    square_mesh: pv.UnstructuredGrid,
) -> None:
    settings = build_settings(distance_metric=DistanceMetric.GEODESIC)

    first, second = sample_simplex_pairs(square_mesh, settings)

    assert first.size == second.size == settings.num_pairs  # 60 = 6 sources of 10 partners
    assert np.unique(first).size == settings.num_source_simplices


def test_geodesic_pairs_need_no_more_sources_than_pairs_or_simplices(
    square_mesh: pv.UnstructuredGrid,
) -> None:
    settings = build_settings(distance_metric=DistanceMetric.GEODESIC, num_source_simplices=61)

    with pytest.raises(ValueError, match="num_source_simplices"):
        sample_simplex_pairs(square_mesh, settings)


def test_the_geodesic_distance_is_not_shorter_than_the_straight_line(
    square_mesh: pv.UnstructuredGrid,
) -> None:
    num_simplices = get_triangle_connectivity(square_mesh).shape[0]
    first = np.zeros(num_simplices, dtype=np.int64)
    second = np.arange(num_simplices)

    straight = compute_pair_distances(square_mesh, first, second, DistanceMetric.EUCLIDEAN)
    along_surface = compute_pair_distances(square_mesh, first, second, DistanceMetric.GEODESIC)

    assert along_surface[0] == 0.0
    assert np.all(along_surface >= straight - 1e-12)
    assert np.all(np.isfinite(along_surface))


def test_the_bins_are_those_of_the_distances(square_mesh: pv.UnstructuredGrid) -> None:
    settings = build_settings()

    pairs = sample_distance_pairs(square_mesh, settings)

    distances = compute_pair_distances(
        square_mesh, pairs.first, pairs.second, settings.distance_metric
    )
    edges = np.asarray(settings.distance_bin_edges)
    in_bin = (pairs.bins >= 0) & (pairs.bins < settings.num_bins)
    assert np.all(distances[in_bin] >= edges[pairs.bins[in_bin]])
    assert np.all(distances[in_bin] < edges[pairs.bins[in_bin] + 1])


# ==================================================================================================
def _build_result(loss: np.ndarray, kappas: tuple[float, ...] = (1.0, 2.0)) -> MomentFitResult:
    return MomentFitResult(
        kappas=np.array(kappas),
        taus=np.array([0.5, 1.5, 3.0]),
        loss=loss,
        correlation=np.zeros((2, 3, 3)),
        concentration=np.zeros((2, 3)),
        observed_correlation=np.zeros(3),
        observed_concentration=0.4,
        distance_bin_edges=np.array([0.0, 0.25, 0.5, 2.0]),
    )


def test_the_best_parameters_are_those_of_the_smallest_loss() -> None:
    loss = np.array([[3.0, 2.0, 5.0], [4.0, 1.0, 6.0]])

    assert _build_result(loss).best_parameters() == (2.0, 1.5)


def test_a_result_survives_saving_and_loading(tmp_path: Path, rng: np.random.Generator) -> None:
    result = _build_result(rng.uniform(size=(2, 3)))

    result.save(tmp_path / "fit.npz")
    loaded = MomentFitResult.load(tmp_path / "fit.npz")

    for name in ("kappas", "taus", "loss", "correlation", "concentration", "distance_bin_edges"):
        np.testing.assert_array_equal(getattr(loaded, name), getattr(result, name))
    assert loaded.observed_concentration == 0.4
    assert isinstance(loaded.observed_concentration, float)


def test_the_pooled_loss_is_the_sum_and_needs_one_grid(rng: np.random.Generator) -> None:
    first, second = (_build_result(rng.uniform(size=(2, 3))) for _ in range(2))

    np.testing.assert_allclose(pool_losses([first, second]), first.loss + second.loss)
    with pytest.raises(ValueError, match="different parameter grids"):
        pool_losses([first, _build_result(second.loss, kappas=(1.0, 2.5))])


# ==================================================================================================
def test_the_fit_of_a_small_grid_is_seeded_and_has_the_shapes_of_its_grid(
    square_mesh: pv.UnstructuredGrid,
    rng: np.random.Generator,
    parametrization: FiberParametrization,
) -> None:
    num_simplices = get_triangle_connectivity(square_mesh).shape[0]
    observed = rng.uniform(-1.0, 1.0, num_simplices)
    settings = build_settings()

    def fit() -> MomentFitResult:
        return fit_prior_parameters(
            square_mesh,
            observed,
            kappas=(1.0, 4.0),
            taus=(1.0, 2.0, 4.0),
            settings=settings,
            interpolation=LinearInterpolationStrategy(),
            parametrization=parametrization,
        )

    result = fit()

    assert result.loss.shape == (2, 3)
    assert result.correlation.shape == (2, 3, settings.num_bins)
    assert np.all(np.isfinite(result.loss)) and np.all(result.loss >= 0.0)
    np.testing.assert_array_equal(result.loss, fit().loss)


def test_only_a_nonzero_mean_length_lets_the_fit_identify_tau_of_the_vector_prior(
    square_mesh: pv.UnstructuredGrid, rng: np.random.Generator
) -> None:
    num_simplices = get_triangle_connectivity(square_mesh).shape[0]
    observed = rng.uniform(-1.0, 1.0, num_simplices)

    def concentration(mean_length: float) -> np.ndarray:
        return fit_prior_parameters(
            square_mesh,
            observed,
            kappas=(2.0,),
            taus=(1.0, 4.0),
            settings=build_settings(),
            interpolation=LinearInterpolationStrategy(),
            parametrization=DoubledAngleVectorParametrization(
                mean_length=mean_length, smoothing_length=0.1
            ),
        ).concentration[0]

    without_mean, with_mean = concentration(0.0), concentration(1.0)

    # Scaling the samples of a zero-mean vector prior leaves their angles unchanged
    np.testing.assert_allclose(without_mean[0], without_mean[1], rtol=1e-12)
    # With a mean, a tighter prior (larger tau) concentrates the angles around its orientation
    assert with_mean[1] > with_mean[0]

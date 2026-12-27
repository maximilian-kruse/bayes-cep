"""Synthetic observations, fiber smoothing, the angle convention and the mesh downsampling."""

from typing import cast

import numpy as np
import pytest
import pyvista as pv
from ls_bayesian.posterior.interfaces import ParameterToSolutionMap

from bayes_cep.mesh.topology import get_triangle_connectivity
from bayes_cep.preprocessing.angle_field import compute_angle_from_fiber_vectors
from bayes_cep.preprocessing.axial_smoothing import smooth_fiber_field
from bayes_cep.preprocessing.mesh_downsampling import FIBER_ARRAY_NAME, downsample_tagged_mesh
from bayes_cep.preprocessing.synthetic_observations import (
    ObservationSamplingSettings,
    generate_synthetic_observations,
)
from bayes_cep.preprocessing.tag_repair import TAG_ARRAY_NAME
from bayes_cep.statistics.axial_statistics import wrap_axial_angles
from tests.helpers import build_fiber_tensor, build_flat_basis_vectors


class _ForwardMapOfTheVertexIndex:
    """Activation time `i` at vertex `i`: the observed times show which vertices were drawn."""

    def evaluate_forward(self, parameter_vector: np.ndarray) -> np.ndarray:
        return np.arange(parameter_vector.size, dtype=np.float64)


class _ForwardMapOfTheStackedIndex:
    """`num_sites` fields, activation time `k * V + i` at vertex `i` of site `k`."""

    def __init__(self, num_sites: int) -> None:
        self.num_sites = num_sites

    def evaluate_forward(self, parameter_vector: np.ndarray) -> np.ndarray:
        return np.arange(self.num_sites * parameter_vector.size, dtype=np.float64)


def _observe_sites(num_observations: int, noise_variance: float, seed: int, num_sites: int):
    return generate_synthetic_observations(
        cast(ParameterToSolutionMap, _ForwardMapOfTheStackedIndex(num_sites)),
        np.zeros(1000),
        ObservationSamplingSettings(num_observations, noise_variance, seed),
        num_sites,
    )


def _observe(num_observations: int, noise_variance: float, seed: int):
    return _observe_sites(num_observations, noise_variance, seed, num_sites=1)[1:]


def test_observations_are_sorted_distinct_vertices_with_noisy_times() -> None:
    indices, data = _observe(200, 1e-4, seed=0)

    assert indices.shape == data.shape == (200,)
    assert (np.diff(indices) > 0).all()
    np.testing.assert_allclose(data, indices, atol=5e-2)


def test_observations_depend_on_the_seed_only() -> None:
    first, again, other = _observe(50, 1e-2, 0), _observe(50, 1e-2, 0), _observe(50, 1e-2, 1)

    np.testing.assert_array_equal(first[0], again[0])
    np.testing.assert_array_equal(first[1], again[1])
    assert not np.array_equal(first[0], other[0])


def test_more_sites_keep_the_vertices_and_noise_and_split_the_observations() -> None:
    _, one_vertices, one_data = _observe_sites(100, 1e-2, 0, num_sites=1)
    sites, vertices, data = _observe_sites(100, 1e-2, 0, num_sites=3)

    np.testing.assert_array_equal(vertices, one_vertices)
    assert sorted(np.bincount(sites)) == [33, 33, 34]
    # The data of site k is read in its block, with the noise value of the one-site data
    np.testing.assert_allclose(data - (sites * 1000 + vertices), one_data - one_vertices)


def test_noise_has_the_requested_variance() -> None:
    indices, data = _observe(1000, 0.25, seed=2)

    assert np.var(data - indices) == pytest.approx(0.25, rel=0.15)


# ==================================================================================================
def _planar_fibers(angles: np.ndarray) -> np.ndarray:
    return np.stack([np.cos(angles), np.sin(angles), np.zeros_like(angles)], axis=1)


def test_smoothing_leaves_a_constant_field_unchanged(square_mesh: pv.UnstructuredGrid) -> None:
    fibers = _planar_fibers(np.full(square_mesh.n_cells, 0.4))

    smoothed, coherence = smooth_fiber_field(square_mesh, fibers, scale=0.3)

    np.testing.assert_allclose(smoothed, fibers, atol=1e-10)
    np.testing.assert_allclose(coherence, 1.0, atol=1e-10)


def test_smoothing_does_not_see_the_sign_of_the_fibers(
    square_mesh: pv.UnstructuredGrid, rng: np.random.Generator
) -> None:
    fibers = _planar_fibers(rng.uniform(-0.5, 0.5, square_mesh.n_cells))
    signs = rng.choice([-1.0, 1.0], size=(square_mesh.n_cells, 1))

    smoothed, coherence = smooth_fiber_field(square_mesh, fibers, scale=0.3)
    flipped, flipped_coherence = smooth_fiber_field(square_mesh, signs * fibers, scale=0.3)

    np.testing.assert_allclose(flipped, signs * smoothed, atol=1e-10)
    np.testing.assert_allclose(flipped_coherence, coherence, atol=1e-10)


def test_smoothing_rotates_with_the_surface(
    square_mesh: pv.UnstructuredGrid, rng: np.random.Generator
) -> None:
    """No basis enters: rotating mesh and fibers rotates the result."""
    curved = square_mesh.copy()
    curved.points[:, 2] = 0.3 * curved.points[:, 0] ** 2
    fibers = rng.normal(size=(curved.n_cells, 3))
    rotation = np.linalg.qr(rng.normal(size=(3, 3)))[0]
    rotated = curved.copy()
    rotated.points = curved.points @ rotation.T

    smoothed, coherence = smooth_fiber_field(curved, fibers, scale=0.3)
    of_rotated, coherence_of_rotated = smooth_fiber_field(rotated, fibers @ rotation.T, scale=0.3)

    # Single-precision mesh coordinates
    np.testing.assert_allclose(of_rotated, smoothed @ rotation.T, atol=1e-4)
    np.testing.assert_allclose(coherence_of_rotated, coherence, atol=1e-4)


def test_smoothing_in_a_plane_averages_the_doubled_angles(
    square_mesh: pv.UnstructuredGrid, rng: np.random.Generator
) -> None:
    angles = rng.uniform(-0.5, 0.5, square_mesh.n_cells)

    smoothed, coherence = smooth_fiber_field(square_mesh, _planar_fibers(angles), scale=100.0)

    # A scale far beyond the mesh gives the area-weighted mean, and all triangles have one area
    resultant = np.mean(np.exp(2j * angles))
    mean_fiber = _planar_fibers(np.full(angles.shape, np.angle(resultant) / 2))
    np.testing.assert_allclose(np.abs(np.sum(smoothed * mean_fiber, axis=1)), 1.0, atol=1e-6)
    np.testing.assert_allclose(coherence, np.abs(resultant), atol=1e-2)


# ==================================================================================================
def test_angle_of_a_fiber_vector_inverts_the_convention_of_the_fiber_tensor(
    square_mesh: pv.UnstructuredGrid, rng: np.random.Generator
) -> None:
    """Preprocessing measures the angle the way `FiberTensor` reads it."""
    num_simplices = len(get_triangle_connectivity(square_mesh))
    basis = build_flat_basis_vectors(num_simplices)
    angles = rng.uniform(-1.5, 1.5, num_simplices)
    tensor = build_fiber_tensor(num_simplices)
    fibers = np.stack(
        [
            np.linalg.eigh(np.asarray(tensor.assemble(np.int32(index), np.array([angle]))))[1][:, 1]
            for index, angle in enumerate(angles)
        ]
    )  # eigenvalues 0 (normal), 1/v_long^2 (fiber, fastest conduction) and 1/v_trans^2 (across)

    recovered = compute_angle_from_fiber_vectors(fibers, basis[..., 0], basis[..., 1])

    np.testing.assert_allclose(wrap_axial_angles(recovered - angles), 0.0, atol=1e-5)


# ==================================================================================================
def build_tagged_sphere() -> pv.PolyData:
    """A sphere with the tag 1 on the upper half and the unit fibers along its parallels."""
    sphere = pv.Sphere(radius=1.0, theta_resolution=40, phi_resolution=40).triangulate()
    centers = sphere.cell_centers().points
    sphere.cell_data[TAG_ARRAY_NAME] = (centers[:, 2] > 0.0).astype(np.int64)
    around_axis = np.column_stack([-centers[:, 1], centers[:, 0], np.zeros(len(centers))])
    norms = np.linalg.norm(around_axis, axis=1, keepdims=True)
    sphere.cell_data[FIBER_ARRAY_NAME] = around_axis / np.maximum(norms, 1e-12)
    return sphere


@pytest.mark.parametrize(
    "changes",
    [
        {"decimation_factor": 1.0},
        {"decimation_factor": -0.1},
        {"num_smoothing_iterations": -1},
    ],
)
def test_downsampling_rejects_arguments_out_of_range(changes: dict[str, float]) -> None:
    arguments = {
        "decimation_factor": 0.5,
        "num_smoothing_iterations": 2,
        "dimension_scaling_factor": 1.0,
        **changes,
    }

    with pytest.raises(ValueError, match="must be"):
        downsample_tagged_mesh(build_tagged_sphere(), **arguments)


def test_downsampling_needs_the_tags_and_the_fibers_of_the_right_shape() -> None:
    mesh = build_tagged_sphere()
    without_tags = mesh.copy()
    del without_tags.cell_data[TAG_ARRAY_NAME]
    wrong_fibers = mesh.copy()
    wrong_fibers.cell_data[FIBER_ARRAY_NAME] = np.zeros((mesh.n_cells, 2))

    with pytest.raises(ValueError, match="no cell data"):
        downsample_tagged_mesh(without_tags, 0.5, 2, 1.0)
    with pytest.raises(ValueError, match="shape"):
        downsample_tagged_mesh(wrong_fibers, 0.5, 2, 1.0)


def test_downsampling_gives_fewer_cells_with_tags_unit_fibers_and_the_rescaled_coordinates() -> (
    None
):
    fine = build_tagged_sphere()

    coarse = downsample_tagged_mesh(fine, 0.6, 2, dimension_scaling_factor=1e-3)

    assert coarse.n_cells < 0.5 * fine.n_cells
    assert set(np.unique(coarse.cell_data[TAG_ARRAY_NAME])) <= {0, 1}
    assert coarse.cell_data[TAG_ARRAY_NAME].dtype == fine.cell_data[TAG_ARRAY_NAME].dtype
    fibers = np.asarray(coarse.cell_data[FIBER_ARRAY_NAME])
    np.testing.assert_allclose(np.linalg.norm(fibers, axis=1), 1.0, atol=1e-6)
    assert np.abs(coarse.points).max() == pytest.approx(1e-3, rel=0.05)


def test_downsampled_fibers_are_axial_so_a_sign_flip_of_the_fine_field_changes_nothing() -> None:
    fine = build_tagged_sphere()
    flipped = fine.copy()
    flipped.cell_data[FIBER_ARRAY_NAME] = -np.asarray(fine.cell_data[FIBER_ARRAY_NAME])

    fibers = np.asarray(downsample_tagged_mesh(fine, 0.6, 2, 1.0).cell_data[FIBER_ARRAY_NAME])
    flipped_fibers = np.asarray(
        downsample_tagged_mesh(flipped, 0.6, 2, 1.0).cell_data[FIBER_ARRAY_NAME]
    )

    np.testing.assert_allclose(np.abs(np.sum(fibers * flipped_fibers, axis=1)), 1.0, atol=1e-6)

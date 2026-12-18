import numpy as np
import pytest
import pyvista as pv

from bayes_cep.mesh.topology import get_triangle_connectivity
from bayes_cep.model.fiber_tensor import FiberTensor, FiberTensorSettings
from bayes_cep.preprocessing.angle_field import compute_angle_from_fiber_vectors
from bayes_cep.preprocessing.axial_smoothing import smooth_axial_angle_field
from bayes_cep.preprocessing.synthetic_observations import (
    ObservationSamplingSettings,
    generate_synthetic_observations,
)
from bayes_cep.statistics.axial_statistics import wrap_axial_angles
from tests.helpers import build_flat_basis_vectors


class _ForwardMapOfTheVertexIndex:
    """Activation time `i` at vertex `i`: the observed times show which vertices were drawn."""

    def evaluate_forward(self, parameter_vector: np.ndarray) -> np.ndarray:
        return np.arange(parameter_vector.size, dtype=np.float64)


def _observe(num_observations: int, noise_variance: float, seed: int):
    return generate_synthetic_observations(
        _ForwardMapOfTheVertexIndex(),  # type: ignore[arg-type]
        np.zeros(1000),
        ObservationSamplingSettings(num_observations, noise_variance, seed),
    )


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


def test_noise_has_the_requested_variance() -> None:
    indices, data = _observe(1000, 0.25, seed=2)

    assert np.var(data - indices) == pytest.approx(0.25, rel=0.15)


def test_more_observations_than_vertices_are_rejected() -> None:
    with pytest.raises(ValueError):
        _observe(1001, 1e-2, 0)


# ==================================================================================================
def test_smoothing_leaves_a_constant_field_unchanged(square_mesh: pv.UnstructuredGrid) -> None:
    angles, coherence = smooth_axial_angle_field(
        square_mesh, np.full(square_mesh.n_points, 0.4), scale=0.3
    )

    np.testing.assert_allclose(angles, 0.4, atol=1e-10)
    np.testing.assert_allclose(coherence, 1.0, atol=1e-10)


def test_smoothing_does_not_see_the_branch_of_the_angles(
    square_mesh: pv.UnstructuredGrid, rng: np.random.Generator
) -> None:
    field = rng.uniform(-0.5, 0.5, square_mesh.n_points)
    flipped = field + np.pi * rng.integers(0, 2, square_mesh.n_points)

    smooth, _ = smooth_axial_angle_field(square_mesh, field, scale=0.3)
    smooth_flipped, _ = smooth_axial_angle_field(square_mesh, flipped, scale=0.3)

    np.testing.assert_allclose(wrap_axial_angles(smooth - smooth_flipped), 0.0, atol=1e-10)


def test_smoothing_with_scale_zero_only_wraps_the_field(
    square_mesh: pv.UnstructuredGrid, rng: np.random.Generator
) -> None:
    field = rng.uniform(-6.0, 6.0, square_mesh.n_points)

    angles, coherence = smooth_axial_angle_field(square_mesh, field, scale=0.0)

    np.testing.assert_allclose(wrap_axial_angles(angles - field), 0.0, atol=1e-10)
    np.testing.assert_allclose(coherence, 1.0)


# ==================================================================================================
def test_angle_of_a_fiber_vector_inverts_the_convention_of_the_fiber_tensor(
    square_mesh: pv.UnstructuredGrid, rng: np.random.Generator
) -> None:
    """Preprocessing measures the angle the way `FiberTensor` reads it."""
    num_simplices = len(get_triangle_connectivity(square_mesh))
    basis = build_flat_basis_vectors(num_simplices)
    angles = rng.uniform(-1.5, 1.5, num_simplices)
    tensor = FiberTensor(
        FiberTensorSettings(
            basis_vectors_one=basis[..., 0],
            basis_vectors_two=basis[..., 1],
            longitudinal_velocities=np.full(num_simplices, 2.0),
            transversal_velocities=np.full(num_simplices, 1.0),
        )
    )
    fibers = np.stack(
        [
            np.linalg.eigh(np.asarray(tensor.assemble(np.int32(index), np.array([angle]))))[1][:, 1]
            for index, angle in enumerate(angles)
        ]
    )  # eigenvalues 0 (normal), 1/2^2 (fiber, fastest conduction) and 1 (across the fiber)

    recovered = compute_angle_from_fiber_vectors(fibers, basis[..., 0], basis[..., 1])

    np.testing.assert_allclose(wrap_axial_angles(recovered - angles), 0.0, atol=1e-5)

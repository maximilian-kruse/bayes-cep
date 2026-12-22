"""The fiber tensor: the metric of the eikonal equation built from a parametrization's projector.

The angle rule and the doubled-angle rule share one tensor, so what they must agree on (a unit
vector gives the tensor of its angle) is tested across the two. The tests of the doubled-angle rule
alone are those of what the angle does not have: the normalization, which makes the tensor
independent of the radius of the vector. The forward map runs in single precision, hence the
tolerances.
"""

import jax.numpy as jnp
import numpy as np
import pytest

from bayes_cep.model.fiber_tensor import (
    AngleProjectorRule,
    DoubledAngleProjectorRule,
    StackedPairToSimplicesMap,
)
from tests.helpers import (
    DOUBLED_ANGLE_SMOOTHING_LENGTH,
    LONGITUDINAL_VELOCITY,
    TRANSVERSAL_VELOCITY,
    build_doubled_angle_tensor,
    build_fiber_tensor,
)

SINGLE_PRECISION_RELATIVE_TOLERANCE = 1e-4  # float32 has 1e-7; a few operations lose a little
INVERSE_LONGITUDINAL_SQUARE = 1 / LONGITUDINAL_VELOCITY**2
INVERSE_TRANSVERSAL_SQUARE = 1 / TRANSVERSAL_VELOCITY**2


# ==================================================================================================
def test_fiber_tensor_has_the_velocities_along_and_across_the_fiber() -> None:
    angle = 0.7
    tensor = np.asarray(build_fiber_tensor(1).assemble(jnp.array(0), jnp.array([angle])))

    fiber = np.array([np.cos(angle), np.sin(angle), 0.0])
    across = np.array([-np.sin(angle), np.cos(angle), 0.0])
    np.testing.assert_allclose(fiber @ tensor @ fiber, 1 / LONGITUDINAL_VELOCITY**2, rtol=1e-5)
    np.testing.assert_allclose(across @ tensor @ across, 1 / TRANSVERSAL_VELOCITY**2, rtol=1e-5)
    np.testing.assert_allclose(fiber @ tensor @ across, 0.0, atol=1e-6)


def test_fiber_tensor_is_the_same_for_angles_a_half_turn_apart() -> None:
    tensor = build_fiber_tensor(1)

    np.testing.assert_allclose(
        np.asarray(tensor.assemble(jnp.array(0), jnp.array([0.4 + np.pi]))),
        np.asarray(tensor.assemble(jnp.array(0), jnp.array([0.4]))),
        atol=1e-6,
    )


# ==================================================================================================
def _assemble_doubled_angle_tensor(pair: np.ndarray) -> np.ndarray:
    return np.asarray(build_doubled_angle_tensor(1).assemble(jnp.array(0), jnp.array(pair)))


def _contrast(radius: float) -> float:
    """The length of the smoothed unit vector at a radius."""
    return radius / np.hypot(radius, DOUBLED_ANGLE_SMOOTHING_LENGTH)


def _normalization_derivative(pair: np.ndarray) -> np.ndarray:
    """The derivative of `u / sqrt(|u|^2 + eps^2)`: bounded by `1 / eps`, smooth at the origin."""
    scale = np.sqrt(pair @ pair + DOUBLED_ANGLE_SMOOTHING_LENGTH**2)
    return (np.eye(2) - np.outer(pair, pair) / scale**2) / scale


@pytest.mark.parametrize("angle", [-2.5, 0.7, 3.0])
def test_doubled_angle_tensor_far_from_the_origin_is_the_fiber_tensor_of_the_angle(
    angle: float,
) -> None:
    """The contrast is one to single precision at a radius of 1e3 smoothing lengths."""
    doubled = 100.0 * np.array([np.cos(2 * angle), np.sin(2 * angle)])

    np.testing.assert_allclose(
        _assemble_doubled_angle_tensor(doubled),
        np.asarray(build_fiber_tensor(1).assemble(jnp.array(0), jnp.array([angle]))),
        rtol=SINGLE_PRECISION_RELATIVE_TOLERANCE,
        atol=1e-6,
    )


def test_doubled_angle_tensor_at_the_origin_is_isotropic_and_has_a_finite_derivative() -> None:
    tensor = _assemble_doubled_angle_tensor(np.zeros(2))
    derivative = np.asarray(
        build_doubled_angle_tensor(1).derivative(jnp.array(0), jnp.array(np.zeros(2)))
    )

    mean_inverse_square = 0.5 * (INVERSE_LONGITUDINAL_SQUARE + INVERSE_TRANSVERSAL_SQUARE)
    np.testing.assert_allclose(tensor[:2, :2], mean_inverse_square * np.eye(2), rtol=1e-6)
    assert np.all(np.isfinite(derivative))


@pytest.mark.parametrize("radius", [0.02, 0.1, 0.5, 4.0])
def test_doubled_angle_tensor_has_the_eigenvalues_of_its_contrast(radius: float) -> None:
    """Eigenvalues of the fiber projector are (1 +- contrast) / 2, so those of the metric are the
    matching mixtures of the two inverse squared velocities."""
    contrast = _contrast(radius)
    direction = np.array([np.cos(0.8), np.sin(0.8)])

    eigenvalues = np.linalg.eigvalsh(_assemble_doubled_angle_tensor(radius * direction)[:2, :2])

    along, across = INVERSE_LONGITUDINAL_SQUARE, INVERSE_TRANSVERSAL_SQUARE
    weights = np.array([(1.0 - contrast) / 2.0, (1.0 + contrast) / 2.0])  # projector eigenvalues
    expected = np.sort(across + (along - across) * weights)
    np.testing.assert_allclose(eigenvalues, expected, rtol=SINGLE_PRECISION_RELATIVE_TOLERANCE)


@pytest.mark.parametrize("radius", [0.05, 0.3, 4.0])
def test_doubled_angle_tensor_is_the_mix_of_isotropic_and_full_tensor_by_the_contrast(
    radius: float,
) -> None:
    direction = np.array([np.cos(0.8), np.sin(0.8)])
    isotropic = _assemble_doubled_angle_tensor(np.zeros(2))
    full = _assemble_doubled_angle_tensor(100.0 * direction)

    np.testing.assert_allclose(
        _assemble_doubled_angle_tensor(radius * direction),
        isotropic + _contrast(radius) * (full - isotropic),
        rtol=SINGLE_PRECISION_RELATIVE_TOLERANCE,
        atol=1e-6,
    )


@pytest.mark.parametrize("pair", [[0.9, -0.2], [-0.7, -2.1], [1.4, 1.1]])
def test_doubled_angle_tensor_derivative_is_that_of_the_smoothed_normalization(
    pair: list[float],
) -> None:
    point = np.array(pair)
    anisotropy = INVERSE_LONGITUDINAL_SQUARE - INVERSE_TRANSVERSAL_SQUARE
    cosine_part = np.zeros((3, 3))
    cosine_part[0, 0], cosine_part[1, 1] = 1.0, -1.0
    sine_part = np.zeros((3, 3))
    sine_part[0, 1] = sine_part[1, 0] = 1.0

    derivative = np.asarray(
        build_doubled_angle_tensor(1).derivative(jnp.array(0), jnp.array(point))
    )

    normalization_derivative = _normalization_derivative(point)
    for index in range(2):
        expected = (
            0.5
            * anisotropy
            * (
                normalization_derivative[0, index] * cosine_part
                + normalization_derivative[1, index] * sine_part
            )
        )
        np.testing.assert_allclose(
            derivative[..., index], expected, rtol=SINGLE_PRECISION_RELATIVE_TOLERANCE, atol=1e-6
        )


@pytest.mark.parametrize("angle", [-2.5, 0.7])
def test_both_projector_rules_give_the_projector_onto_the_fiber_of_a_unit_vector(
    angle: float,
) -> None:
    """Rank one, idempotent and the same for the angle and for its doubled-angle vector."""
    basis_one, basis_two = jnp.array([1.0, 0.0, 0.0]), jnp.array([0.0, 1.0, 0.0])
    from_angle = AngleProjectorRule().compute_projector(basis_one, basis_two, jnp.array([angle]))
    from_vector = DoubledAngleProjectorRule(DOUBLED_ANGLE_SMOOTHING_LENGTH).compute_projector(
        basis_one, basis_two, 1e3 * jnp.array([np.cos(2 * angle), np.sin(2 * angle)])
    )

    np.testing.assert_allclose(from_vector, from_angle, atol=1e-6)
    np.testing.assert_allclose(from_angle @ from_angle, from_angle, atol=1e-6)
    np.testing.assert_allclose(np.trace(from_angle), 1.0, atol=1e-6)


def test_stacked_pair_map_takes_the_two_blocks_of_the_vector() -> None:
    num_simplices = 4
    parameters = jnp.arange(2 * num_simplices, dtype=jnp.float32)
    pair_map = StackedPairToSimplicesMap(num_simplices)

    np.testing.assert_array_equal(np.asarray(pair_map.map(jnp.array(2), parameters)), [2.0, 6.0])
    derivative_values, global_indices = pair_map.derivative(jnp.array(2), parameters)
    np.testing.assert_array_equal(np.asarray(derivative_values), np.eye(2))
    np.testing.assert_array_equal(np.asarray(global_indices), [2, 6])

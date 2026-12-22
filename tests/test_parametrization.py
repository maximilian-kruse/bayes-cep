"""The parametrizations of the fiber field and what is built from them.

What `bayes_cep` adds is the contract all parametrizations share, so the tests take the
`parametrization` fixture and run once for each: the sizes, the readout and its inverse, the prior
mean, and that the forward map and the prior of one posterior come from the same parametrization.
What only the doubled-angle vector has (the radius, the half turn) is in the last section; its
tensor and its prior are in `test_fiber_tensor.py` and `test_fiber_prior.py`. The SPDE prior and the
eikonal solver are tested in their own libraries.
"""

from dataclasses import replace

import numpy as np
import pytest
import pyvista as pv
from ls_bayesian.posterior.posterior import LogPosterior

from bayes_cep.mesh.interpolation import NearestNeighborInterpolationStrategy
from bayes_cep.mesh.io import create_dolfinx_mesh
from bayes_cep.mesh.topology import get_triangle_connectivity
from bayes_cep.model.builder import PosteriorSettings, build_log_posterior
from bayes_cep.model.eikonal_map import EikonalParameterToSolutionMap, EikonalSolverSettings
from bayes_cep.model.parametrization import (
    AngleParametrization,
    DoubledAngleVectorParametrization,
    FiberParametrization,
    compute_simplex_fiber_angles,
)
from bayes_cep.model.prior import PriorParameters, build_fiber_angle_prior
from bayes_cep.statistics.axial_statistics import compute_axial_mean_and_std
from tests.helpers import build_flat_basis_vectors

PRIOR_PARAMETERS = PriorParameters(kappa=1.0, tau=1.0, seed=3)
DOUBLE_PRECISION_RELATIVE_TOLERANCE = 1e-10


# ==================================================================================================
def test_readout_inverts_the_embedding_of_angles(
    parametrization: FiberParametrization, rng: np.random.Generator
) -> None:
    angles = rng.uniform(-1.4, 1.4, size=25)

    parameter = parametrization.compute_parameter_from_angles(angles)

    assert parameter.shape == (parametrization.num_components * angles.size,)
    np.testing.assert_allclose(
        parametrization.compute_fiber_angles(parameter),
        angles,
        rtol=DOUBLE_PRECISION_RELATIVE_TOLERANCE,
    )


def test_readout_of_a_batch_of_parameter_vectors_reads_every_row(
    parametrization: FiberParametrization, rng: np.random.Generator
) -> None:
    batch = rng.normal(size=(4, parametrization.num_components * 6))

    angles = parametrization.compute_fiber_angles(batch)

    assert angles.shape == (4, 6)
    for row, row_angles in zip(batch, angles, strict=True):
        np.testing.assert_array_equal(row_angles, parametrization.compute_fiber_angles(row))


def test_readout_returns_new_angles_that_do_not_alias_the_parameter(
    parametrization: FiberParametrization, rng: np.random.Generator
) -> None:
    parameter = parametrization.compute_parameter_from_angles(rng.uniform(-1.4, 1.4, size=5))
    before = parameter.copy()

    parametrization.compute_fiber_angles(parameter)[0] = 9.0

    np.testing.assert_array_equal(parameter, before)


def test_the_prior_mean_has_the_parameter_size_and_reads_out_as_the_mean_angles(
    parametrization: FiberParametrization, rng: np.random.Generator
) -> None:
    mean_angles = rng.uniform(-1.4, 1.4, size=7)

    mean_vector = parametrization.compute_prior_mean_vector(mean_angles)

    assert mean_vector.shape == (parametrization.num_components * mean_angles.size,)
    np.testing.assert_allclose(
        parametrization.compute_fiber_angles(mean_vector),
        mean_angles,
        rtol=DOUBLE_PRECISION_RELATIVE_TOLERANCE,
    )


# ==================================================================================================
def test_prior_of_every_parametrization_has_the_parameter_size_and_the_given_mean(
    parametrization: FiberParametrization, square_mesh: pv.UnstructuredGrid
) -> None:
    mean = parametrization.compute_prior_mean_vector(np.linspace(-0.5, 0.5, square_mesh.n_points))

    prior = parametrization.build_prior(create_dolfinx_mesh(square_mesh), mean, PRIOR_PARAMETERS)

    np.testing.assert_allclose(prior.mean_vector, mean)
    assert prior.evaluate_cost(mean) == 0.0
    assert prior.generate_sample().shape == mean.shape


# ==================================================================================================
def test_forward_map_and_prior_of_a_posterior_have_the_size_of_its_parametrization(
    log_posterior: LogPosterior,
    forward_map: EikonalParameterToSolutionMap,
    parametrization: FiberParametrization,
    square_mesh: pv.UnstructuredGrid,
) -> None:
    expected = parametrization.num_components * square_mesh.n_points

    assert forward_map.parametrization is parametrization
    assert log_posterior.prior.mean_vector.shape == (expected,)
    single = build_fiber_angle_prior(
        create_dolfinx_mesh(square_mesh), np.zeros(square_mesh.n_points), PRIOR_PARAMETERS
    )
    assert (
        log_posterior.prior.random_vector_size
        == parametrization.num_components * single.random_vector_size
    )


def test_posterior_rejects_a_prior_mean_of_the_wrong_size(
    posterior_settings: PosteriorSettings, parametrization: FiberParametrization
) -> None:
    wrong = np.zeros(posterior_settings.mesh.n_points * (parametrization.num_components + 1))

    with pytest.raises(ValueError, match="parameter vector of shape"):
        build_log_posterior(
            replace(posterior_settings, prior_mean_vector=wrong),
            NearestNeighborInterpolationStrategy(),
        )


def test_forward_map_rejects_a_parameter_of_the_wrong_size(
    forward_map: EikonalParameterToSolutionMap, square_mesh: pv.UnstructuredGrid
) -> None:
    with pytest.raises(ValueError, match="parameter vector of shape"):
        forward_map.evaluate_forward(np.zeros(square_mesh.n_points + 1))


def test_forward_map_of_the_embedded_angles_is_the_angle_map_of_the_angles(
    parametrization: FiberParametrization,
    square_mesh: pv.UnstructuredGrid,
    eikonal_settings: EikonalSolverSettings,
    rng: np.random.Generator,
) -> None:
    """The same activation times for every parametrization: it changes only the parameter.

    With the nearest-neighbor interpolation every simplex takes the value of one vertex, so a
    unit vector at every vertex stays a unit vector on the simplices. The smoothed normalization
    gives it the contrast $1 / \\sqrt{1 + \varepsilon^2} = 0.995$ for $\varepsilon = 0.1$, so
    the arrival times differ from those of the full anisotropy by at most the deficit of 0.5 %,
    which the relative tolerance 5e-3 bounds.
    """
    angle_map = EikonalParameterToSolutionMap(
        square_mesh,
        build_flat_basis_vectors(square_mesh.n_cells),
        eikonal_settings,
        NearestNeighborInterpolationStrategy(),
        AngleParametrization(),
    )
    parametrized_map = EikonalParameterToSolutionMap(
        square_mesh,
        build_flat_basis_vectors(square_mesh.n_cells),
        eikonal_settings,
        NearestNeighborInterpolationStrategy(),
        parametrization,
    )
    angles = rng.uniform(-1.4, 1.4, size=square_mesh.n_points)

    np.testing.assert_allclose(
        parametrized_map.evaluate_forward(parametrization.compute_parameter_from_angles(angles)),
        angle_map.evaluate_forward(angles),
        rtol=5e-3,
    )


def test_the_simplex_angles_are_the_embedded_angles_of_every_parametrization(
    parametrization: FiberParametrization,
    square_mesh: pv.UnstructuredGrid,
    rng: np.random.Generator,
) -> None:
    """With the nearest-neighbor interpolation every simplex takes the value of one vertex, so its
    angle is that of a vertex, whatever the parametrization."""
    to_simplices = NearestNeighborInterpolationStrategy().assemble_matrix(
        square_mesh.points, get_triangle_connectivity(square_mesh)
    )
    angles = rng.uniform(-1.4, 1.4, size=square_mesh.n_points)

    simplex_angles = compute_simplex_fiber_angles(
        parametrization.compute_parameter_from_angles(angles), parametrization, to_simplices
    )

    assert simplex_angles.shape == (square_mesh.n_cells,)
    assert np.all(np.isin(np.round(simplex_angles, 9), np.round(angles, 9)))


def test_the_simplex_angles_of_a_batch_are_those_of_its_vectors(
    parametrization: FiberParametrization,
    square_mesh: pv.UnstructuredGrid,
    rng: np.random.Generator,
) -> None:
    to_simplices = NearestNeighborInterpolationStrategy().assemble_matrix(
        square_mesh.points, get_triangle_connectivity(square_mesh)
    )
    batch = rng.normal(size=(3, parametrization.num_components * square_mesh.n_points))

    angles = compute_simplex_fiber_angles(batch, parametrization, to_simplices)

    assert angles.shape == (3, square_mesh.n_cells)
    for vector, row in zip(batch, angles, strict=True):
        np.testing.assert_allclose(
            row, compute_simplex_fiber_angles(vector, parametrization, to_simplices)
        )


def test_the_simplex_angles_reject_a_parameter_vector_of_the_wrong_size(
    parametrization: FiberParametrization, square_mesh: pv.UnstructuredGrid
) -> None:
    to_simplices = NearestNeighborInterpolationStrategy().assemble_matrix(
        square_mesh.points, get_triangle_connectivity(square_mesh)
    )

    with pytest.raises(ValueError):
        compute_simplex_fiber_angles(
            np.zeros(square_mesh.n_points + 1), parametrization, to_simplices
        )


def test_the_axial_statistics_of_parameter_samples_are_those_of_their_angles(
    parametrization: FiberParametrization, rng: np.random.Generator
) -> None:
    """The readout then the axial mean and standard deviation, as the Laplace run takes them."""
    angles = 0.4 + 0.1 * rng.normal(size=(500, 6))
    samples = np.stack([parametrization.compute_parameter_from_angles(row) for row in angles])

    mean, standard_deviation = compute_axial_mean_and_std(
        parametrization.compute_fiber_angles(samples)
    )

    np.testing.assert_allclose(mean, compute_axial_mean_and_std(angles)[0], atol=1e-10)
    np.testing.assert_allclose(
        standard_deviation, compute_axial_mean_and_std(angles)[1], atol=1e-10
    )


# ==================================================================================================
# What only the doubled-angle vector has: no counterpart for the angle
def test_doubled_angle_vector_of_a_fiber_is_a_unit_vector_that_does_not_see_a_half_turn(
    rng: np.random.Generator,
) -> None:
    parametrization = DoubledAngleVectorParametrization(mean_length=0.0, smoothing_length=0.1)
    angles = rng.uniform(-1.4, 1.4, size=25)

    vector = parametrization.compute_parameter_from_angles(angles)
    turned = parametrization.compute_parameter_from_angles(angles + np.pi)

    np.testing.assert_allclose(np.hypot(vector[:25], vector[25:]), 1.0, rtol=1e-12)
    np.testing.assert_allclose(vector, turned, atol=1e-12)


def test_readout_of_the_doubled_angle_vector_ignores_its_radius(rng: np.random.Generator) -> None:
    parametrization = DoubledAngleVectorParametrization(mean_length=0.0, smoothing_length=0.1)
    direction = parametrization.compute_parameter_from_angles(rng.uniform(-1.4, 1.4, size=25))

    np.testing.assert_allclose(
        parametrization.compute_fiber_angles(0.3 * direction),
        parametrization.compute_fiber_angles(5.0 * direction),
        rtol=1e-12,
    )

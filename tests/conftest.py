"""Fixtures of the tests: random numbers, the small mesh, the model and the scripts."""

from pathlib import Path
from types import ModuleType

import numpy as np
import pytest
import pyvista as pv
from ls_bayesian.posterior.posterior import LogPosterior

from bayes_cep.mesh.interpolation import LinearInterpolationStrategy
from bayes_cep.model.builder import PosteriorSettings, build_log_posterior
from bayes_cep.model.eikonal_map import EikonalParameterToSolutionMap, EikonalSolverSettings
from bayes_cep.model.likelihood import LikelihoodSettings
from bayes_cep.model.prior import PriorParameters
from tests.helpers import (
    LONGITUDINAL_VELOCITY,
    SQUARE_MESH_CENTER_VERTEX,
    SQUARE_MESH_SIDE,
    TRANSVERSAL_VELOCITY,
    build_flat_basis_vectors,
    build_unit_square_mesh,
    load_script,
)


@pytest.fixture
def rng() -> np.random.Generator:
    return np.random.default_rng(0)


# ==================================================================================================
@pytest.fixture(scope="session")
def square_mesh() -> pv.UnstructuredGrid:
    return build_unit_square_mesh(SQUARE_MESH_SIDE)


@pytest.fixture
def square_mesh_path(tmp_path: Path, square_mesh: pv.UnstructuredGrid) -> Path:
    path = tmp_path / "square.vtu"
    square_mesh.save(str(path))
    return path


# ==================================================================================================
@pytest.fixture(scope="session")
def eikonal_settings() -> EikonalSolverSettings:
    return EikonalSolverSettings(
        initial_site_ind=SQUARE_MESH_CENTER_VERTEX,
        longitudinal_velocity=LONGITUDINAL_VELOCITY,
        transversal_velocity=TRANSVERSAL_VELOCITY,
        solver_tolerance=1e-6,
        max_num_iterations=1000,
        max_value=1000.0,
        use_soft_update=True,
        softminmax_order=20,
        softminmax_cutoff=0.01,
    )


@pytest.fixture(scope="session")
def forward_map(
    square_mesh: pv.UnstructuredGrid, eikonal_settings: EikonalSolverSettings
) -> EikonalParameterToSolutionMap:
    return EikonalParameterToSolutionMap(
        square_mesh,
        build_flat_basis_vectors(square_mesh.n_cells),
        eikonal_settings,
        LinearInterpolationStrategy(),
    )


@pytest.fixture(scope="session")
def log_posterior(
    square_mesh: pv.UnstructuredGrid,
    eikonal_settings: EikonalSolverSettings,
    forward_map: EikonalParameterToSolutionMap,
) -> LogPosterior:
    """The posterior of noisy observations of every second vertex of a constant fiber field."""
    num_vertices = square_mesh.n_points
    noise = np.random.default_rng(1).normal(size=(num_vertices + 1) // 2)
    observed = np.arange(0, num_vertices, 2)
    data = forward_map.evaluate_forward(np.full(num_vertices, 0.8))[observed]
    settings = PosteriorSettings(
        mesh=square_mesh,
        basis_vectors=build_flat_basis_vectors(square_mesh.n_cells),
        prior_mean_vector=np.full(num_vertices, 0.5),
        prior_parameters=PriorParameters(kappa=1.0, tau=1.0, seed=0),
        eikonal_settings=eikonal_settings,
        likelihood_settings=LikelihoodSettings(
            observed_vertex_indices=observed, data_vector=data + 0.01 * noise, noise_variance=1e-2
        ),
    )
    return build_log_posterior(settings, LinearInterpolationStrategy())


# ==================================================================================================
@pytest.fixture(scope="session")
def mcmc_study_script() -> ModuleType:
    return load_script("mcmc_study")


@pytest.fixture(scope="session")
def prior_selection_script() -> ModuleType:
    return load_script("prior_selection_study")


@pytest.fixture(scope="session")
def map_study_script() -> ModuleType:
    return load_script("map_study")


@pytest.fixture(scope="session")
def map_best_priors_script() -> ModuleType:
    return load_script("map_best_priors_study")

"""The inference problem shared by the MAP, MCMC, Laplace and held-out runs.

These runs infer the same posterior from the same preprocessed data (see `PreprocessingRun`), so
the settings of that posterior and its assembly live here once; the runs themselves only optimize,
sample or approximate it. The configuration is a pure description; `assemble_posterior` loads the
files it names and builds the posterior.

Classes:
    InferenceProblemConfig: Which data and which model the posterior is built from.
    AssembledPosterior: The posterior and the data it was built from.

Functions:
    assemble_posterior: Load the mesh and the preprocessed data and build the posterior.
    assemble_vertex_to_simplex_matrix: The interpolation of the problem from vertices to simplices.
    compute_ground_truth_simplex_angles: The ground truth as the forward model sees it.
"""

import faulthandler
import logging
import sys
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pyvista as pv
import scipy.sparse as sp
from ls_bayesian.posterior.posterior import LogPosterior
from numpy.typing import NDArray
from pystuds import Project, StepReporter

from bayes_cep.mesh.interpolation import (
    LinearInterpolationStrategy,
    NearestNeighborInterpolationStrategy,
)
from bayes_cep.mesh.io import load_pyvista_mesh
from bayes_cep.mesh.topology import get_triangle_connectivity
from bayes_cep.model.builder import PosteriorSettings, build_log_posterior
from bayes_cep.model.eikonal_map import EikonalSolverSettings
from bayes_cep.model.likelihood import LikelihoodSettings
from bayes_cep.model.parametrization import (
    AngleParametrization,
    DoubledAngleVectorParametrization,
    compute_simplex_fiber_angles,
)
from bayes_cep.model.prior import PriorParameters
from runs.shared.preprocessed_data import PreprocessedData

BUILD_HANG_TIMEOUT_SECONDS = 900


# ==================================================================================================
@dataclass(frozen=True)
class InferenceProblemConfig:
    """Which data and which model the posterior of an inference run is built from.

    Relative paths are relative to the project root.

    Attributes:
        mesh_path (Path): Triangular surface mesh (`.vtu`). It must be the one the preprocessing
            run used; `assemble_posterior` checks that the sizes agree.
        basis_vectors_path (Path): Local tangent-plane basis vectors per simplex (`.npy`), shape
            `(num_simplices, 3, 2)`.
        data_dir (Path): Directory with the data the posterior is conditioned on and the ground
            truth (the files of `PreprocessedData`). It can come from anywhere, e.g. the `results`
            directory of a preprocessing run.
        prior (PriorParameters): Parameters of the inference prior. Its mean is the prior mean
            of the preprocessed data.
        eikonal (EikonalSolverSettings): Forward-solver settings of the inference.
        interpolation (LinearInterpolationStrategy | NearestNeighborInterpolationStrategy):
            Interpolation of the vertex-based parameter field onto simplices.
        parametrization (AngleParametrization | DoubledAngleVectorParametrization): What the
            parameter of the posterior is. The preprocessed data (ground truth, prior mean) are
            fiber angles in either case; the parametrization turns the prior mean into the mean of
            its prior.
    """

    mesh_path: Path
    basis_vectors_path: Path
    data_dir: Path
    prior: PriorParameters
    eikonal: EikonalSolverSettings
    interpolation: LinearInterpolationStrategy | NearestNeighborInterpolationStrategy
    parametrization: AngleParametrization | DoubledAngleVectorParametrization

    def input_files(self, project: Project) -> list[Path]:
        """The mesh, the basis vectors and the preprocessed data the posterior is built from.

        Args:
            project (Project): The project that the relative paths of the configuration refer to.

        Returns:
            list[Path]: The files, resolved against the project root.
        """
        return [
            project.resolve_path(self.mesh_path),
            project.resolve_path(self.basis_vectors_path),
            *PreprocessedData.file_paths(project.resolve_path(self.data_dir)),
        ]


# ==================================================================================================
@dataclass(frozen=True)
class AssembledPosterior:
    """The posterior and the data it was built from.

    Attributes:
        log_posterior (LogPosterior): The log posterior of the preprocessed data; its `prior` is
            the prior.
        data (PreprocessedData): The data the posterior was built from, all of it, also the
            observations that the likelihood leaves out.
        vertex_to_simplex_matrix (sp.csr_array): The interpolation of one component of the
            parameter from the vertices to the simplices, shape `(num_simplices, num_vertices)`.
            Errors and posterior summaries are fields on the simplices, the resolution of the
            fields the forward model works with.
        ground_truth_simplex_angles (np.ndarray): The ground truth [rad] on the simplices (the
            angles of the interpolated ground truth), shape `(num_simplices,)`.
    """

    log_posterior: LogPosterior
    data: PreprocessedData
    vertex_to_simplex_matrix: sp.csr_array
    ground_truth_simplex_angles: NDArray[np.float64]


def assemble_posterior(
    problem: InferenceProblemConfig,
    project: Project,
    steps: StepReporter,
    logger: logging.Logger,
    observation_positions: NDArray[np.integer] | None = None,
) -> AssembledPosterior:
    """Load the mesh and the preprocessed data and build the posterior.

    Args:
        problem (InferenceProblemConfig): Which data and which model to use.
        project (Project): The project that the relative paths of `problem` refer to.
        steps (StepReporter): Reporter of the run, for the numbered progress steps.
        logger (logging.Logger): Logger of the run.
        observation_positions (np.ndarray | None): Positions in the observations of the data that
            the likelihood uses; the others are left out, e.g. held out for cross-validation. All
            observations if `None`. Defaults to `None`.

    Returns:
        AssembledPosterior: The posterior and the data (all of it).

    Raises:
        ValueError: If the preprocessed data does not belong to the mesh, or a position is not an
            index of the observations.
    """
    mesh_path = project.resolve_path(problem.mesh_path)
    data_dir = project.resolve_path(problem.data_dir)
    with steps.step(f"Loading the mesh and basis vectors of {mesh_path.parent}"):
        mesh = load_pyvista_mesh(mesh_path)
        basis_vectors = np.load(project.resolve_path(problem.basis_vectors_path))
    logger.info(f"      mesh: {mesh.n_points} vertices, {mesh.n_cells} triangles")
    with steps.step(f"Loading the preprocessed data from {data_dir}"):
        data = PreprocessedData.load(data_dir)
    _check_data_belongs_to_mesh(data, mesh, data_dir, mesh_path)
    _check_data_belongs_to_sites(data, problem.eikonal, data_dir)
    observed_site_indices, observed_vertex_indices, observed_activation_times = (
        _select_observations(data, observation_positions)
    )

    parametrization = problem.parametrization
    posterior_settings = PosteriorSettings(
        mesh=mesh,
        basis_vectors=basis_vectors,
        parametrization=parametrization,
        prior_mean_vector=parametrization.compute_prior_mean_vector(data.prior_mean),
        prior_parameters=problem.prior,
        eikonal_settings=problem.eikonal,
        likelihood_settings=LikelihoodSettings(
            observed_site_indices=observed_site_indices,
            observed_vertex_indices=observed_vertex_indices,
            data_vector=observed_activation_times,
            noise_variance=data.noise_variance,
        ),
    )
    with steps.step("Building the posterior"), _hang_watchdog():
        log_posterior = build_log_posterior(
            posterior_settings, interpolation_strategy=problem.interpolation
        )
    vertex_to_simplex_matrix = assemble_vertex_to_simplex_matrix(problem, mesh)
    return AssembledPosterior(
        log_posterior,
        data,
        vertex_to_simplex_matrix,
        compute_ground_truth_simplex_angles(data, parametrization, vertex_to_simplex_matrix),
    )


def assemble_vertex_to_simplex_matrix(
    problem: InferenceProblemConfig, mesh: pv.UnstructuredGrid
) -> sp.csr_array:
    """The interpolation of one component of the parameter from the vertices to the simplices.

    Args:
        problem (InferenceProblemConfig): Gives the interpolation strategy.
        mesh (pv.UnstructuredGrid): The triangular surface mesh of the problem.

    Returns:
        sp.csr_array: Shape `(num_simplices, num_vertices)`.
    """
    return sp.csr_array(
        problem.interpolation.assemble_matrix(mesh.points, get_triangle_connectivity(mesh))
    )


def compute_ground_truth_simplex_angles(
    data: PreprocessedData,
    parametrization: AngleParametrization | DoubledAngleVectorParametrization,
    vertex_to_simplex_matrix: sp.csr_array,
) -> NDArray[np.float64]:
    """The ground truth [rad] on the simplices, read like an estimate of the parametrization.

    The ground-truth angles are written as a parameter of the parametrization and interpolated to
    the simplices like the estimates, so that an error compares the same fields.

    Args:
        data (PreprocessedData): The data with the ground truth per vertex.
        parametrization (AngleParametrization | DoubledAngleVectorParametrization): The one of the
            problem.
        vertex_to_simplex_matrix (sp.csr_array): Interpolation from the vertices to the simplices.

    Returns:
        np.ndarray: Shape `(num_simplices,)`.
    """
    return compute_simplex_fiber_angles(
        parametrization.compute_parameter_from_angles(data.ground_truth),
        parametrization,
        vertex_to_simplex_matrix,
    )


def _check_data_belongs_to_mesh(
    data: PreprocessedData, mesh: pv.UnstructuredGrid, data_dir: Path, mesh_path: Path
) -> None:
    """Raise a `ValueError` if the fields of the data do not have one value per mesh vertex."""
    if data.prior_mean.shape != (mesh.n_points,) or data.ground_truth.shape != (mesh.n_points,):
        raise ValueError(
            f"The data in {data_dir} has fields of shape {data.prior_mean.shape} and "
            f"{data.ground_truth.shape}, but the mesh {mesh_path} has {mesh.n_points} "
            "vertices: the mesh is not the one the preprocessing run used."
        )


def _check_data_belongs_to_sites(
    data: PreprocessedData, eikonal: EikonalSolverSettings, data_dir: Path
) -> None:
    """Require the initial sites of the inference to be those the data was generated from."""
    data_sites = tuple(int(site) for site in data.initial_site_vertex_indices)
    if data_sites != tuple(eikonal.initial_site_inds):
        raise ValueError(
            f"The data in {data_dir} was generated from the initial sites {data_sites}, but the "
            f"inference uses {tuple(eikonal.initial_site_inds)}."
        )


def _select_observations(
    data: PreprocessedData,
    observation_positions: NDArray[np.integer] | None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """The sites, vertices and activation times of the observations at `observation_positions`
    (all if `None`)."""
    observations = (
        data.observed_site_indices,
        data.observed_vertex_indices,
        data.observed_activation_times,
    )
    if observation_positions is None:
        return observations
    num_observations = data.observed_vertex_indices.shape[0]
    if observation_positions.size and not (
        observation_positions.min() >= 0 and observation_positions.max() < num_observations
    ):
        raise ValueError(
            f"The observation positions range over [{observation_positions.min()}, "
            f"{observation_positions.max()}], but the data has {num_observations} observations."
        )
    return tuple(values[observation_positions] for values in observations)


@contextmanager
def _hang_watchdog(seconds: int = BUILD_HANG_TIMEOUT_SECONDS) -> Iterator[None]:
    """Dump the stack of every thread to stderr and end the process if the block takes longer than
    `seconds`.

    Building the posterior takes about 30 s, but some jobs have stayed in it for hours at full CPU
    load on a node (the dolfinx JIT compilation of the prior forms, the MPI initialization or a
    thread pool are the suspects). Without this they run until the time limit and say nothing; with
    it they leave the stack that shows where they are stuck, in the log of the job.
    """
    faulthandler.dump_traceback_later(seconds, exit=True, file=sys.stderr)
    try:
        yield
    finally:
        faulthandler.cancel_dump_traceback_later()

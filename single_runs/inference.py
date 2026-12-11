"""The inference problem shared by the MAP and the MCMC run.

Both runs infer the same posterior from the same preprocessed data (see
[`PreprocessingRun`][single_runs.preprocessing.PreprocessingRun]), so the settings of that posterior
and its assembly live here once; the runs themselves only optimize or sample it. The configuration
is a pure description; `assemble_posterior` loads the files it names and builds the posterior.

Classes:
    InferenceProblemConfig: Which data and which model the posterior is built from.
    AssembledPosterior: The posterior and the data it was built from.
    AssembledPosteriorComponents: The parts of the posterior and the data they were built from.

Functions:
    assemble_posterior: Load the mesh and the preprocessed data and build the posterior.
    assemble_posterior_components: The same, without composing the parts into a posterior.
    load_used_vertex_mask: The vertices that enter the forward model, without building a posterior.
"""

import faulthandler
import sys
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from ls_bayesian.common.logging import BaseLogger
from ls_bayesian.posterior.posterior import LogPosterior

from bayes_cep.mesh.interpolation import (
    LinearInterpolationStrategy,
    NearestNeighborInterpolationStrategy,
    compute_used_vertex_mask,
)
from bayes_cep.mesh.topology import get_triangle_connectivity
from bayes_cep.posterior.builder import PosteriorBuilder, PosteriorComponents, PosteriorSettings
from bayes_cep.posterior.eikonal_map import EikonalParameterToSolutionMap, EikonalSolverSettings
from bayes_cep.posterior.likelihood import LikelihoodSettings
from bayes_cep.posterior.prior import PriorParameters
from bayes_cep.run.directories import resolve_repository_path
from bayes_cep.run.progress import StepReporter
from single_runs.data import PreprocessedData, RawDataDirectory


# ==================================================================================================
@dataclass(frozen=True)
class InferenceProblemConfig:
    """Which data and which model the posterior of an inference run is built from.

    Attributes:
        raw_dir (Path): Directory containing `mesh.vtu` and `basis_vecs.npy`. It must be the one
            the preprocessing run used; `assemble_posterior` checks that the sizes agree.
        data_dir (Path): Directory with the data the posterior is conditioned on and the ground
            truth (the files of `PreprocessedData`). It can come from anywhere, e.g. the `results`
            directory of a preprocessing run.
        prior (PriorParameters): Parameters of the inference prior. Its mean is the prior mean
            of the preprocessed data.
        eikonal (EikonalSolverSettings): Forward-solver settings of the inference.
        interpolation (LinearInterpolationStrategy | NearestNeighborInterpolationStrategy):
            Interpolation of the vertex-based angle field onto simplices.
    """

    raw_dir: Path
    data_dir: Path
    prior: PriorParameters
    eikonal: EikonalSolverSettings
    interpolation: LinearInterpolationStrategy | NearestNeighborInterpolationStrategy

    # ----------------------------------------------------------------------------------------------
    def input_files(self) -> list[Path]:
        """The raw files and the preprocessed data the posterior is built from."""
        raw_data = RawDataDirectory.from_configured_path(self.raw_dir)
        return [
            raw_data.mesh_path,
            raw_data.basis_vectors_path,
            *PreprocessedData.file_paths(resolve_repository_path(self.data_dir)),
        ]


# ==================================================================================================
@dataclass(frozen=True)
class AssembledPosterior:
    """The posterior and the data it was built from.

    Attributes:
        log_posterior (LogPosterior): The log posterior of the preprocessed data; its `prior` is
            the prior.
        data (PreprocessedData): The data the posterior was built from.
        forward_map (EikonalParameterToSolutionMap): The forward map the posterior evaluates; its
            `solver_statistics` summarize the forward solves of the run.
    """

    log_posterior: LogPosterior
    data: PreprocessedData
    forward_map: EikonalParameterToSolutionMap


# ==================================================================================================
@dataclass(frozen=True)
class AssembledPosteriorComponents:
    """The likelihood, forward map and prior of the posterior, and the data they were built from.

    Attributes:
        components (PosteriorComponents): Likelihood, forward map and prior.
        data (PreprocessedData): The data the components were built from.
    """

    components: PosteriorComponents
    data: PreprocessedData


# ==================================================================================================
BUILD_HANG_TIMEOUT_SECONDS = 900


@contextmanager
def _hang_watchdog(seconds: int = BUILD_HANG_TIMEOUT_SECONDS) -> Iterator[None]:
    """Dump the stack of every thread to stderr and end the process if the block takes longer than
    `seconds`.

    Building the posterior takes about 30 s, but some jobs have stayed in it for hours at full CPU
    load on a node (the dolfinx JIT compilation of the prior forms, the MPI initialization or a
    thread pool are the suspects). Without this they run until the time limit and say nothing; with
    it they leave the stack that shows where they are stuck, in the log of the job."""
    faulthandler.dump_traceback_later(seconds, exit=True, file=sys.stderr)
    try:
        yield
    finally:
        faulthandler.cancel_dump_traceback_later()


# ==================================================================================================
def assemble_posterior(
    problem: InferenceProblemConfig,
    steps: StepReporter,
    logger: BaseLogger,
    observation_positions: np.ndarray[tuple[int], np.dtype[np.integer]] | None = None,
) -> AssembledPosterior:
    """Load the mesh and the preprocessed data and build the posterior.

    Args:
        problem (InferenceProblemConfig): Which data and which model to use.
        steps (StepReporter): Reporter of the run, for the numbered progress steps.
        logger (BaseLogger): Logger of the run.
        observation_positions (np.ndarray | None): Positions in the observations of the data that
            the likelihood uses; the others are left out, e.g. held out for cross-validation. All
            observations if `None`. Defaults to `None`.

    Returns:
        AssembledPosterior: The posterior and the data (all of it, also the observations left out).

    Raises:
        ValueError: If the preprocessed data does not belong to the mesh in `raw_dir`, or a
            position is not an index of the observations.
    """
    builder, data = _load_posterior_builder(problem, steps, logger, observation_positions)
    with steps.step("Building the posterior"), _hang_watchdog():
        components = builder.build_components()
        log_posterior = components.to_log_posterior(builder.posterior_logger)
    return AssembledPosterior(log_posterior, data, components.forward_map)


# ==================================================================================================
def assemble_posterior_components(
    problem: InferenceProblemConfig, steps: StepReporter, logger: BaseLogger
) -> AssembledPosteriorComponents:
    """Load the mesh and the preprocessed data and build the parts of the posterior.

    For runs that need the forward map and the likelihood themselves, which a `LogPosterior`
    keeps private (e.g. the Gauss-Newton Hessian of the Laplace approximation).

    Args:
        problem (InferenceProblemConfig): Which data and which model to use.
        steps (StepReporter): Reporter of the run, for the numbered progress steps.
        logger (BaseLogger): Logger of the run.

    Returns:
        AssembledPosteriorComponents: The likelihood, forward map and prior, and the data.

    Raises:
        ValueError: If the preprocessed data does not belong to the mesh in `raw_dir`.
    """
    builder, data = _load_posterior_builder(problem, steps, logger)
    with steps.step("Building the posterior components"), _hang_watchdog():
        components = builder.build_components()
    return AssembledPosteriorComponents(components, data)


# ==================================================================================================
def _load_posterior_builder(
    problem: InferenceProblemConfig,
    steps: StepReporter,
    logger: BaseLogger,
    observation_positions: np.ndarray[tuple[int], np.dtype[np.integer]] | None = None,
) -> tuple[PosteriorBuilder, PreprocessedData]:
    """Load the mesh and the preprocessed data and set up the builder of their posterior.

    The likelihood uses the observations at `observation_positions` (all if `None`)."""
    raw_data = RawDataDirectory.from_configured_path(problem.raw_dir)
    data_dir = resolve_repository_path(problem.data_dir)
    with steps.step(f"Loading the mesh and basis vectors from {raw_data.path}"):
        mesh = raw_data.load_mesh()
        basis_vectors = raw_data.load_basis_vectors()
    logger.info(f"      mesh: {mesh.n_points} vertices, {mesh.n_cells} triangles")
    with steps.step(f"Loading the preprocessed data from {data_dir}"):
        data = PreprocessedData.load(data_dir)
    if data.prior_mean.shape != (mesh.n_points,) or data.ground_truth.shape != (mesh.n_points,):
        raise ValueError(
            f"The data in {data_dir} has fields of shape {data.prior_mean.shape} and "
            f"{data.ground_truth.shape}, but the mesh in {raw_data.path} has {mesh.n_points} "
            "vertices: the raw data is not the one the preprocessing run used."
        )
    observed_vertex_indices = data.observed_vertex_indices
    observed_activation_times = data.observed_activation_times
    if observation_positions is not None:
        num_observations = observed_vertex_indices.shape[0]
        if observation_positions.size and not (
            observation_positions.min() >= 0 and observation_positions.max() < num_observations
        ):
            raise ValueError(
                f"The observation positions range over [{observation_positions.min()}, "
                f"{observation_positions.max()}], but the data has {num_observations} observations."
            )
        observed_vertex_indices = observed_vertex_indices[observation_positions]
        observed_activation_times = observed_activation_times[observation_positions]
    builder = PosteriorBuilder(
        PosteriorSettings(
            mesh=mesh,
            basis_vectors=basis_vectors,
            prior_mean_vector=data.prior_mean,
            prior_parameters=problem.prior,
            eikonal_settings=problem.eikonal,
            likelihood_settings=LikelihoodSettings(
                num_vertices=mesh.n_points,
                observed_vertex_indices=observed_vertex_indices,
                data_vector=observed_activation_times,
                noise_variance=data.noise_variance,
            ),
        ),
        interpolation_strategy=problem.interpolation,
    )
    return builder, data


# ==================================================================================================
def load_used_vertex_mask(problem: InferenceProblemConfig) -> np.ndarray:
    """The vertices that enter the forward model of the problem, shape `(num_vertices,)`.

    The same mask as `EikonalParameterToSolutionMap.used_vertex_mask`, from the mesh and the
    interpolation alone, for runs that post-process stored results without building a posterior.

    Args:
        problem (InferenceProblemConfig): Which mesh and which interpolation.

    Returns:
        np.ndarray: Boolean mask, true for the used vertices.
    """
    mesh = RawDataDirectory.from_configured_path(problem.raw_dir).load_mesh()
    matrix = problem.interpolation.assemble_matrix(mesh.points, get_triangle_connectivity(mesh))
    return compute_used_vertex_mask(matrix)

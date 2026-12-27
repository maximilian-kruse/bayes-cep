"""Preprocessing run: prior mean and synthetic observations from a given ground truth.

The ground truth is a fixed angle field on the mesh, read from a file (the smoothed patient field,
or the synthetic sample of `notebooks/synthetic_ground_truth.ipynb`). The run forward-solves it,
samples sparse noisy observations and chooses the prior mean from them. It is the only place where
data is generated: the MAP and MCMC runs read its run directory and nothing else of the data side,
so several inference runs (and studies) share exactly the same data.

The file names of the data are defined in
[`PreprocessedData`][runs.shared.preprocessed_data.PreprocessedData], which the inference runs use
to read the results of this run.

Classes:
    PreprocessingRunConfig: The ground truth, the observations and the forward model.
    PreprocessingRun: The preprocessing run.
"""

import logging
from dataclasses import dataclass
from pathlib import Path
from typing import override

import numpy as np
from pystuds import Metrics, Run, RunConfig, RunDirectory, StepReporter

from bayes_cep.mesh.interpolation import (
    LinearInterpolationStrategy,
    NearestNeighborInterpolationStrategy,
)
from bayes_cep.mesh.io import load_pyvista_mesh
from bayes_cep.model.eikonal_map import EikonalParameterToSolutionMap, EikonalSolverSettings
from bayes_cep.model.parametrization import AngleParametrization
from bayes_cep.preprocessing.synthetic_observations import (
    ObservationSamplingSettings,
    generate_synthetic_observations,
)
from bayes_cep.visualization.mesh_plots import build_axial_angle_panel, plot_fields
from runs.shared.preprocessed_data import PreprocessedData
from runs.shared.records import describe_array

GROUND_TRUTH_PLOT_FILE_NAME = "ground_truth.pdf"


# ==================================================================================================
@dataclass(frozen=True)
class PreprocessingRunConfig(RunConfig):
    """Generate synthetic observations from a ground truth, and choose the prior mean.

    There are no defaults: the reference values are in `runs.shared.reference`, and studies vary
    them from there. Relative paths are relative to the project root.

    Attributes:
        mesh_path (Path): Triangular surface mesh (`.vtu`).
        basis_vectors_path (Path): Local tangent-plane basis vectors per simplex (`.npy`), shape
            `(num_simplices, 3, 2)`.
        ground_truth_path (Path): Ground-truth fiber angle [rad] per vertex (`.npy`), shape
            `(num_vertices,)`.
        prior_mean_path (Path | None): Prior mean [rad] per vertex (`.npy`), shape
            `(num_vertices,)`, e.g. the result of a prior mean run;
            `None` for a zero prior mean. It is never the ground truth, whose mean is not known in
            a realistic scenario.
        observations (ObservationSamplingSettings): Number of observations, noise variance and
            seed of the synthetic data.
        eikonal (EikonalSolverSettings): Forward-solver settings that generate the data.
        interpolation (LinearInterpolationStrategy | NearestNeighborInterpolationStrategy):
            Interpolation of the vertex-based angle field onto simplices.
    """

    mesh_path: Path
    basis_vectors_path: Path
    ground_truth_path: Path
    prior_mean_path: Path | None
    observations: ObservationSamplingSettings
    eikonal: EikonalSolverSettings
    interpolation: LinearInterpolationStrategy | NearestNeighborInterpolationStrategy


# ==================================================================================================
class PreprocessingRun(Run[PreprocessingRunConfig]):
    """Generate the synthetic observations from the ground truth and build the prior mean.

    Metrics: `num_observed_vertices` and `prior_mean_angle` [rad] (the first entry of the prior
    mean).
    """

    config_type = PreprocessingRunConfig
    outputs = PreprocessedData.describe_files(
        {
            "ground_truth": "Ground-truth fiber angle [rad] per vertex (a copy of the input).",
            "prior_mean": "Prior mean [rad] per vertex, from the prior mean strategy.",
            "initial_site_vertex_indices": "Vertices of the initial sites.",
            "observed_site_indices": "Position of the site of every observation.",
            "observed_vertex_indices": "Indices of the observed vertices.",
            "observed_activation_times": "Noisy synthetic activation times at those vertices.",
            "noise_variance": "Variance of the observation noise (scalar).",
        }
    )

    @override
    def input_files(self) -> list[Path]:
        config = self.config
        paths = [config.mesh_path, config.basis_vectors_path, config.ground_truth_path]
        if config.prior_mean_path is not None:
            paths.append(config.prior_mean_path)
        return [self.project.resolve_path(path) for path in paths]

    @override
    def report(self, directory: RunDirectory) -> None:
        directory.plots_path.mkdir(exist_ok=True)
        data = PreprocessedData.load(directory.results_path)
        mesh = load_pyvista_mesh(self.project.resolve_path(self.config.mesh_path))
        plot_fields(
            [build_axial_angle_panel(mesh, data.ground_truth, "Ground truth")],
            directory.plots_path / GROUND_TRUTH_PLOT_FILE_NAME,
        )

    @override
    def _execute(self, directory: RunDirectory, logger: logging.Logger) -> Metrics:
        config = self.config
        steps = StepReporter(logger)

        with steps.step("Loading the mesh, the basis vectors and the ground truth"):
            mesh = load_pyvista_mesh(self.project.resolve_path(config.mesh_path))
            basis_vectors = np.load(self.project.resolve_path(config.basis_vectors_path))
            ground_truth = np.load(self.project.resolve_path(config.ground_truth_path))
        logger.info(f"      mesh: {mesh.n_points} vertices, {mesh.n_cells} triangles")
        logger.info(f"      {describe_array('ground truth [rad]', ground_truth)}")
        if ground_truth.shape != (mesh.n_points,):
            raise ValueError(
                f"The ground truth has shape {ground_truth.shape}, but the mesh has "
                f"{mesh.n_points} vertices."
            )

        with steps.step("Generating synthetic observations"):
            # The ground truth is a fiber-angle field, and a unit fiber gives the same activation
            # times in every parametrization, so the data do not depend on the inference's one.
            forward_map = EikonalParameterToSolutionMap(
                mesh, basis_vectors, config.eikonal, config.interpolation, AngleParametrization()
            )
            num_sites = len(config.eikonal.initial_site_inds)
            observed_site_indices, observed_vertex_indices, observed_activation_times = (
                generate_synthetic_observations(
                    forward_map, ground_truth, config.observations, num_sites
                )
            )
        logger.info(
            f"      observed {observed_vertex_indices.shape[0]} of {mesh.n_points} vertices, "
            f"{np.bincount(observed_site_indices, minlength=num_sites).tolist()} per site"
        )

        if config.prior_mean_path is None:
            prior_mean = np.zeros(mesh.n_points)
        else:
            with steps.step(f"Loading the prior mean from {config.prior_mean_path}"):
                prior_mean = np.load(self.project.resolve_path(config.prior_mean_path))
            if prior_mean.shape != (mesh.n_points,):
                raise ValueError(
                    f"The prior mean in {config.prior_mean_path} has shape {prior_mean.shape}, "
                    f"expected ({mesh.n_points},)."
                )
        logger.info(f"      {describe_array('prior mean [rad]', prior_mean)}")

        PreprocessedData(
            ground_truth=ground_truth,
            prior_mean=prior_mean,
            initial_site_vertex_indices=np.array(config.eikonal.initial_site_inds),
            observed_site_indices=observed_site_indices,
            observed_vertex_indices=observed_vertex_indices,
            observed_activation_times=observed_activation_times,
            noise_variance=config.observations.noise_variance,
        ).save(directory.results_path)
        return {
            "num_observed_vertices": int(observed_vertex_indices.shape[0]),
            "prior_mean_angle": float(prior_mean[0]),
        }

r"""Builds an `ls_bayesian` posterior for the fiber-orientation forward model.

Classes:
    PosteriorSettings: Settings for `build_log_posterior`.

Functions:
    build_log_posterior: Builds the prior, forward map, and likelihood from a given mesh and
        dataset, then composes an `ls_bayesian` `LogPosterior`.
"""

from dataclasses import dataclass

import numpy as np
import pyvista as pv
from ls_bayesian.common.logging import BaseLogger
from ls_bayesian.posterior import posterior
from numpy.typing import NDArray

from bayes_cep.mesh.interpolation import InterpolationStrategy
from bayes_cep.mesh.io import create_dolfinx_mesh
from bayes_cep.model.eikonal_map import EikonalParameterToSolutionMap, EikonalSolverSettings
from bayes_cep.model.likelihood import LikelihoodSettings, build_activation_time_likelihood
from bayes_cep.model.prior import PriorParameters, build_fiber_angle_prior


# ==================================================================================================
@dataclass(frozen=True)
class PosteriorSettings:
    """Settings for `build_log_posterior`.

    Attributes:
        mesh (pv.UnstructuredGrid): Triangular surface mesh, e.g. loaded via
            `bayes_cep.mesh.io.load_pyvista_mesh`.
        basis_vectors (np.ndarray): Local tangent-plane basis vectors per simplex, shape
            `(num_simplices, 3, 2)`.
        prior_mean_vector (np.ndarray): Prior mean angle field, given on mesh vertices.
        prior_parameters (PriorParameters): Bilaplacian SPDE parameters of the prior.
        eikonal_settings (EikonalSolverSettings): Eikonal forward solver settings.
        likelihood_settings (LikelihoodSettings): Observed activation-time data settings.
    """

    mesh: pv.UnstructuredGrid
    basis_vectors: np.ndarray[tuple[int, int, int], np.dtype[np.float64]]
    prior_mean_vector: NDArray[np.float64]
    prior_parameters: PriorParameters
    eikonal_settings: EikonalSolverSettings
    likelihood_settings: LikelihoodSettings


def build_log_posterior(
    settings: PosteriorSettings,
    interpolation_strategy: InterpolationStrategy,
    prior_logger: BaseLogger | None = None,
    posterior_logger: BaseLogger | None = None,
) -> posterior.LogPosterior:
    """Build the prior, forward map, and likelihood, then compose a `LogPosterior`.

    A `LogPosterior` is tied to one fixed dataset, so a different dataset (e.g. another synthetic
    replicate in a simulation study) needs a new call. The prior is `LogPosterior.prior`.

    Args:
        settings (PosteriorSettings): Mesh, prior, eikonal solver, and likelihood settings.
        interpolation_strategy (InterpolationStrategy): Strategy for interpolating the
            vertex-based parameter onto simplices for the forward map.
        prior_logger (BaseLogger | None, optional): Logger for the prior's evaluation
            diagnostics. Nothing is logged if `None`. Defaults to `None`.
        posterior_logger (BaseLogger | None, optional): Logger for the `LogPosterior`'s evaluation
            diagnostics. Nothing is logged if `None`. Defaults to `None`.

    Returns:
        posterior.LogPosterior: The assembled negative log-posterior.
    """
    prior = build_fiber_angle_prior(
        create_dolfinx_mesh(settings.mesh),
        settings.prior_mean_vector,
        settings.prior_parameters,
        logger=prior_logger,
    )
    forward_map = EikonalParameterToSolutionMap(
        settings.mesh, settings.basis_vectors, settings.eikonal_settings, interpolation_strategy
    )
    likelihood = build_activation_time_likelihood(
        settings.likelihood_settings, settings.mesh.n_points
    )
    return posterior.LogPosterior(likelihood, forward_map, prior, logger=posterior_logger)

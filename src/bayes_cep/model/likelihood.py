"""Gaussian activation-time likelihood for sparse point observations at mesh vertices.

An observation is the activation time at one vertex in the activation started from one initial
site.

Classes:
    LikelihoodSettings: Settings for observed activation times at a subset of mesh vertices.

Functions:
    build_activation_time_likelihood: Build a `GaussianLogLikelihood` from `LikelihoodSettings`.
"""

from dataclasses import dataclass

import numpy as np
from ls_bayesian.posterior import likelihood
from numpy.typing import NDArray


# ==================================================================================================
@dataclass(frozen=True)
class LikelihoodSettings:
    """Settings for observed activation times at a subset of mesh vertices.

    Observations are modelled as i.i.d. Gaussian noise around the true activation time
    (homoscedastic, uncorrelated). Each pair of site and vertex may be observed at most once.

    Attributes:
        observed_site_indices (np.ndarray): For every observation the position of its activation in
            `EikonalSolverSettings.initial_site_inds` (not a vertex index), shape
            `(num_observations,)`.
        observed_vertex_indices (np.ndarray): Indices of the observed vertices, shape
            `(num_observations,)`.
        data_vector (np.ndarray): Observed (noisy) activation times, shape `(num_observations,)`.
        noise_variance (float): Variance $\\sigma^2$ of the i.i.d. Gaussian observation noise.
    """

    observed_site_indices: NDArray[np.integer]
    observed_vertex_indices: NDArray[np.integer]
    data_vector: NDArray[np.float64]
    noise_variance: float


def build_activation_time_likelihood(
    settings: LikelihoodSettings, num_vertices: int, num_sites: int
) -> likelihood.GaussianLogLikelihood:
    """Build a `GaussianLogLikelihood` for sparse, homoscedastic point observations.

    Args:
        settings (LikelihoodSettings): Observation settings.
        num_vertices (int): Number of mesh vertices.
        num_sites (int): Number of initial sites of the forward map, whose solution stacks the
            activation times of all sites and has `num_sites * num_vertices` entries.

    Returns:
        likelihood.GaussianLogLikelihood: The assembled likelihood.

    Raises:
        ValueError: If the site and vertex indices differ in shape or are out of range, a pair of
            them occurs twice, or the data does not have one value per observation.
    """
    sites = np.asarray(settings.observed_site_indices)
    vertices = np.asarray(settings.observed_vertex_indices)
    if sites.shape != vertices.shape:
        raise ValueError(
            f"One site index per observed vertex is needed, got shapes {sites.shape} and "
            f"{vertices.shape}."
        )
    # An index out of range would silently address the activation times of another site
    for name, indices, size in (("site", sites, num_sites), ("vertex", vertices, num_vertices)):
        if indices.size and not (indices.min() >= 0 and indices.max() < size):
            raise ValueError(
                f"The observed {name} indices range over [{indices.min()}, {indices.max()}], "
                f"expected [0, {size - 1}]."
            )
    precision_values = np.full(vertices.shape[0], 1.0 / settings.noise_variance)
    observation_settings = likelihood.VertexObservationSettings(
        data_vector=settings.data_vector,
        num_vertices=num_sites * num_vertices,
        observed_vertex_indices=sites * num_vertices + vertices,
        precision_values=precision_values,
    )
    return likelihood.GaussianLogLikelihood.from_vertex_observations(observation_settings)

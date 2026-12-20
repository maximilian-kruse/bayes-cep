"""The data the inference runs read from a preprocessing run.

Classes:
    PreprocessedData: The ground truth, the prior mean and the synthetic observations.

Functions:
    build_observed_mask: Which vertices have an observation.
"""

from collections.abc import Mapping
from dataclasses import dataclass
from typing import ClassVar

import numpy as np

from runs.shared.records import ArrayRecord


def build_observed_mask(
    num_vertices: int, observed_vertex_indices: np.ndarray
) -> np.ndarray[tuple[int], np.dtype[np.bool_]]:
    """Boolean mask over the vertices that is true at the observed ones."""
    mask = np.zeros(num_vertices, dtype=bool)
    mask[observed_vertex_indices] = True
    return mask


@dataclass(frozen=True)
class PreprocessedData(ArrayRecord):
    """The data the inference runs work on, as written by the preprocessing run.

    Attributes:
        ground_truth (np.ndarray): Ground-truth fiber angle [rad] per vertex.
        prior_mean (np.ndarray): Prior mean [rad] per vertex, from the prior mean strategy of the
            preprocessing run (never the ground truth, whose mean is not known in a realistic
            scenario).
        observed_vertex_indices (np.ndarray): Indices of the observed vertices.
        observed_activation_times (np.ndarray): Noisy activation times at those vertices.
        noise_variance (float): Variance of the noise of the observations; the likelihood of the
            inference uses the same value, so that data and inference cannot disagree.
    """

    FILE_NAMES: ClassVar[Mapping[str, str]] = {
        "ground_truth": "ground_truth_angle_field.npy",
        "prior_mean": "prior_mean_angle_field.npy",
        "observed_vertex_indices": "observed_vertex_indices.npy",
        "observed_activation_times": "observed_activation_times.npy",
        "noise_variance": "observation_noise_variance.npy",
    }

    ground_truth: np.ndarray
    prior_mean: np.ndarray
    observed_vertex_indices: np.ndarray
    observed_activation_times: np.ndarray
    noise_variance: float

    @property
    def observed_mask(self) -> np.ndarray[tuple[int], np.dtype[np.bool_]]:
        """Boolean mask over the vertices that is true at the observed ones."""
        return build_observed_mask(self.ground_truth.shape[0], self.observed_vertex_indices)

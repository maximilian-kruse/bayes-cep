r"""Parametrizations of the fiber field: what the unknown of the inference is.

A fiber orientation is a line, so an angle $\theta$ and $\theta + \pi$ are the same fiber. The
inference can be posed on the angle itself (a real-valued Gaussian field that selects one branch)
or on the doubled-angle vector $(\cos 2\theta, \sin 2\theta)$ (two real-valued Gaussian fields and
no branch). The choice fixes three things that must agree: how the parameter becomes a tensor field
for the forward map, which Gaussian prior is placed on it, and how an estimate is read back as an
angle. A `FiberParametrization` bundles them, so that the forward map and the prior of one
posterior come from one object and cannot belong to different parametrizations.

The parameter vector stacks the components: $[m]$ for the angle, $[u_1; u_2]$ for the
doubled-angle vector, each component with one value per mesh vertex.

Classes:
    FiberParametrization: ABC interface of a parametrization.
    AngleParametrization: One fiber angle per vertex.
    DoubledAngleVectorParametrization: The doubled-angle vector per vertex.

Functions:
    compute_simplex_fiber_angles: The fiber angle of every simplex, from a parameter vector.
"""

from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import override

import dolfinx as dlx
import numpy as np
import scipy.sparse as sp
from eikonax import tensorfield
from ls_bayesian.common.logging import BaseLogger
from ls_bayesian.posterior import interfaces
from numpy.typing import NDArray

from bayes_cep.model.fiber_tensor import (
    AngleProjectorRule,
    DoubledAngleProjectorRule,
    FiberTensorSettings,
    build_fiber_tensor_field,
)
from bayes_cep.model.prior import (
    PriorParameters,
    build_fiber_angle_prior,
    build_fiber_vector_prior,
)


# ==================================================================================================
class FiberParametrization(ABC):
    r"""ABC interface of a parametrization of the fiber field.

    Subclasses are frozen dataclasses of their own parameters (they are part of a run's
    configuration) and implement the five operations below. Everything that depends on what the
    parameter vector means is behind this interface: the forward map, the prior and the readout of
    an estimate never branch on the type of the parametrization.
    """

    @property
    @abstractmethod
    def num_components(self) -> int:
        """Number of values per vertex; the parameter vector has `num_components * num_vertices`."""

    @abstractmethod
    def build_tensor_field(self, tensor_settings: FiberTensorSettings) -> tensorfield.TensorField:
        """The eikonax tensor field that turns the per-simplex parameters into metric tensors.

        Args:
            tensor_settings (FiberTensorSettings): Basis vectors and conduction velocities per
                simplex.

        Returns:
            tensorfield.TensorField: The field; its global parameter vector is the vector of the
                simplices, `num_components` values each, stacked by component.
        """

    @abstractmethod
    def build_prior(
        self,
        dlx_mesh: dlx.mesh.Mesh,
        mean_vector: NDArray[np.float64],
        parameters: PriorParameters,
        logger: BaseLogger | None = None,
    ) -> interfaces.GaussianPrior:
        """The Gaussian prior of the parameter vector.

        Args:
            dlx_mesh (dlx.mesh.Mesh): Dolfinx mesh to build the prior on.
            mean_vector (np.ndarray): Prior mean in parameter space, shape
                `(num_components * num_vertices,)`.
            parameters (PriorParameters): Bilaplacian SPDE parameters; the same for all components.
            logger (BaseLogger | None, optional): Logger for the prior's evaluation diagnostics.
                Defaults to `None`.

        Returns:
            interfaces.GaussianPrior: A prior with `num_components * num_vertices` parameters.

        Raises:
            ValueError: If `mean_vector` does not have the size of the parameter vector.
        """

    @abstractmethod
    def compute_fiber_angles(self, parameter_vector: NDArray[np.float64]) -> NDArray[np.float64]:
        """Read parameter vectors as one fiber angle [rad] per vertex.

        Args:
            parameter_vector (np.ndarray): One vector, shape `(num_components * num_vertices,)`, or
                a batch of them, e.g. the samples of a chain, shape
                `(..., num_components * num_vertices)`.

        Returns:
            np.ndarray: Fiber angles, shape `(..., num_vertices)`.
        """

    @abstractmethod
    def compute_parameter_from_angles(self, angles: NDArray[np.float64]) -> NDArray[np.float64]:
        """The parameter vector of fibers of the given angles (the inverse of the readout).

        Args:
            angles (np.ndarray): Fiber angles [rad], shape `(num_vertices,)`.

        Returns:
            np.ndarray: Shape `(num_components * num_vertices,)`.
        """

    @abstractmethod
    def compute_prior_mean_vector(self, mean_angles: NDArray[np.float64]) -> NDArray[np.float64]:
        """The prior mean in parameter space for a mean fiber-angle field.

        Args:
            mean_angles (np.ndarray): Mean fiber angle [rad] per vertex, e.g. the prior mean of the
                preprocessed data, shape `(num_vertices,)`.

        Returns:
            np.ndarray: Shape `(num_components * num_vertices,)`.
        """

    def check_parameter_vector(
        self, parameter_vector: NDArray[np.float64], num_vertices: int
    ) -> None:
        """Check that `parameter_vector` has `num_components * num_vertices` entries.

        Raises:
            ValueError: With the offending shape and the expected size.
        """
        expected = self.num_components * num_vertices
        if parameter_vector.shape != (expected,):
            raise ValueError(
                f"Expected a parameter vector of shape ({expected},) for {num_vertices} vertices "
                f"and {self.num_components} component(s), got {parameter_vector.shape}."
            )


# ==================================================================================================
@dataclass(frozen=True)
class AngleParametrization(FiberParametrization):
    """One fiber angle per vertex, a real-valued Gaussian field that selects a branch."""

    @property
    @override
    def num_components(self) -> int:
        return 1

    @override
    def build_tensor_field(self, tensor_settings: FiberTensorSettings) -> tensorfield.TensorField:
        return build_fiber_tensor_field(tensor_settings, AngleProjectorRule())

    @override
    def build_prior(
        self,
        dlx_mesh: dlx.mesh.Mesh,
        mean_vector: NDArray[np.float64],
        parameters: PriorParameters,
        logger: BaseLogger | None = None,
    ) -> interfaces.GaussianPrior:
        return build_fiber_angle_prior(dlx_mesh, mean_vector, parameters, logger=logger)

    @override
    def compute_fiber_angles(self, parameter_vector: NDArray[np.float64]) -> NDArray[np.float64]:
        """The parameter itself (a copy), not wrapped to any interval."""
        return np.array(parameter_vector, dtype=np.float64)

    @override
    def compute_parameter_from_angles(self, angles: NDArray[np.float64]) -> NDArray[np.float64]:
        return np.array(angles, dtype=np.float64)

    @override
    def compute_prior_mean_vector(self, mean_angles: NDArray[np.float64]) -> NDArray[np.float64]:
        return np.array(mean_angles, dtype=np.float64)


# ==================================================================================================
@dataclass(frozen=True)
class DoubledAngleVectorParametrization(FiberParametrization):
    r"""The doubled-angle vector $\mathbf{u} = (u_1, u_2)$ per vertex, no branch of the angle.

    The prior is two independent copies of the bilaplacian SPDE prior (the same $\kappa$, $\tau$,
    different seeds; `FiberVectorPrior`) on $u_1$ and $u_2$, with the mean $\bar{\mathbf{u}}$
    below. The tensor is that of `DoubledAngleProjectorRule`: the forward model maps the vector
    to $\mathbf{u} / \sqrt{|\mathbf{u}|^2 + \varepsilon^2}$, so that the direction is the fiber
    angle and the radius only enters through the contrast, which is one for
    $|\mathbf{u}| \gg \varepsilon$ (a smoothed projected Gaussian; the prior itself stays
    Gaussian). An angle is read as
    $\tfrac12 \operatorname{atan2}(u_2, u_1) \in (-\pi/2, \pi/2]$.

    Attributes:
        mean_length (float): Length $\ell \geq 0$ of the prior mean vector. A mean fiber angle
            $\bar\theta$ becomes $\bar{\mathbf{u}} = \ell\,(\cos 2\bar\theta, \sin 2\bar\theta)$.
            With $\ell = 0$ the prior has no preferred orientation and the mean angle is not
            used. There is no default: the length relative to the standard deviation of the prior
            sets how concentrated the orientation is around the mean.
        smoothing_length (float): The smoothing length $\varepsilon > 0$ of the forward model (see
            `DoubledAngleProjectorRule`), in the units of the parameter; small against the
            standard deviation of the prior. There is no default.
    """

    mean_length: float
    smoothing_length: float

    def __post_init__(self) -> None:
        if not np.isfinite(self.mean_length) or self.mean_length < 0.0:
            raise ValueError(
                f"mean_length must be finite and not negative, got {self.mean_length}."
            )
        if not np.isfinite(self.smoothing_length) or self.smoothing_length <= 0.0:
            raise ValueError(
                f"smoothing_length must be finite and positive, got {self.smoothing_length}."
            )

    @property
    @override
    def num_components(self) -> int:
        return 2

    @override
    def build_tensor_field(self, tensor_settings: FiberTensorSettings) -> tensorfield.TensorField:
        return build_fiber_tensor_field(
            tensor_settings, DoubledAngleProjectorRule(self.smoothing_length)
        )

    @override
    def build_prior(
        self,
        dlx_mesh: dlx.mesh.Mesh,
        mean_vector: NDArray[np.float64],
        parameters: PriorParameters,
        logger: BaseLogger | None = None,
    ) -> interfaces.GaussianPrior:
        return build_fiber_vector_prior(dlx_mesh, mean_vector, parameters, logger=logger)

    @override
    def compute_fiber_angles(self, parameter_vector: NDArray[np.float64]) -> NDArray[np.float64]:
        first, second = np.split(parameter_vector, 2, axis=-1)
        return 0.5 * np.arctan2(second, first)

    @override
    def compute_parameter_from_angles(self, angles: NDArray[np.float64]) -> NDArray[np.float64]:
        # Unit vectors: contrast 1 / sqrt(1 + smoothing_length^2), i.e. 0.995 for 0.1
        doubled = 2.0 * np.asarray(angles, dtype=np.float64)
        return np.concatenate([np.cos(doubled), np.sin(doubled)])

    @override
    def compute_prior_mean_vector(self, mean_angles: NDArray[np.float64]) -> NDArray[np.float64]:
        return self.mean_length * self.compute_parameter_from_angles(mean_angles)


# ==================================================================================================
def compute_simplex_fiber_angles(
    parameter_vector: NDArray[np.float64],
    parametrization: FiberParametrization,
    vertex_to_simplex_matrix: sp.spmatrix | sp.sparray,
) -> NDArray[np.float64]:
    """The fiber angle [rad] on every simplex that the forward model sees, of one vector or a batch.

    The parameter vector is interpolated to the simplices first, every component with the same
    matrix, and read as angles there. For the doubled-angle vector it is therefore the angle of the
    interpolated vector, not the interpolation of the vertex angles (the two coincide for the
    nearest-neighbor interpolation). Errors of an estimate are measured on these angles, at the
    resolution of the piecewise-constant fields of the forward model.

    Args:
        parameter_vector (np.ndarray): One vector, shape `(num_components * num_vertices,)`, or a
            batch of them (e.g. samples), shape `(num_vectors, num_components * num_vertices)`.
        parametrization (FiberParametrization): Reads the angles of the interpolated vector.
        vertex_to_simplex_matrix (sp.spmatrix | sp.sparray): Interpolation of one component from
            the vertices to the simplices, shape `(num_simplices, num_vertices)`.

    Returns:
        np.ndarray: Angle per simplex, shape `(num_simplices,)` or `(num_vectors, num_simplices)`.

    Raises:
        ValueError: If a parameter vector does not have `num_components * num_vertices` entries.
    """
    num_vertices = vertex_to_simplex_matrix.shape[1]
    if parameter_vector.shape[-1] != parametrization.num_components * num_vertices:
        raise ValueError(
            f"Expected parameter vectors of {parametrization.num_components * num_vertices} "
            f"entries for {num_vertices} vertices and {parametrization.num_components} "
            f"component(s), got shape {parameter_vector.shape}."
        )
    stacked_matrix = sp.kron(
        sp.identity(parametrization.num_components), vertex_to_simplex_matrix, format="csr"
    )
    interpolated = (stacked_matrix @ np.atleast_2d(parameter_vector).T).T
    angles = parametrization.compute_fiber_angles(interpolated)
    return angles[0] if parameter_vector.ndim == 1 else angles

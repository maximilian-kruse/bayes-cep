r"""Low-pass filtering of a fiber-angle field on any triangular surface mesh, e.g. the fine one.

The field is a per-vertex angle measured against a global basis of the mesh: the basis vectors
$e_1, e_2$ of every simplex vary smoothly over the surface, so that the angles of neighboring
vertices are comparable and the smoothing of the doubled-angle vector is meaningful. The filter
itself, the heat equation on the surface of `bayes_cep.statistics.axial_smoothing`, works on one
mesh and needs nothing else, so the mesh may be the inference mesh or a finer one, if the field and
the basis are given on it.

Functions:
    smooth_angle_field_with_basis: Smooth a per-vertex angle field and give the per-simplex fiber
        vectors of the result.
"""

from dataclasses import dataclass

import numpy as np
import pyvista as pv

from bayes_cep.mesh.topology import get_triangle_connectivity
from bayes_cep.statistics.axial_smoothing import smooth_axial_angle_field


# ==================================================================================================
@dataclass(frozen=True)
class SmoothedAngleField:
    r"""A smoothed fiber-angle field and its derived quantities.

    Attributes:
        vertex_angles (np.ndarray): Smoothed angles [rad] in $(-\pi/2, \pi/2]$, shape
            `(num_vertices,)`.
        coherence (np.ndarray): Local coherence in $[0, 1]$, shape `(num_vertices,)`; the angle is
            not meaningful where it is near zero.
        simplex_fiber_vectors (np.ndarray): Unit fiber vectors per simplex, shape
            `(num_simplices, 3)`, from the axial mean of the three vertex angles.
    """

    vertex_angles: np.ndarray[tuple[int], np.dtype[np.float64]]
    coherence: np.ndarray[tuple[int], np.dtype[np.float64]]
    simplex_fiber_vectors: np.ndarray[tuple[int, int], np.dtype[np.float64]]


# ==================================================================================================
def smooth_angle_field_with_basis(
    mesh: pv.UnstructuredGrid,
    vertex_angles: np.ndarray[tuple[int], np.dtype[np.float64]],
    basis_vectors: np.ndarray[tuple[int, int, int], np.dtype[np.float64]],
    scale: float,
    num_steps: int = 8,
) -> SmoothedAngleField:
    r"""Smooth a per-vertex fiber-angle field on `mesh` and convert the result to fiber vectors.

    The angle field is smoothed as the doubled-angle vector by
    [`smooth_axial_angle_field`][bayes_cep.statistics.axial_smoothing.smooth_axial_angle_field],
    a Gaussian of standard deviation `scale` along the surface. The fiber vector of a simplex is
    $\cos(\theta) e_1 + \sin(\theta) e_2$ for the axial mean $\theta$ of its three vertex angles,
    the convention of [`FiberTensor`][bayes_cep.posterior.fiber_tensor.FiberTensor]. The angles and
    the basis must belong to the same mesh, as they are only comparable with it.

    Args:
        mesh (pv.UnstructuredGrid): Triangular surface mesh of the field, the inference mesh or a
            finer one; not modified.
        vertex_angles (np.ndarray): Angles [rad] against the basis, shape `(num_vertices,)`. Only
            the angle modulo $\pi$ matters.
        basis_vectors (np.ndarray): Global basis of `mesh`, shape `(num_simplices, 3, 2)`;
            `basis_vectors[..., 0]` and `basis_vectors[..., 1]` are $e_1$ and $e_2$.
        scale (float): Standard deviation of the smoothing in the units of the mesh coordinates;
            `0` only wraps the angles.
        num_steps (int): Number of implicit time steps of the smoothing. Defaults to `8`.

    Returns:
        SmoothedAngleField: The smoothed angles, their coherence and the simplex fiber vectors.

    Raises:
        ValueError: If the shape of `basis_vectors` is not `(num_simplices, 3, 2)`, or for the
            conditions of `smooth_axial_angle_field` (angle shape, negative `scale`, `num_steps`).
    """
    connectivity = get_triangle_connectivity(mesh)
    if basis_vectors.shape != (connectivity.shape[0], 3, 2):
        raise ValueError(
            f"Got a basis of shape {basis_vectors.shape} for a mesh with {connectivity.shape[0]} "
            f"simplices, expected {(connectivity.shape[0], 3, 2)}."
        )
    smoothed_angles, coherence = smooth_axial_angle_field(mesh, vertex_angles, scale, num_steps)
    simplex_angles = 0.5 * np.angle(np.mean(np.exp(2j * smoothed_angles[connectivity]), axis=1))
    simplex_fiber_vectors = (
        np.cos(simplex_angles)[:, None] * basis_vectors[..., 0]
        + np.sin(simplex_angles)[:, None] * basis_vectors[..., 1]
    )
    return SmoothedAngleField(
        vertex_angles=smoothed_angles,
        coherence=coherence,
        simplex_fiber_vectors=simplex_fiber_vectors,
    )

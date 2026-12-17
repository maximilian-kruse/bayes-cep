r"""Smoothing of an axial fiber-angle field on a triangular surface mesh.

A fiber direction is axial, so angles and vectors cannot be averaged directly: a vector and its
negative are the same fiber, and their average is zero. The field is therefore smoothed as the
doubled-angle unit vector $z = e^{2i\theta}$, which is the same for $\theta$ and $\theta + \pi$, and
the smoothed angle is half the angle of the smoothed $z$.

The smoothing is the heat equation on the surface, $\partial_t z = \Delta z$, for the time
$t = s^2 / 2$ (a Gaussian of standard deviation $s$ in the surface distance, in the flat limit). It
follows the surface, so a neighborhood does not reach across a thin wall or between two nearby
veins, and the boundary of the mesh has no flux. The Laplacian is the finite element one of the
mesh (cotangent weights) with a lumped mass matrix, and the time is split into several implicit
steps, which approximates the Gaussian kernel much better than one step.

Functions:
    smooth_axial_angle_field: Smooth a per-vertex angle field; also returns the local coherence.
    smooth_fiber_field: Smooth a per-simplex fiber vector field; also returns the vertex angles and
        the coherence.
"""

import numpy as np
import pyvista as pv
import scipy.sparse as sp
from scipy.sparse.linalg import splu

from bayes_cep.mesh.topology import get_triangle_connectivity
from bayes_cep.preprocessing.angle_field import (
    compute_angle_from_fiber_vectors,
    interpolate_simplex_field_to_vertices,
)

COTANGENT_DEGENERACY_TOLERANCE = 1e-12


# ==================================================================================================
def smooth_axial_angle_field(
    mesh: pv.UnstructuredGrid,
    vertex_angles: np.ndarray[tuple[int], np.dtype[np.float64]],
    scale: float,
    num_steps: int = 8,
) -> tuple[
    np.ndarray[tuple[int], np.dtype[np.float64]], np.ndarray[tuple[int], np.dtype[np.float64]]
]:
    r"""Smooth a per-vertex axial angle field on a surface mesh.

    Args:
        mesh (pv.UnstructuredGrid): Triangular surface mesh; not modified.
        vertex_angles (np.ndarray): Angles in radians, shape `(num_vertices,)`. Only the angle
            modulo $\pi$ matters.
        scale (float): Standard deviation $s$ of the Gaussian smoothing, in the units of the mesh
            coordinates. `0` returns the field wrapped onto $(-\pi/2, \pi/2]$, with full coherence.
        num_steps (int): Number of implicit time steps the smoothing time is split into. More steps
            approximate the Gaussian kernel better, one step gives a heavier-tailed kernel.
            Defaults to `8`.

    Returns:
        tuple[np.ndarray, np.ndarray]: The smoothed angles in $(-\pi/2, \pi/2]$ and the coherence
            $|z_s| \in [0, 1]$, both of shape `(num_vertices,)`. The coherence is one where the
            neighboring directions agree and near zero where they cancel, and the angle is not
            meaningful there.

    Raises:
        ValueError: If `vertex_angles` does not have one entry per vertex, `scale` is negative or
            `num_steps` is not positive.
    """
    if vertex_angles.shape != (mesh.n_points,):
        raise ValueError(
            f"Got angles of shape {vertex_angles.shape} for a mesh with {mesh.n_points} vertices."
        )
    if scale < 0.0:
        raise ValueError(f"The smoothing scale must not be negative, got {scale}.")
    if num_steps <= 0:
        raise ValueError(f"The number of steps must be positive, got {num_steps}.")

    doubled_angle_vectors = np.stack(
        [np.cos(2.0 * vertex_angles), np.sin(2.0 * vertex_angles)], axis=1
    )
    if scale > 0.0:
        stiffness_matrix, lumped_mass = _assemble_stiffness_and_lumped_mass(
            mesh.points, get_triangle_connectivity(mesh)
        )
        step_time = scale**2 / 2.0 / num_steps
        step_matrix = (sp.diags_array(lumped_mass) + step_time * stiffness_matrix).tocsc()
        factorization = splu(step_matrix)
        for _ in range(num_steps):
            doubled_angle_vectors = factorization.solve(
                lumped_mass[:, None] * doubled_angle_vectors
            )
    coherence = np.linalg.norm(doubled_angle_vectors, axis=1)
    smoothed_angles = 0.5 * np.arctan2(doubled_angle_vectors[:, 1], doubled_angle_vectors[:, 0])
    return smoothed_angles, coherence


# ==================================================================================================
def smooth_fiber_field(
    mesh: pv.UnstructuredGrid,
    fiber_field: np.ndarray[tuple[int, int], np.dtype[np.float64]],
    basis_vectors: np.ndarray[tuple[int, int, int], np.dtype[np.float64]],
    scale: float,
    num_steps: int = 8,
) -> tuple[
    np.ndarray[tuple[int, int], np.dtype[np.float64]],
    np.ndarray[tuple[int], np.dtype[np.float64]],
    np.ndarray[tuple[int], np.dtype[np.float64]],
]:
    r"""Smooth a per-simplex fiber vector field of a surface mesh.

    The vectors are converted to angles against the basis vectors, moved to the vertices (axial
    area-weighted mean), smoothed by `smooth_axial_angle_field`, and moved back to the simplices as
    the axial mean of the three vertex angles. The result is a drop-in replacement of `fiber_field`
    for the preprocessing; the vertex angles are the smoothed field before that last averaging.

    Args:
        mesh (pv.UnstructuredGrid): Triangular surface mesh; not modified.
        fiber_field (np.ndarray): Per-simplex 3D fiber vectors, shape `(num_simplices, 3)`.
        basis_vectors (np.ndarray): Local tangent-plane basis vectors per simplex, shape
            `(num_simplices, 3, 2)`.
        scale (float): Standard deviation of the Gaussian smoothing, in the units of the mesh
            coordinates.
        num_steps (int): Number of implicit time steps. Defaults to `8`.

    Returns:
        tuple[np.ndarray, np.ndarray, np.ndarray]: The smoothed unit fiber vectors, shape
            `(num_simplices, 3)`, the smoothed vertex angles in $(-\pi/2, \pi/2]$ and the vertex
            coherence, both of shape `(num_vertices,)`.
    """
    simplex_angles = compute_angle_from_fiber_vectors(
        fiber_field, basis_vectors[..., 0], basis_vectors[..., 1]
    )
    vertex_angles, coherence = smooth_axial_angle_field(
        mesh, interpolate_simplex_field_to_vertices(mesh, simplex_angles), scale, num_steps
    )
    connectivity = get_triangle_connectivity(mesh)
    smoothed_simplex_angles = 0.5 * np.angle(
        np.mean(np.exp(2j * vertex_angles[connectivity]), axis=1)
    )
    smoothed_fiber_field = (
        np.cos(smoothed_simplex_angles)[:, None] * basis_vectors[..., 0]
        + np.sin(smoothed_simplex_angles)[:, None] * basis_vectors[..., 1]
    )
    return smoothed_fiber_field, vertex_angles, coherence


# --------------------------------------------------------------------------------------------------
def _assemble_corner_stencils(
    vertex_coordinates: np.ndarray[tuple[int, int], np.dtype[np.float64]],
    connectivity: np.ndarray[tuple[int, int], np.dtype[np.integer]],
) -> tuple[
    np.ndarray[tuple[int], np.dtype[np.integer]],
    np.ndarray[tuple[int], np.dtype[np.integer]],
    np.ndarray[tuple[int], np.dtype[np.float64]],
    np.ndarray[tuple[int], np.dtype[np.float64]],
]:
    """Per triangle corner, the opposite edge and its cotangent weight, and the lumped mass.

    The weight of an edge is half the sum of the cotangents of the two angles opposite to it, so
    the finite element Laplacian is assembled from the half cotangents of both triangles of an edge.
    A triangle with an obtuse angle gives a negative weight, which is correct for the finite
    element operator.

    Args:
        vertex_coordinates (np.ndarray): Mesh vertex coordinates, shape `(num_vertices, 3)`.
        connectivity (np.ndarray): Triangle vertex indices, shape `(num_simplices, 3)`.

    Returns:
        tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]: The two end vertices of the edge
            opposite to every corner and half the cotangent of the corner angle, each of shape
            `(3 * num_simplices,)`, and a third of the area of the adjacent triangles per vertex,
            shape `(num_vertices,)`.
    """
    lumped_mass = np.zeros(vertex_coordinates.shape[0])
    firsts, seconds, half_cotangents = [], [], []
    for corner in range(3):
        apex = connectivity[:, corner]
        first = connectivity[:, (corner + 1) % 3]
        second = connectivity[:, (corner + 2) % 3]
        edge_to_first = vertex_coordinates[first] - vertex_coordinates[apex]
        edge_to_second = vertex_coordinates[second] - vertex_coordinates[apex]
        double_area = np.linalg.norm(np.cross(edge_to_first, edge_to_second), axis=1)
        cotangent = np.einsum("ij,ij->i", edge_to_first, edge_to_second) / np.maximum(
            double_area, COTANGENT_DEGENERACY_TOLERANCE
        )
        # The edge opposite to the apex connects `first` and `second`
        firsts.append(first)
        seconds.append(second)
        half_cotangents.append(0.5 * cotangent)
        np.add.at(lumped_mass, apex, double_area / 6.0)
    return (
        np.concatenate(firsts),
        np.concatenate(seconds),
        np.concatenate(half_cotangents),
        lumped_mass,
    )


# --------------------------------------------------------------------------------------------------
def _assemble_stiffness_matrix(
    first: np.ndarray[tuple[int], np.dtype[np.integer]],
    second: np.ndarray[tuple[int], np.dtype[np.integer]],
    edge_weights: np.ndarray[tuple[int], np.dtype[np.float64]],
    num_vertices: int,
) -> sp.csr_array:
    """Assemble the stiffness matrix (positive semidefinite for positive weights) from the weights
    of the corner edges, so that `K @ u` is the weighted Laplacian of the vertex field `u`."""
    return sp.coo_array(
        (
            np.concatenate([-edge_weights, -edge_weights, edge_weights, edge_weights]),
            (
                np.concatenate([first, second, first, second]),
                np.concatenate([second, first, first, second]),
            ),
        ),
        shape=(num_vertices, num_vertices),
    ).tocsr()


# --------------------------------------------------------------------------------------------------
def _assemble_stiffness_and_lumped_mass(
    vertex_coordinates: np.ndarray[tuple[int, int], np.dtype[np.float64]],
    connectivity: np.ndarray[tuple[int, int], np.dtype[np.integer]],
) -> tuple[sp.csr_array, np.ndarray[tuple[int], np.dtype[np.float64]]]:
    """Assemble the cotangent stiffness matrix and the lumped (vertex area) mass vector.

    Args:
        vertex_coordinates (np.ndarray): Mesh vertex coordinates, shape `(num_vertices, 3)`.
        connectivity (np.ndarray): Triangle vertex indices, shape `(num_simplices, 3)`.

    Returns:
        tuple[sp.csr_array, np.ndarray]: The stiffness matrix, shape `(num_vertices,
            num_vertices)`, and a third of the area of the adjacent triangles per vertex, shape
            `(num_vertices,)`.
    """
    first, second, half_cotangent, lumped_mass = _assemble_corner_stencils(
        vertex_coordinates, connectivity
    )
    return (
        _assemble_stiffness_matrix(first, second, half_cotangent, vertex_coordinates.shape[0]),
        lumped_mass,
    )

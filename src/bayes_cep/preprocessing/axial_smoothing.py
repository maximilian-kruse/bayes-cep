r"""Smoothing of a fiber field on a triangular surface mesh.

A fiber direction is axial: a vector and its negative are the same fiber, and their average is zero.
The field is therefore smoothed as the structure tensor $T = f \otimes f$ of the unit fibers, which
is the same for $f$ and $-f$ and needs no basis of the tangent planes. The smoothed fiber of a
triangle is the principal eigenvector of $P T_s P$, with $T_s$ the smoothed tensor and
$P = I - n n^\top$ the projection onto its tangent plane. In a single tangent plane this is the same
as smoothing the doubled-angle vector $e^{2i\theta}$.

The smoothing is the heat equation on the surface, $\partial_t T = \Delta T$ for every component,
for the time $t = s^2 / 2$ (a Gaussian of standard deviation $s$ in the surface distance, in the
flat limit). It follows the surface, so a neighborhood does not reach across a thin wall or between
two nearby veins, and the boundary of the mesh has no flux. The Laplacian is the finite element one
of the mesh (cotangent weights) with a lumped mass matrix, and the time is split into several
implicit steps, which approximates the Gaussian kernel much better than one step.

Functions:
    smooth_fiber_field: Smooth a per-simplex fiber vector field; also returns the local coherence.
"""

import numpy as np
import pyvista as pv
import scipy.sparse as sp
from numpy.typing import NDArray
from scipy.sparse.linalg import splu

from bayes_cep.mesh.topology import get_triangle_connectivity

COTANGENT_DEGENERACY_TOLERANCE = 1e-12


def smooth_fiber_field(
    mesh: pv.UnstructuredGrid,
    fiber_field: NDArray[np.float64],
    scale: float,
    num_steps: int = 8,
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    r"""Smooth a per-simplex fiber vector field of a surface mesh.

    The tensors $f \otimes f$ of the unit fibers are moved to the vertices (area-weighted mean),
    smoothed by the heat equation, moved back to the simplices (mean of the three vertices) and
    projected onto the tangent planes, where the principal eigenvector is the smoothed fiber.

    Args:
        mesh (pv.UnstructuredGrid): Triangular surface mesh; not modified.
        fiber_field (np.ndarray): Per-simplex 3D fiber vectors, shape `(num_simplices, 3)`. Sign
            and length do not matter.
        scale (float): Standard deviation $s$ of the Gaussian smoothing, in the units of the mesh
            coordinates. `0` only averages the tensors to the vertices and back.
        num_steps (int): Number of implicit time steps the smoothing time is split into. More steps
            approximate the Gaussian kernel better, one step gives a heavier-tailed kernel.
            Defaults to `8`.

    Returns:
        tuple[np.ndarray, np.ndarray]: The smoothed unit tangent fibers, shape
            `(num_simplices, 3)`, with the sign closest to the input fiber, and the coherence per
            simplex, shape `(num_simplices,)`: the difference $\lambda_1 - \lambda_2 \in [0, 1]$
            of the two tangent eigenvalues. It is one where the neighboring directions agree and
            near zero where they cancel, and the direction is not meaningful there.

    Raises:
        ValueError: If `fiber_field` does not have one nonzero vector per simplex, `scale` is
            negative or `num_steps` is not positive.
    """
    connectivity = get_triangle_connectivity(mesh)
    if fiber_field.shape != (connectivity.shape[0], 3):
        raise ValueError(
            f"Got fibers of shape {fiber_field.shape} for {connectivity.shape[0]} simplices."
        )
    if scale < 0.0:
        raise ValueError(f"The smoothing scale must not be negative, got {scale}.")
    if num_steps <= 0:
        raise ValueError(f"The number of steps must be positive, got {num_steps}.")
    lengths = np.linalg.norm(fiber_field, axis=1)
    if np.any(lengths == 0.0):
        raise ValueError(f"{int(np.sum(lengths == 0.0))} fibers have length zero.")
    fibers = fiber_field / lengths[:, None]

    corners = np.asarray(mesh.points, dtype=np.float64)[connectivity]
    normals = np.cross(corners[:, 1] - corners[:, 0], corners[:, 2] - corners[:, 0])
    double_areas = np.linalg.norm(normals, axis=1)
    normals /= double_areas[:, None]

    weighted_tensors = double_areas[:, None] * (fibers[:, :, None] * fibers[:, None, :]).reshape(
        -1, 9
    )
    vertex_tensors = np.zeros((mesh.n_points, 9))
    vertex_weights = np.zeros(mesh.n_points)
    for corner in range(3):
        np.add.at(vertex_tensors, connectivity[:, corner], weighted_tensors)
        np.add.at(vertex_weights, connectivity[:, corner], double_areas)
    vertex_tensors /= vertex_weights[:, None]

    if scale > 0.0:
        stiffness_matrix, lumped_mass = _assemble_stiffness_and_lumped_mass(
            mesh.points, connectivity
        )
        step_time = scale**2 / 2.0 / num_steps
        step_matrix = (sp.diags_array(lumped_mass) + step_time * stiffness_matrix).tocsc()
        factorization = splu(step_matrix)
        for _ in range(num_steps):
            vertex_tensors = factorization.solve(lumped_mass[:, None] * vertex_tensors)

    simplex_tensors = vertex_tensors[connectivity].mean(axis=1).reshape(-1, 3, 3)
    projectors = np.eye(3) - normals[:, :, None] * normals[:, None, :]
    eigenvalues, eigenvectors = np.linalg.eigh(projectors @ simplex_tensors @ projectors)
    smoothed_fibers = eigenvectors[:, :, -1]
    opposite = np.einsum("ij,ij->i", smoothed_fibers, fibers) < 0.0
    smoothed_fibers = np.where(opposite[:, None], -smoothed_fibers, smoothed_fibers)
    # The smallest of the three eigenvalues is the zero of the normal direction
    coherence = eigenvalues[:, 2] - eigenvalues[:, 1]
    return smoothed_fibers, coherence


def _assemble_corner_stencils(
    vertex_coordinates: NDArray[np.float64],
    connectivity: np.ndarray[tuple[int, int], np.dtype[np.integer]],
) -> tuple[
    NDArray[np.integer],
    NDArray[np.integer],
    NDArray[np.float64],
    NDArray[np.float64],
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


def _assemble_stiffness_matrix(
    first: NDArray[np.integer],
    second: NDArray[np.integer],
    edge_weights: NDArray[np.float64],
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


def _assemble_stiffness_and_lumped_mass(
    vertex_coordinates: NDArray[np.float64],
    connectivity: np.ndarray[tuple[int, int], np.dtype[np.integer]],
) -> tuple[sp.csr_array, NDArray[np.float64]]:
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

"""Small meshes for the tests: a regular triangulation of the unit square in the plane z = 0."""

import numpy as np
import pyvista as pv
from numpy.typing import NDArray


def build_unit_square_mesh(num_points_per_side: int) -> pv.UnstructuredGrid:
    """A triangulated unit square, vertex `i * n + j` at `(j, i) / (n - 1)`, two triangles a cell.

    Args:
        num_points_per_side (int): Number of vertices per side, at least 2.

    Returns:
        pv.UnstructuredGrid: The mesh, `n^2` vertices and `2 (n - 1)^2` triangles.
    """
    side = np.linspace(0.0, 1.0, num_points_per_side)
    x, y = np.meshgrid(side, side)
    points = np.column_stack([x.ravel(), y.ravel(), np.zeros(x.size)])
    corner = np.arange(num_points_per_side - 1)
    lower_left = (corner[:, None] * num_points_per_side + corner[None, :]).ravel()
    lower_right, upper_left = lower_left + 1, lower_left + num_points_per_side
    upper_right = upper_left + 1
    triangles = np.concatenate(
        [
            np.column_stack([lower_left, lower_right, upper_right]),
            np.column_stack([lower_left, upper_right, upper_left]),
        ]
    )
    cells = np.column_stack([np.full(len(triangles), 3), triangles]).ravel()
    celltypes = np.full(len(triangles), pv.CellType.TRIANGLE)
    return pv.UnstructuredGrid(cells, celltypes, points)


def build_flat_basis_vectors(num_simplices: int) -> NDArray[np.float64]:
    """The tangent basis of a mesh in the plane z = 0, shape `(num_simplices, 3, 2)`."""
    basis = np.zeros((num_simplices, 3, 2))
    basis[:, 0, 0] = 1.0
    basis[:, 1, 1] = 1.0
    return basis

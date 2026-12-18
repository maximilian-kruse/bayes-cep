"""The mesh layer: loading, the conversion to dolfinx, topology and interpolation."""

from pathlib import Path

import numpy as np
import pytest
import pyvista as pv

from bayes_cep.mesh.interpolation import (
    InterpolationStrategy,
    LinearInterpolationStrategy,
    NearestNeighborInterpolationStrategy,
)
from bayes_cep.mesh.io import create_dolfinx_mesh, load_pyvista_mesh
from bayes_cep.mesh.topology import find_unique_edges, get_triangle_connectivity
from tests.helpers import SQUARE_MESH_SIDE


def test_loaded_mesh_keeps_points_and_triangles(
    square_mesh: pv.UnstructuredGrid, square_mesh_path: Path
) -> None:
    mesh = load_pyvista_mesh(square_mesh_path)

    np.testing.assert_allclose(mesh.points, square_mesh.points)
    np.testing.assert_array_equal(
        get_triangle_connectivity(mesh), get_triangle_connectivity(square_mesh)
    )


def test_a_mesh_with_quadrilaterals_is_rejected(tmp_path: Path) -> None:
    quad = pv.UnstructuredGrid(
        np.array([4, 0, 1, 2, 3]),
        np.array([pv.CellType.QUAD]),
        np.array([[0.0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0]]),
    )
    path = tmp_path / "quad.vtu"
    quad.save(str(path))

    with pytest.raises(ValueError, match="triangular"):
        load_pyvista_mesh(path)


def test_dolfinx_mesh_keeps_the_input_index_of_every_vertex(
    square_mesh: pv.UnstructuredGrid,
) -> None:
    """The dolfinx geometry is reordered, but `input_global_indices` gives back the pyvista order,
    which the prior relies on to index the parameter."""
    geometry = create_dolfinx_mesh(square_mesh).geometry

    np.testing.assert_allclose(geometry.x, square_mesh.points[geometry.input_global_indices])


def test_unique_edges_count_interior_edges_twice_and_boundary_edges_once(
    square_mesh: pv.UnstructuredGrid,
) -> None:
    edges, counts = find_unique_edges(get_triangle_connectivity(square_mesh))

    assert (counts == 1).sum() == 4 * (SQUARE_MESH_SIDE - 1)
    assert set(counts) == {1, 2}
    assert len(edges) == len(set(map(tuple, edges)))


def test_linear_interpolation_reproduces_a_linear_field_at_the_centroids(
    square_mesh: pv.UnstructuredGrid,
) -> None:
    connectivity = get_triangle_connectivity(square_mesh)
    field = 2.0 * square_mesh.points[:, 0] - 3.0 * square_mesh.points[:, 1]

    matrix = LinearInterpolationStrategy().assemble_matrix(square_mesh.points, connectivity)

    centroids = square_mesh.points[connectivity].mean(axis=1)
    np.testing.assert_allclose(matrix @ field, 2.0 * centroids[:, 0] - 3.0 * centroids[:, 1])


@pytest.mark.parametrize(
    "strategy", [LinearInterpolationStrategy(), NearestNeighborInterpolationStrategy()]
)
def test_interpolation_rows_are_weights_that_sum_to_one(
    square_mesh: pv.UnstructuredGrid, strategy: InterpolationStrategy
) -> None:
    connectivity = get_triangle_connectivity(square_mesh)

    matrix = strategy.assemble_matrix(square_mesh.points, connectivity)

    assert matrix.shape == (len(connectivity), square_mesh.n_points)
    np.testing.assert_allclose(np.asarray(matrix.sum(axis=1)).ravel(), 1.0)


def test_nearest_neighbor_interpolation_takes_a_vertex_of_the_triangle(
    square_mesh: pv.UnstructuredGrid,
) -> None:
    connectivity = get_triangle_connectivity(square_mesh)

    matrix = (
        NearestNeighborInterpolationStrategy()
        .assemble_matrix(square_mesh.points, connectivity)
        .tocsr()
    )

    for simplex, row in enumerate(matrix):
        assert row.indices[0] in connectivity[simplex]

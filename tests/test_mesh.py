"""The mesh layer: loading, the conversion to dolfinx, topology, interpolation and distances."""

from pathlib import Path

import numpy as np
import pytest
import pyvista as pv

from bayes_cep.mesh.geodesic import (
    assemble_centroid_edge_length_graph,
    assemble_edge_length_graph,
    compute_graph_distances,
)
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


# ==================================================================================================
def _vertex_coordinates_and_triangles(
    square_mesh: pv.UnstructuredGrid,
) -> tuple[np.ndarray, np.ndarray]:
    return np.asarray(square_mesh.points), get_triangle_connectivity(square_mesh)


def test_the_edge_length_graph_is_symmetric_with_the_edge_lengths_as_weights(
    square_mesh: pv.UnstructuredGrid,
) -> None:
    points, triangles = _vertex_coordinates_and_triangles(square_mesh)

    graph = assemble_edge_length_graph(points, triangles)

    assert graph.shape == (points.shape[0], points.shape[0])
    assert abs(graph - graph.T).max() == 0.0
    rows, columns = graph.nonzero()
    np.testing.assert_allclose(
        graph[rows, columns], np.linalg.norm(points[rows] - points[columns], axis=1)
    )
    assert graph.nnz == 2 * find_unique_edges(triangles)[0].shape[0]


def test_graph_distances_follow_the_edges_and_are_not_shorter_than_the_straight_line(
    square_mesh: pv.UnstructuredGrid,
) -> None:
    points, triangles = _vertex_coordinates_and_triangles(square_mesh)
    graph = assemble_edge_length_graph(points, triangles)
    side = SQUARE_MESH_SIDE

    distances = compute_graph_distances(graph, np.array([0, side - 1]))

    assert distances.shape == (2, points.shape[0])
    np.testing.assert_allclose(distances[0, :side], np.linspace(0.0, 1.0, side))  # along an edge
    assert distances[0, side - 1] == pytest.approx(1.0)
    assert np.all(distances[0] >= np.linalg.norm(points - points[0], axis=1) - 1e-12)
    np.testing.assert_allclose(distances[0, side - 1], distances[1, 0])  # symmetric


def test_graph_distances_can_be_limited_and_reduced_to_the_nearest_source(
    square_mesh: pv.UnstructuredGrid,
) -> None:
    points, triangles = _vertex_coordinates_and_triangles(square_mesh)
    graph = assemble_edge_length_graph(points, triangles)
    sources = np.array([0, points.shape[0] - 1])

    nearest = compute_graph_distances(graph, sources, min_over_sources=True)
    limited = compute_graph_distances(graph, sources, max_distance=0.3)

    assert nearest.shape == (points.shape[0],)
    np.testing.assert_allclose(nearest, compute_graph_distances(graph, sources).min(axis=0))
    assert np.all(np.isinf(limited[0][limited[0] > 0.3]))
    assert np.all(limited[0][np.isfinite(limited[0])] <= 0.3)


def test_the_centroid_graph_connects_a_centroid_to_its_vertices_and_its_neighbors(
    square_mesh: pv.UnstructuredGrid,
) -> None:
    points, triangles = _vertex_coordinates_and_triangles(square_mesh)
    num_vertices, num_simplices = points.shape[0], triangles.shape[0]
    centroids = points[triangles].mean(axis=1)

    graph = assemble_centroid_edge_length_graph(points, triangles)

    assert graph.shape == (num_vertices + num_simplices,) * 2
    assert abs(graph - graph.T).max() == 0.0
    for simplex in (0, num_simplices - 1):
        node = num_vertices + simplex
        for vertex in triangles[simplex]:
            assert graph[node, vertex] == pytest.approx(
                np.linalg.norm(centroids[simplex] - points[vertex])
            )
    # No path is shorter than the straight line between two centroids
    distances = compute_graph_distances(graph, np.array([num_vertices]))[0, num_vertices:]
    assert np.all(distances >= np.linalg.norm(centroids - centroids[0], axis=1) - 1e-12)
    assert np.all(np.isfinite(distances))

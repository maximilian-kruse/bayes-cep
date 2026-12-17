r"""Preprocessing of tagged triangular surface meshes: decimation, smoothing, tag/fiber transfer.

Decimation and smoothing do not keep cell data, so the tags (`anatomical_tags`, one integer per
cell) and the fiber vectors (`fibers`, one vector per cell) are re-derived on the coarse mesh from
the fine one. The tag transfer leaves small defects at the tag boundaries; the second part of the
module removes them so that every tagged region has one simple boundary loop.

Functions:
    convert_unstructured_to_polydata: Triangular `UnstructuredGrid` to `PolyData`, data kept.
    preprocess_tagged_mesh: Decimate, smooth and rescale a tagged mesh, transferring tags and
        fibers.
    remove_tag_defects: Dangling fragments, single-cell spikes on tag and body boundaries and
        mesh-wide single-neighbor cells.

The cell data of all functions is named by the module constants `TAG_ARRAY_NAME` and
`FIBER_ARRAY_NAME`; the value `UNTAGGED_VALUE` marks the untagged body.
"""

from collections.abc import Sequence
from numbers import Real

import fast_simplification
import numpy as np
import pyvista as pv
import trimesh

TAG_ARRAY_NAME = "anatomical_tags"
FIBER_ARRAY_NAME = "fibers"
UNTAGGED_VALUE = 0


# ==================================================================================================
def convert_unstructured_to_polydata(mesh: pv.UnstructuredGrid) -> pv.PolyData:
    """Convert a triangular `UnstructuredGrid` into a `PolyData` surface mesh.

    Args:
        mesh (pv.UnstructuredGrid): Grid whose cells are all triangles.

    Raises:
        ValueError: If the grid contains non-triangular cells.

    Returns:
        pv.PolyData: Same points and cells, with all point and cell data carried over.
    """
    if not np.all(mesh.celltypes == pv.CellType.TRIANGLE):
        raise ValueError("Only triangular meshes are supported.")
    polydata_mesh = pv.PolyData.from_regular_faces(mesh.points, mesh.cells.reshape(-1, 4)[:, 1:])
    for name in mesh.point_data:
        polydata_mesh.point_data[name] = mesh.point_data[name]
    for name in mesh.cell_data:
        polydata_mesh.cell_data[name] = mesh.cell_data[name]
    return polydata_mesh


# --------------------------------------------------------------------------------------------------
def preprocess_tagged_mesh(
    mesh: pv.PolyData,
    tag_values: Sequence[int],
    decimation_factor: Real,
    num_smoothing_iterations: int,
    extraction_threshold: Real,
    dimension_scaling_factor: Real,
) -> pv.PolyData:
    r"""Decimate and smooth a tagged mesh, carrying its tags and fibers onto the result.

    Each tag region is re-derived on the coarse mesh: the fine mesh's indicator of the tag (the tag
    value inside the region, zero elsewhere) is converted to point data, interpolated onto the
    coarse mesh by the closest point, and the coarse cells with at least one vertex at or above
    `extraction_threshold` times the tag value are assigned to the tag. Treating the tags one by
    one keeps one region from bleeding into another at a shared boundary. The fibers are
    interpolated the same way and then projected onto each coarse cell's tangent plane
    (interpolation alone does not keep them tangent to the changed geometry) and normalized, so
    $\lVert f \rVert_2 = 1$ per cell. The tag defects the transfer leaves are removed with
    [`remove_tag_defects`][bayes_cep.preprocessing.mesh_preprocessing.remove_tag_defects].

    Args:
        mesh (pv.PolyData): Fine triangular surface mesh with the integer cell data
            `anatomical_tags` and the cell data `fibers` of shape `(num_cells, 3)`. Not modified.
        tag_values (Sequence[int]): Tag values to transfer. The value `UNTAGGED_VALUE` (the
            untagged body) is skipped; every other one must be positive.
        decimation_factor (Real): Fraction of cells removed by decimation, in `[0, 1)`.
        num_smoothing_iterations (int): Laplacian smoothing iterations on the decimated mesh.
        extraction_threshold (Real): Fraction of a tag's value above which an interpolated cell
            belongs to the tag, in `(0, 1]`.
        dimension_scaling_factor (Real): Factor multiplied onto the coordinates, e.g. `1e-3` to
            convert millimeters to meters.

    Raises:
        ValueError: If an argument is out of range or the cell data is missing or has a wrong
            shape.

    Returns:
        pv.PolyData: The coarse, smoothed and rescaled mesh with the cell data `anatomical_tags`
            (integer) and `fibers` (unit tangent vectors, shape `(num_cells, 3)`).
    """
    if not 0 <= decimation_factor < 1:
        raise ValueError(f"decimation_factor must be in [0, 1), got {decimation_factor}.")
    if not 0 < extraction_threshold <= 1:
        raise ValueError(f"extraction_threshold must be in (0, 1], got {extraction_threshold}.")
    if num_smoothing_iterations < 0:
        raise ValueError(
            f"num_smoothing_iterations must be non-negative, got {num_smoothing_iterations}."
        )
    transferred_tag_values = [tag for tag in tag_values if tag != UNTAGGED_VALUE]
    if any(tag < 0 for tag in transferred_tag_values):
        raise ValueError(f"Tag values must not be negative, got {list(tag_values)}.")
    for name in (TAG_ARRAY_NAME, FIBER_ARRAY_NAME):
        if name not in mesh.cell_data:
            raise ValueError(f"The mesh has no cell data '{name}'.")
    if mesh.cell_data[FIBER_ARRAY_NAME].shape != (mesh.n_cells, 3):
        raise ValueError(
            f"'{FIBER_ARRAY_NAME}' must have shape {(mesh.n_cells, 3)}, "
            f"got {mesh.cell_data[FIBER_ARRAY_NAME].shape}."
        )

    fine_tags = np.asarray(mesh.cell_data[TAG_ARRAY_NAME])
    coarse_mesh = fast_simplification.simplify_mesh(mesh, target_reduction=decimation_factor)
    coarse_mesh = coarse_mesh.smooth(n_iter=num_smoothing_iterations, relaxation_factor=0.1)

    indicator_mesh = mesh.copy()
    coarse_tags = np.full(coarse_mesh.n_cells, UNTAGGED_VALUE, dtype=fine_tags.dtype)
    for tag_value in transferred_tag_values:
        indicator_mesh.cell_data[TAG_ARRAY_NAME] = np.where(
            fine_tags == tag_value, tag_value, UNTAGGED_VALUE
        )
        interpolated_mesh = coarse_mesh.interpolate(
            indicator_mesh.cell_data_to_point_data(), strategy="closest_point"
        )
        vertex_in_tag = interpolated_mesh.point_data[TAG_ARRAY_NAME] >= (
            extraction_threshold * tag_value
        )
        coarse_tags[np.any(vertex_in_tag[coarse_mesh.regular_faces], axis=1)] = tag_value
    coarse_mesh.cell_data[TAG_ARRAY_NAME] = coarse_tags

    interpolated_fibers = (
        coarse_mesh.interpolate(mesh.cell_data_to_point_data(), strategy="closest_point")
        .point_data_to_cell_data()
        .cell_data[FIBER_ARRAY_NAME]
    )
    tangent_fibers = _project_onto_tangent_planes(interpolated_fibers, coarse_mesh)
    coarse_mesh.cell_data[FIBER_ARRAY_NAME] = tangent_fibers / np.linalg.norm(
        tangent_fibers, axis=1, keepdims=True
    )
    coarse_mesh.points = coarse_mesh.points * dimension_scaling_factor

    return remove_tag_defects(coarse_mesh)


# ==================================================================================================
def remove_tag_defects(mesh: pv.PolyData) -> pv.PolyData:
    """Remove the small tag-boundary artifacts the tag transfer leaves behind.

    Each stage removes a defect that the detection of the next would misread as a feature. The
    order is therefore fixed:

    1. Dangling fragments: a tag keeps only its largest connected component, since a disconnected
       fleck would otherwise look like a valid second region.
    2. Spikes of a tag: tagged cells joined to their tag by one edge only.
    3. Spikes of the untagged body: untagged cells joined to the body by one edge only, which are
       given the tag surrounding them.
    4. Single-neighbor cells anywhere on the mesh, whatever their tag, which are deleted.

    The stages 2 and 3 repeat to a fixed point, since removing one spike can expose the next.

    Args:
        mesh (pv.PolyData): Triangular surface mesh with the integer cell data `anatomical_tags`.
            Not modified.

    Returns:
        pv.PolyData: The cleaned mesh. The last stage removes cells (and the points only they
            use), so cell indices are not preserved.
    """
    tags = np.asarray(mesh.cell_data[TAG_ARRAY_NAME]).copy()
    tags = _keep_largest_component_per_tag(mesh, tags)
    tags = _untag_tag_spikes(mesh, tags)
    tags = _tag_body_spikes(mesh, tags)

    tagged_mesh = mesh.copy()
    tagged_mesh.cell_data[TAG_ARRAY_NAME] = tags
    neighbor_counts = _count_neighbors_per_triangle(tagged_mesh.regular_faces, mesh.points)
    kept_cells = np.flatnonzero(neighbor_counts > 1)
    cleaned_mesh = convert_unstructured_to_polydata(tagged_mesh.extract_cells(kept_cells))
    return cleaned_mesh.remove_unused_points()


# --------------------------------------------------------------------------------------------------
def _keep_largest_component_per_tag(mesh: pv.PolyData, tags: np.ndarray) -> np.ndarray:
    """Untag every cell outside the largest edge-connected component of its tag.

    The holes the reassignment left in the main body are closed by `trimesh`'s hole filling, so its
    boundary loop stays simple. The filled triangles are mapped back onto the cells of `mesh`.

    Args:
        mesh (pv.PolyData): Triangular surface mesh.
        tags (np.ndarray): Tag per cell, shape `(num_cells,)`.

    Returns:
        np.ndarray: New tags, shape `(num_cells,)`; the input is not modified.
    """
    faces = mesh.regular_faces
    new_tags = np.full_like(tags, UNTAGGED_VALUE)
    for tag_value in np.unique(tags[tags != UNTAGGED_VALUE]):
        tag_mesh = trimesh.Trimesh(vertices=mesh.points, faces=faces[tags == tag_value])
        components = tag_mesh.split(only_watertight=False)
        main_body = components[np.argmax([component.faces.shape[0] for component in components])]
        main_body.fill_holes()
        containing_cells = mesh.find_containing_cell(main_body.triangles_center)
        new_tags[containing_cells[containing_cells >= 0]] = tag_value
    return new_tags


# --------------------------------------------------------------------------------------------------
def _untag_tag_spikes(mesh: pv.PolyData, tags: np.ndarray) -> np.ndarray:
    """Untag cells that share an edge with only one other cell of their own tag, to a fixed point.

    Args:
        mesh (pv.PolyData): Triangular surface mesh.
        tags (np.ndarray): Tag per cell, shape `(num_cells,)`.

    Returns:
        np.ndarray: New tags, shape `(num_cells,)`; the input is not modified.
    """
    faces = mesh.regular_faces
    tags = tags.copy()
    num_untagged_cells = 1
    while num_untagged_cells > 0:
        num_untagged_cells = 0
        for tag_value in np.unique(tags[tags != UNTAGGED_VALUE]):
            tag_cells = np.flatnonzero(tags == tag_value)
            neighbor_counts = _count_neighbors_per_triangle(faces[tag_cells], mesh.points)
            spike_cells = tag_cells[neighbor_counts == 1]
            tags[spike_cells] = UNTAGGED_VALUE
            num_untagged_cells += spike_cells.shape[0]
    return tags


# --------------------------------------------------------------------------------------------------
def _tag_body_spikes(mesh: pv.PolyData, tags: np.ndarray) -> np.ndarray:
    """Give untagged cells joined to the body by one edge the surrounding tag, to a fixed point.

    Args:
        mesh (pv.PolyData): Triangular surface mesh.
        tags (np.ndarray): Tag per cell, shape `(num_cells,)`.

    Returns:
        np.ndarray: New tags, shape `(num_cells,)`; the input is not modified.
    """
    faces = mesh.regular_faces
    tags = tags.copy()
    num_tagged_cells = 1
    while num_tagged_cells > 0:
        body_cells = np.flatnonzero(tags == UNTAGGED_VALUE)
        neighbor_counts = _count_neighbors_per_triangle(faces[body_cells], mesh.points)
        spike_cells = body_cells[neighbor_counts == 1]
        tags[spike_cells] = _find_differing_neighbor_tags(mesh, tags, spike_cells)
        num_tagged_cells = spike_cells.shape[0]
    return tags


# --------------------------------------------------------------------------------------------------
def _find_differing_neighbor_tags(
    mesh: pv.PolyData, tags: np.ndarray, cell_indices: np.ndarray
) -> np.ndarray:
    """For each cell, the tag of its first neighbor whose tag differs from its own.

    A body spike has exactly one other tag around it, so the first differing neighbor is the
    right one.

    Args:
        mesh (pv.PolyData): Triangular surface mesh.
        tags (np.ndarray): Tag per cell, shape `(num_cells,)`.
        cell_indices (np.ndarray): The cells to look up, shape `(num_spikes,)`.

    Raises:
        ValueError: If a cell has no neighbor with a different tag.

    Returns:
        np.ndarray: Tag per requested cell, shape `(num_spikes,)`.
    """
    differing_tags = np.empty(cell_indices.shape[0], dtype=tags.dtype)
    for position, cell_index in enumerate(cell_indices):
        neighbor_tags = tags[mesh.cell_neighbors(cell_index)]
        candidate_tags = neighbor_tags[neighbor_tags != tags[cell_index]]
        if candidate_tags.size == 0:
            raise ValueError(f"Cell {cell_index} has no neighbor with a different tag.")
        differing_tags[position] = candidate_tags[0]
    return differing_tags


# --------------------------------------------------------------------------------------------------
def _count_neighbors_per_triangle(
    connectivity: np.ndarray[tuple[int, int], np.dtype[np.integer]],
    points: np.ndarray[tuple[int, int], np.dtype[np.floating]],
) -> np.ndarray[tuple[int], np.dtype[np.integer]]:
    """Count the triangles sharing an edge with each triangle.

    Args:
        connectivity (np.ndarray): Triangle vertex indices, shape `(num_triangles, 3)`.
        points (np.ndarray): Vertex coordinates, shape `(num_points, 3)`.

    Returns:
        np.ndarray: Neighbor count per triangle, shape `(num_triangles,)`.
    """
    adjacency = trimesh.Trimesh(vertices=points, faces=connectivity).face_adjacency
    return np.bincount(adjacency.ravel(), minlength=connectivity.shape[0])


# --------------------------------------------------------------------------------------------------
def _project_onto_tangent_planes(
    vectors: np.ndarray[tuple[int, int], np.dtype[np.floating]], mesh: pv.PolyData
) -> np.ndarray[tuple[int, int], np.dtype[np.floating]]:
    """Remove the normal component of each cell's vector, keeping its tangent direction.

    Args:
        vectors (np.ndarray): One vector per cell, shape `(num_cells, 3)`.
        mesh (pv.PolyData): Mesh whose cell normals define the tangent planes.

    Returns:
        np.ndarray: Projected vectors, shape `(num_cells, 3)`, not normalized.
    """
    normals = mesh.cell_normals
    return vectors - np.einsum("ij,ij->i", vectors, normals)[:, None] * normals

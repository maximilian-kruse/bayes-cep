"""Repair of the tags of a tagged triangular surface mesh.

A tagged mesh is a `pv.PolyData` with one integer tag per cell, the cell data `TAG_ARRAY_NAME`; the
value `UNTAGGED_VALUE` marks the untagged body. Tags derived from a coarser or noisier source have
small defects at the tag boundaries; the repair removes them so that every tagged region has one
simple boundary loop.

Functions:
    convert_unstructured_to_polydata: Triangular `UnstructuredGrid` to `PolyData`, data kept.
    remove_tag_defects: Dangling fragments, single-cell spikes on tag and body boundaries and
        mesh-wide single-neighbor cells.
"""

import numpy as np
import pyvista as pv
import trimesh
from scipy.spatial import cKDTree

TAG_ARRAY_NAME = "anatomical_tags"
UNTAGGED_VALUE = 0
# Index arrays `extract_cells` adds to the mesh it extracts, not part of the data.
ORIGINAL_ID_ARRAY_NAMES = ("vtkOriginalCellIds", "vtkOriginalPointIds")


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


# ==================================================================================================
def remove_tag_defects(mesh: pv.PolyData, body_tag: int = UNTAGGED_VALUE) -> pv.PolyData:
    """Remove the small tag-boundary artifacts the tag transfer leaves behind.

    The repair distinguishes the tagged regions from the body that surrounds them: dangling
    fragments and spikes of a region become body, spikes of the body take the tag around them. In
    the data the body has the tag `body_tag`. It is treated as the untagged remainder, not as one
    more region; otherwise its own fragments would be left behind with a tag that belongs to no
    region.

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
        body_tag (int): Tag of the body. Defaults to `UNTAGGED_VALUE`, for a mesh whose body has
            no tag. Another value must not be combined with cells of the tag `UNTAGGED_VALUE`.

    Raises:
        ValueError: If `body_tag` is not `UNTAGGED_VALUE` and the mesh has cells tagged
            `UNTAGGED_VALUE`.

    Returns:
        pv.PolyData: The cleaned mesh with the cell data of `mesh` (the tags changed). The last
            stage removes cells (and the points only they use), so cell indices are not
            preserved.
    """
    tags = np.asarray(mesh.cell_data[TAG_ARRAY_NAME]).copy()
    if body_tag != UNTAGGED_VALUE:
        if np.any(tags == UNTAGGED_VALUE):
            raise ValueError(
                f"The mesh has cells with the tag {UNTAGGED_VALUE}, which is used for the body "
                f"internally while the body tag is {body_tag}."
            )
        tags[tags == body_tag] = UNTAGGED_VALUE
    tags = _keep_largest_component_per_tag(mesh, tags)
    tags = _untag_tag_spikes(mesh, tags)
    tags = _tag_body_spikes(mesh, tags)
    tags[tags == UNTAGGED_VALUE] = body_tag

    tagged_mesh = mesh.copy()
    tagged_mesh.cell_data[TAG_ARRAY_NAME] = tags
    neighbor_counts = _count_neighbors_per_triangle(tagged_mesh.regular_faces, mesh.points)
    kept_cells = np.flatnonzero(neighbor_counts > 1)
    cleaned_mesh = convert_unstructured_to_polydata(tagged_mesh.extract_cells(kept_cells))
    for bookkeeping_array in ORIGINAL_ID_ARRAY_NAMES:
        cleaned_mesh.cell_data.pop(bookkeeping_array, None)
        cleaned_mesh.point_data.pop(bookkeeping_array, None)
    return cleaned_mesh.remove_unused_points()


# --------------------------------------------------------------------------------------------------
def _keep_largest_component_per_tag(mesh: pv.PolyData, tags: np.ndarray) -> np.ndarray:
    """Untag every cell outside the largest edge-connected component of its tag.

    The holes the reassignment left in the main body are closed by `trimesh`'s hole filling (it
    closes holes of three and four edges), so its boundary loop stays simple. The cells of the main
    body are known by their index; a filled triangle is mapped to the cell of `mesh` with the same
    vertices, or, if there is none (a quad hole is closed by a new diagonal), to the cell with the
    nearest centroid. No point location is used: it is not exact on the plane of a cell.

    Args:
        mesh (pv.PolyData): Triangular surface mesh.
        tags (np.ndarray): Tag per cell, shape `(num_cells,)`.

    Returns:
        np.ndarray: New tags, shape `(num_cells,)`; the input is not modified.
    """
    faces = mesh.regular_faces
    cell_of_vertex_triple = {
        tuple(sorted(triangle)): cell_index for cell_index, triangle in enumerate(faces.tolist())
    }
    nearest_centroid_tree = cKDTree(mesh.cell_centers().points)
    new_tags = np.full_like(tags, UNTAGGED_VALUE)
    for tag_value in np.unique(tags[tags != UNTAGGED_VALUE]):
        tag_cells = np.flatnonzero(tags == tag_value)
        # `process=False` keeps the faces in the order of `tag_cells`.
        tag_mesh = trimesh.Trimesh(vertices=mesh.points, faces=faces[tag_cells], process=False)
        components = trimesh.graph.connected_components(
            tag_mesh.face_adjacency, nodes=np.arange(tag_cells.shape[0])
        )
        main_body_faces = max(components, key=len)
        new_tags[tag_cells[main_body_faces]] = tag_value

        main_body = trimesh.Trimesh(
            vertices=mesh.points, faces=faces[tag_cells[main_body_faces]], process=False
        )
        num_main_body_faces = main_body.faces.shape[0]
        main_body.fill_holes()
        for filled_triangle in main_body.faces[num_main_body_faces:]:
            filled_cell = cell_of_vertex_triple.get(tuple(sorted(filled_triangle.tolist())))
            if filled_cell is None:
                _, filled_cell = nearest_centroid_tree.query(
                    mesh.points[filled_triangle].mean(axis=0)
                )
            new_tags[filled_cell] = tag_value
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

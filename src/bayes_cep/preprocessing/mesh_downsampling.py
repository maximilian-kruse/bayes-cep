"""Downsampling of a tagged triangular surface mesh with a fiber field: decimation, smoothing and
rescaling, with the tags and fibers transferred from the fine mesh.

Decimation and smoothing do not keep cell data, so the tags and fibers are re-derived on the coarse
mesh from the fine one. Both transfers use the same correspondence: every fine cell belongs to the
coarse cell with the nearest centroid. The tag of a coarse cell is the tag of the largest area of
its fine cells (majority vote); its fiber is the principal direction of the structure tensor of
their fibers. The vote leaves small defects at the tag boundaries, which
[`remove_tag_defects`][bayes_cep.preprocessing.tag_repair.remove_tag_defects] removes afterwards.

Functions:
    downsample_tagged_mesh: Decimate, smooth and rescale a mesh, transferring tags and fibers.
"""

from dataclasses import dataclass
from numbers import Real

import fast_simplification
import numpy as np
import pyvista as pv
from scipy.spatial import cKDTree

from bayes_cep.preprocessing.tag_repair import TAG_ARRAY_NAME

FIBER_ARRAY_NAME = "fibers"

# Trace of the projected structure tensor below which no fiber is assigned to a coarse cell (the
# trace is the area-weighted squared tangent length of the unit fibers, so of order the cell area).
FIBER_TENSOR_TOLERANCE = 1e-12


# ==================================================================================================
@dataclass(frozen=True)
class _CellCorrespondence:
    """Which coarse cell every fine cell belongs to, and which fine cell is nearest to each coarse
    cell.

    Attributes:
        owning_coarse_cell (np.ndarray): Coarse cell with the nearest centroid, per fine cell,
            shape `(num_fine_cells,)`.
        nearest_fine_cell (np.ndarray): Fine cell with the nearest centroid, per coarse cell,
            shape `(num_coarse_cells,)`.
        fine_areas (np.ndarray): Area of every fine cell, shape `(num_fine_cells,)`.
    """

    owning_coarse_cell: np.ndarray[tuple[int], np.dtype[np.int64]]
    nearest_fine_cell: np.ndarray[tuple[int], np.dtype[np.int64]]
    fine_areas: np.ndarray[tuple[int], np.dtype[np.float64]]

    # ----------------------------------------------------------------------------------------------
    @classmethod
    def build(cls, fine_mesh: pv.PolyData, coarse_mesh: pv.PolyData) -> _CellCorrespondence:
        """Find the correspondence of two meshes in the same coordinates."""
        fine_centroids = fine_mesh.cell_centers().points
        coarse_centroids = coarse_mesh.cell_centers().points
        _, owning_coarse_cell = cKDTree(coarse_centroids).query(fine_centroids)
        _, nearest_fine_cell = cKDTree(fine_centroids).query(coarse_centroids)
        fine_areas = fine_mesh.compute_cell_sizes(length=False, volume=False).cell_data["Area"]
        return cls(owning_coarse_cell, nearest_fine_cell, np.asarray(fine_areas))


# ==================================================================================================
def downsample_tagged_mesh(
    mesh: pv.PolyData,
    decimation_factor: Real,
    num_smoothing_iterations: int,
    dimension_scaling_factor: Real,
) -> pv.PolyData:
    r"""Decimate, smooth and rescale a tagged mesh, carrying its tags and fibers onto the result.

    The tags are transferred by a majority vote, area-weighted, of the fine cells of each coarse
    cell (see `_transfer_tags`). Unlike a threshold on an interpolated indicator this does not grow
    the tagged regions at their boundaries. The fibers are axial, so they are not interpolated: the
    principal direction of the structure tensor of the fine cells of each coarse cell, in its
    tangent plane, is taken (see `_transfer_fibers`), so $\lVert f \rVert_2 = 1$ per cell and the
    sign flips of the field do not cancel. The result still has the small defects of a vote at the
    tag boundaries; remove them with
    [`remove_tag_defects`][bayes_cep.preprocessing.tag_repair.remove_tag_defects].

    Args:
        mesh (pv.PolyData): Fine triangular surface mesh with the integer cell data
            `anatomical_tags` and the cell data `fibers` of shape `(num_cells, 3)`. Not modified.
        decimation_factor (Real): Fraction of cells removed by decimation, in `[0, 1)`.
        num_smoothing_iterations (int): Laplacian smoothing iterations on the decimated mesh.
        dimension_scaling_factor (Real): Factor multiplied onto the coordinates, e.g. `1e-3` to
            convert millimeters to meters.

    Raises:
        ValueError: If an argument is out of range or the cell data is missing or has a wrong
            shape.

    Returns:
        pv.PolyData: The coarse, smoothed and rescaled mesh with the cell data `anatomical_tags`
            (same dtype as the fine ones) and `fibers` (unit tangent vectors, shape
            `(num_cells, 3)`).
    """
    if not 0 <= decimation_factor < 1:
        raise ValueError(f"decimation_factor must be in [0, 1), got {decimation_factor}.")
    if num_smoothing_iterations < 0:
        raise ValueError(
            f"num_smoothing_iterations must be non-negative, got {num_smoothing_iterations}."
        )
    for name in (TAG_ARRAY_NAME, FIBER_ARRAY_NAME):
        if name not in mesh.cell_data:
            raise ValueError(f"The mesh has no cell data '{name}'.")
    if mesh.cell_data[FIBER_ARRAY_NAME].shape != (mesh.n_cells, 3):
        raise ValueError(
            f"'{FIBER_ARRAY_NAME}' must have shape {(mesh.n_cells, 3)}, "
            f"got {mesh.cell_data[FIBER_ARRAY_NAME].shape}."
        )

    coarse_mesh = fast_simplification.simplify_mesh(mesh, target_reduction=decimation_factor)
    coarse_mesh = coarse_mesh.smooth(n_iter=num_smoothing_iterations, relaxation_factor=0.1)
    correspondence = _CellCorrespondence.build(mesh, coarse_mesh)
    coarse_mesh.cell_data[TAG_ARRAY_NAME] = _transfer_tags(
        mesh, coarse_mesh.n_cells, correspondence
    )
    coarse_mesh.cell_data[FIBER_ARRAY_NAME] = _transfer_fibers(mesh, coarse_mesh, correspondence)
    coarse_mesh.points = coarse_mesh.points * dimension_scaling_factor
    return coarse_mesh


# ==================================================================================================
def _transfer_tags(
    fine_mesh: pv.PolyData, num_coarse_cells: int, correspondence: _CellCorrespondence
) -> np.ndarray[tuple[int], np.dtype[np.integer]]:
    """Transfer the tags by the area-weighted majority vote of the fine cells of a coarse cell.

    A coarse cell without fine cells takes the tag of the nearest fine cell. Ties go to the
    smaller tag value.
    """
    fine_tags = np.asarray(fine_mesh.cell_data[TAG_ARRAY_NAME])
    tag_values = np.unique(fine_tags)
    votes = np.stack(
        [
            np.bincount(
                correspondence.owning_coarse_cell,
                weights=correspondence.fine_areas * (fine_tags == tag_value),
                minlength=num_coarse_cells,
            )
            for tag_value in tag_values
        ],
        axis=1,
    )
    coarse_tags = tag_values[np.argmax(votes, axis=1)]
    without_fine_cells = votes.sum(axis=1) == 0.0
    coarse_tags[without_fine_cells] = fine_tags[
        correspondence.nearest_fine_cell[without_fine_cells]
    ]
    return coarse_tags


# ==================================================================================================
def _transfer_fibers(
    fine_mesh: pv.PolyData, coarse_mesh: pv.PolyData, correspondence: _CellCorrespondence
) -> np.ndarray[tuple[int, int], np.dtype[np.float64]]:
    r"""Transfer the fibers of the fine cells to the coarse cells by the structure tensor.

    A fiber is axial, $f \sim -f$, so averaging the vectors cancels where the sign of the field
    flips. The tensor $T = \sum_i a_i f_i f_i^T$ (area $a_i$, unit fibers $f_i$) of the fine cells
    of a coarse cell does not depend on the signs, and is projected onto the tangent plane of the
    coarse cell, $P T P$ with $P = I - n n^T$. The coarse fiber is its principal eigenvector, which
    is tangent, has unit length, and is the tangent direction most aligned with the fibers of the
    fine cells. Its sign is that of the fiber of the fine cell nearest to the coarse cell.

    A coarse cell without fine cells, or whose fine fibers are all normal to it, takes the
    (projected) fiber of the nearest fine cell instead.

    Args:
        fine_mesh (pv.PolyData): Fine mesh with the cell data `fibers`, shape `(num_cells, 3)`.
        coarse_mesh (pv.PolyData): Coarse mesh in the coordinates of the fine mesh.
        correspondence (_CellCorrespondence): Of the two meshes.

    Returns:
        np.ndarray: Unit tangent fibers of the coarse cells, shape `(num_coarse_cells, 3)`.
    """
    fine_fibers = np.asarray(fine_mesh.cell_data[FIBER_ARRAY_NAME], dtype=np.float64)
    fine_fibers = fine_fibers / np.linalg.norm(fine_fibers, axis=1, keepdims=True)

    structure_tensors = np.zeros((coarse_mesh.n_cells, 3, 3))
    np.add.at(
        structure_tensors,
        correspondence.owning_coarse_cell,
        correspondence.fine_areas[:, None, None]
        * fine_fibers[:, :, None]
        * fine_fibers[:, None, :],
    )
    normals = coarse_mesh.cell_normals
    tangent_projectors = np.eye(3) - normals[:, :, None] * normals[:, None, :]
    tangent_tensors = tangent_projectors @ structure_tensors @ tangent_projectors
    _, eigenvectors = np.linalg.eigh(tangent_tensors)
    fibers = eigenvectors[:, :, -1]

    nearest_fibers = fine_fibers[correspondence.nearest_fine_cell]
    nearest_tangent_fibers = (
        nearest_fibers - np.einsum("ij,ij->i", nearest_fibers, normals)[:, None] * normals
    )
    undetermined = np.trace(tangent_tensors, axis1=1, axis2=2) < FIBER_TENSOR_TOLERANCE
    fibers[undetermined] = nearest_tangent_fibers[undetermined]
    fibers = fibers / np.linalg.norm(fibers, axis=1, keepdims=True)
    return np.where(np.einsum("ij,ij->i", fibers, nearest_fibers)[:, None] < 0.0, -fibers, fibers)

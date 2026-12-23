"""Fields on a triangular surface mesh, shown in an interactive window or written to an image file.

Panels (`FieldPanel`) are shown side by side by `plot_fields`. Without a path the panels open in an
interactive window (a widget in a notebook); with a path they are rendered off-screen and written
to a file, whose format follows the suffix: `.pdf`, `.svg`, `.eps` and `.ps` are written as vector
graphics (`VECTOR_SUFFIXES`, for publications), any other suffix (`.png`) as a raster image.

Classes:
    FieldPanel: One field on one mesh, with its title and color settings.

Functions:
    build_axial_angle_panel: Panel of a per-vertex axial angle field with a cyclic color map.
    plot_fields: Show or save several panels side by side.
"""

from dataclasses import dataclass
from pathlib import Path

import matplotlib
import numpy as np
import pyvista as pv
from numpy.typing import NDArray

from bayes_cep.statistics.axial_statistics import wrap_axial_angles

WINDOW_SIZE = (1000, 800)
MAX_LINKED_SIZE_RATIO = 4.0  # larger size differences: panels get their own camera
INTERACTIVE_WINDOW_SCALE = 0.65  # of `WINDOW_SIZE`, per panel; files keep the full size
VECTOR_SUFFIXES = (".pdf", ".svg", ".eps", ".ps")
TITLE_FONT_SIZE = 10
MARKER_POINT_SIZE = 18
ANGLE_NAME = "Angle [rad]"
ANGLE_RANGE = (-np.pi / 2, np.pi / 2)


# ==================================================================================================
@dataclass(frozen=True)
class FieldPanel:
    """One field on one mesh.

    Attributes:
        mesh (pv.DataSet): Surface mesh; not modified.
        values (np.ndarray): The field, one value per vertex or one per cell, shape
            `(num_vertices,)` or `(num_cells,)`.
        title (str): Text in the corner of the panel.
        name (str): Name of the field, shown at the color bar.
        cmap (str): Matplotlib color map name.
        clim (tuple[float, float] | None): Color range. Defaults to the range of the values.
        num_colors (int | None): Quantize the color map to this many bands, so that contours of
            the field show as band edges. Defaults to a continuous color map.
        marker_points (np.ndarray | None): Points to mark in the panel, e.g. an initial site, shape
            `(num_points, 3)`; drawn as red spheres of `MARKER_POINT_SIZE` pixels.
        cyclic (bool): The field is periodic over `clim` (an angle). The colors are then computed
            at the vertices and interpolated as colors; interpolating the values would sweep
            through the whole color map across every cell where the field wraps around.
    """

    mesh: pv.DataSet
    values: NDArray[np.float64]
    title: str
    name: str = "Value"
    cmap: str = "viridis"
    clim: tuple[float, float] | None = None
    num_colors: int | None = None
    marker_points: NDArray[np.float64] | None = None
    cyclic: bool = False

    def __post_init__(self) -> None:
        """Validate that the values fit the mesh."""
        if self.num_colors is not None and self.num_colors < 2:
            raise ValueError(f"Got num_colors = {self.num_colors}, needs at least 2.")
        if self.marker_points is not None and (
            self.marker_points.ndim != 2 or self.marker_points.shape[1] != 3
        ):
            raise ValueError(
                f"Got marker points of shape {self.marker_points.shape}, needs (n, 3)."
            )
        if self.cyclic and self.clim is None:
            raise ValueError("A cyclic field needs its period as `clim`.")
        if self.values.shape not in ((self.mesh.n_points,), (self.mesh.n_cells,)):
            raise ValueError(
                f"Got {self.values.shape} values for a mesh with {self.mesh.n_points} vertices "
                f"and {self.mesh.n_cells} cells."
            )


def build_axial_angle_panel(
    mesh: pv.DataSet,
    angles: NDArray[np.float64],
    title: str,
) -> FieldPanel:
    r"""Build the panel of a per-vertex or per-simplex axial angle field.

    The angles are wrapped onto $(-\pi/2, \pi/2]$ and shown with the cyclic color map of that
    range, so that the same color is the same orientation in every panel.

    Args:
        mesh (pv.DataSet): Surface mesh.
        angles (np.ndarray): Angles in radians, shape `(num_vertices,)` or `(num_simplices,)`.
        title (str): Text in the corner of the panel.

    Returns:
        FieldPanel: The panel.
    """
    return FieldPanel(
        mesh,
        wrap_axial_angles(angles),
        title,
        ANGLE_NAME,
        cmap="hsv",
        clim=ANGLE_RANGE,
        cyclic=True,
    )


def _have_similar_extents(meshes: list[pv.DataSet]) -> bool:
    """Whether the meshes are of similar size, so that one camera shows all of them.

    Meshes in different units (a mesh and its rescaled copy) would be far too small or large in
    the camera of another one; their panels keep a camera of their own.

    Args:
        meshes (list[pv.DataSet]): The meshes of the panels.

    Returns:
        bool: `True` if the bounding box diagonals differ by at most `MAX_LINKED_SIZE_RATIO`.
    """
    diagonals = [mesh.length for mesh in meshes]
    return max(diagonals) <= MAX_LINKED_SIZE_RATIO * min(diagonals)


def plot_fields(panels: list[FieldPanel], path: Path | None = None) -> None:
    """Plot the panels side by side, with one camera if their meshes are of similar size.

    Args:
        panels (list[FieldPanel]): The panels, left to right; at least one.
        path (Path | None): Output file; see the module docstring for the formats. Without a path
            the panels are shown in an interactive window (rotate, zoom and pan with the mouse),
            in a notebook after `pv.set_jupyter_backend("trame")` as an interactive widget, at
            `INTERACTIVE_WINDOW_SCALE` of the size of the images.

    Raises:
        ValueError: If there are no panels.
    """
    if not panels:
        raise ValueError("At least one panel is needed.")
    scale = 1.0 if path is not None else INTERACTIVE_WINDOW_SCALE
    plotter = pv.Plotter(
        off_screen=path is not None,
        shape=(1, len(panels)),
        window_size=[int(scale * len(panels) * WINDOW_SIZE[0]), int(scale * WINDOW_SIZE[1])],
        border=False,
    )
    for column, panel in enumerate(panels):
        mesh = panel.mesh.copy()
        if panel.values.shape[0] == mesh.n_points:
            mesh.point_data[panel.name] = panel.values
        else:
            mesh.cell_data[panel.name] = panel.values
        plotter.subplot(0, column)
        if panel.cyclic:
            # The color map is periodic, so equal colors at the two ends of the range blend
            # seamlessly; only the colors, not the values, are interpolated over a cell.
            low, high = panel.clim
            colors = matplotlib.colormaps[panel.cmap](((panel.values - low) / (high - low)) % 1.0)
            plotter.add_mesh(mesh, scalars=colors[:, :3], rgb=True)
            # The colors above carry no scale: an invisible two-point mesh with the same color
            # map and range provides the color bar
            scale_reference = pv.PolyData(mesh.points[:2].copy())
            scale_reference[panel.name] = np.asarray([low, high])
            plotter.add_mesh(
                scale_reference,
                scalars=panel.name,
                cmap=panel.cmap,
                clim=panel.clim,
                opacity=0.0,
                scalar_bar_args={"title": panel.name},
            )
        else:
            plotter.add_mesh(
                mesh,
                scalars=panel.name,
                cmap=panel.cmap,
                clim=panel.clim,
                n_colors=panel.num_colors if panel.num_colors is not None else 256,
                scalar_bar_args={"title": panel.name},
            )
        if panel.marker_points is not None:
            plotter.add_points(
                panel.marker_points,
                color="red",
                point_size=MARKER_POINT_SIZE,
                render_points_as_spheres=True,
            )
        plotter.add_text(panel.title, font_size=TITLE_FONT_SIZE)
    if _have_similar_extents([panel.mesh for panel in panels]):
        plotter.link_views()
    else:
        for column in range(len(panels)):
            plotter.subplot(0, column)
            plotter.reset_camera()
    if path is None:
        plotter.show()
        return
    if path.suffix.lower() in VECTOR_SUFFIXES:
        plotter.save_graphic(path)
    else:
        plotter.screenshot(path)
    plotter.close()

"""Plots of a per-vertex quantity of a run, as a map and as a histogram.

Functions:
    plot_field_and_histogram: The map of a quantity on the mesh and the histogram of its values.
"""

from pathlib import Path

import numpy as np
import pyvista as pv
from numpy.typing import NDArray

from bayes_cep.visualization.histogram_plots import HistogramPanel
from bayes_cep.visualization.mesh_plots import FieldPanel, plot_fields
from bayes_cep.visualization.panel_plots import plot_panels

VERTEX_COUNT_LABEL = "Number of vertices"


def plot_field_and_histogram(
    mesh: pv.DataSet,
    values: NDArray[np.float64],
    field_title: str,
    quantity_label: str,
    field_path: Path,
    histogram_path: Path,
    cmap: str = "viridis",
    clim: tuple[float, float] | None = None,
) -> None:
    """Write the map of a quantity per vertex and the histogram of its finite values.

    Args:
        mesh (pv.DataSet): The mesh, one vertex per value.
        values (np.ndarray): The quantity, shape `(num_vertices,)`; non-finite entries are left
            out of the histogram.
        field_title (str): Title of the map.
        quantity_label (str): Name of the quantity, at the color bar and the horizontal axis of
            the histogram.
        field_path (Path): Output file of the map.
        histogram_path (Path): Output file of the histogram.
        cmap (str): Color map of the map.
        clim (tuple[float, float] | None): Color range of the map. Defaults to that of the values.
    """
    plot_fields(
        [FieldPanel(mesh, values, field_title, quantity_label, cmap=cmap, clim=clim)], field_path
    )
    histogram_panel = HistogramPanel(values, quantity_label, y_label=VERTEX_COUNT_LABEL)
    plot_panels([histogram_panel], histogram_path)

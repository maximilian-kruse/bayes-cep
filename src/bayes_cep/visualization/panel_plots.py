"""Panels in a grid: the common frame of the matplotlib plots of this package.

A plot is built from panel objects, one per axes: `LinePanel`, `ScatterPanel`, `HistogramPanel`,
`HeatmapPanel`, `TablePanel`, `ViolinPanel` and `StripPanel`, which live in the module of their
plot type. Any panels can share
a figure. This module lays them out and writes the figure.

The colors and sizes come from a `PlotStyle` (`plot_style`); the panels hold none of their own.
The format of a file follows the suffix of the output path: use `.pdf` (vector graphics) for
publications. With the path `None` a function writes nothing and returns the figure, which a
notebook shows when it is the value of a cell.

`matplotlib.figure.Figure` is used directly, not `pyplot`: no global figure registry, no GUI
backend, so the functions are safe on a headless machine and in parallel.

Classes:
    Panel: What a panel provides: it draws itself on an axes.

Functions:
    plot_panels: Panels in a grid.
    create_panel_grid: A figure with a grid of axes, hidden beyond the last panel.
    finish_figure: Write a figure to a file.
"""

from collections.abc import Sequence
from pathlib import Path
from typing import Protocol

import numpy as np
from matplotlib.axes import Axes
from matplotlib.figure import Figure

from bayes_cep.visualization.plot_style import DEFAULT_PLOT_STYLE, PlotStyle

FIGURE_DPI = 150
SINGLE_PANEL_SIZE = (6.0, 4.0)  # inches
GRID_PANEL_SIZE = (4.5, 3.5)


# ==================================================================================================
class Panel(Protocol):
    """What a panel provides: it draws itself on an axes of a figure."""

    def draw(self, figure: Figure, axis: Axes) -> None:
        """Draw the panel on `axis`, e.g. with a color bar added to `figure`."""
        ...


def plot_panels(
    panels: Sequence[Panel],
    path: Path | None,
    max_num_columns: int = 4,
    share_y: bool = False,
    panel_size: tuple[float, float] | None = None,
    title: str = "",
    style: PlotStyle = DEFAULT_PLOT_STYLE,
) -> Figure:
    """Plot panels in a grid, left to right and top to bottom.

    Args:
        panels (Sequence[Panel]): The panels; at least one.
        path (Path | None): Output file, or `None` to return the figure without writing it.
        max_num_columns (int): Panels per row at most; `1` stacks them. Defaults to 4.
        share_y (bool): Whether the panels share the vertical axis. Defaults to `False`.
        panel_size (tuple[float, float] | None): Width and height of one panel in inches. Defaults
            to `SINGLE_PANEL_SIZE` for one panel and `GRID_PANEL_SIZE` for several.
        title (str): Title of the figure. Defaults to none.
        style (PlotStyle): Colors and sizes. Defaults to `DEFAULT_PLOT_STYLE`.

    Returns:
        Figure: The figure.

    Raises:
        ValueError: If there are no panels.
    """
    if panel_size is None:
        panel_size = SINGLE_PANEL_SIZE if len(panels) == 1 else GRID_PANEL_SIZE
    with style.apply():
        figure, axes = create_panel_grid(len(panels), max_num_columns, panel_size, title, share_y)
        for axis, panel in zip(axes, panels, strict=True):
            panel.draw(figure, axis)
        return finish_figure(figure, path)


def create_panel_grid(
    num_panels: int,
    max_num_columns: int,
    panel_size: tuple[float, float],
    title: str = "",
    share_y: bool = False,
) -> tuple[Figure, list[Axes]]:
    """A figure with a grid of axes for `num_panels` panels, left to right and top to bottom.

    The layout is `constrained`, so that color bars and legends find their place. Axes beyond the
    last panel are hidden.

    Args:
        num_panels (int): Number of panels; at least one.
        max_num_columns (int): Panels per row at most; `1` stacks them.
        panel_size (tuple[float, float]): Width and height of one panel in inches.
        title (str): Title of the figure. Defaults to none.
        share_y (bool): Whether the panels share the vertical axis. Defaults to `False`.

    Returns:
        tuple[Figure, list[Axes]]: The figure and the axes of the panels, in order.

    Raises:
        ValueError: If there is no panel.
    """
    if num_panels < 1:
        raise ValueError("At least one panel is needed.")
    num_columns = min(num_panels, max_num_columns)
    num_rows = -(-num_panels // num_columns)
    figure = Figure(
        figsize=(panel_size[0] * num_columns, panel_size[1] * num_rows), layout="constrained"
    )
    axes = list(
        np.atleast_1d(figure.subplots(num_rows, num_columns, squeeze=False, sharey=share_y)).ravel()
    )
    for axis in axes[num_panels:]:
        axis.set_visible(False)
    if title:
        figure.suptitle(title)
    return figure, axes[:num_panels]


def finish_figure(figure: Figure, path: Path | None) -> Figure:
    """Write `figure` to `path` if there is one.

    Args:
        figure (Figure): The finished figure.
        path (Path | None): Output file; the format follows the suffix, e.g. `.pdf`. With `None`
            nothing is written.

    Returns:
        Figure: `figure`, so that a notebook shows it when it is the value of a cell.
    """
    if path is not None:
        figure.savefig(path, dpi=FIGURE_DPI)
    return figure

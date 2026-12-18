"""Heatmaps over a grid of two variables, with matplotlib's object-oriented API.

What the values mean is given by the labels that the caller passes. Two panels: `HeatmapPanel`
draws the values at the grid values, which may be spaced logarithmically, with marked points and
lines over them; `TablePanel` draws a table of results, every cell of the same size and labeled
with its value. The panels are laid out by `panel_plots.plot_panels`.

Classes:
    Marker: A point marked in a heatmap.
    HeatmapPanel: One panel: the values at the grid values, its axes and the marked points.
    TablePanel: One panel: a table of results, as colored cells with their values.
"""

from collections.abc import Sequence
from dataclasses import dataclass, field

import numpy as np
from matplotlib.axes import Axes
from matplotlib.colors import LogNorm
from matplotlib.figure import Figure
from matplotlib.patches import Rectangle
from numpy.typing import NDArray

from bayes_cep.visualization.line_plots import Line


# ==================================================================================================
@dataclass(frozen=True)
class Marker:
    """A point marked in a heatmap.

    Attributes:
        x: Position on the horizontal axis.
        y: Position on the vertical axis.
        label (str | None): Legend entry. Defaults to none.
        style (str): Matplotlib format string. Defaults to a red star.
    """

    x: float
    y: float
    label: str | None = None
    style: str = "r*"


def _check_grid_shape(values: np.ndarray, x_values: np.ndarray, y_values: np.ndarray) -> None:
    """Raise a `ValueError` if `values` is not one row per `y_values` and one column per
    `x_values`."""
    if values.shape != (len(y_values), len(x_values)):
        raise ValueError(
            f"Got values of shape {values.shape} for {len(y_values)} rows and "
            f"{len(x_values)} columns."
        )


def _find_valid_cells_and_norm(
    values: np.ndarray, log_color: bool
) -> tuple[np.ndarray, LogNorm | None]:
    """The cells with a value that can be colored, and the logarithmic norm over them if wanted.

    With a logarithmic color scale, only positive finite values are valid.
    """
    valid = np.isfinite(values)
    if log_color:
        valid &= values > 0.0
    norm = (
        LogNorm(vmin=values[valid].min(), vmax=values[valid].max())
        if log_color and valid.any()
        else None
    )
    return valid, norm


# ==================================================================================================
@dataclass(frozen=True)
class HeatmapPanel:
    """One panel: the values at the grid values, its axes and the marked points.

    Attributes:
        values (np.ndarray): The values, shape `(len(y_values), len(x_values))`; cells without a
            finite value are left blank.
        x_values (np.ndarray): Grid values of the horizontal axis, shape `(num_columns,)`.
        y_values (np.ndarray): Grid values of the vertical axis, plotted bottom to top, shape
            `(num_rows,)`.
        title (str): Title of the panel. Defaults to none.
        x_label (str): Label of the horizontal axis. Defaults to none.
        y_label (str): Label of the vertical axis. Defaults to none.
        color_label (str): Label of the color bar. Defaults to none.
        log_axes (bool): Logarithmic axes. Defaults to `False`.
        log_color (bool): Logarithmic color scale over the positive finite values. Defaults to
            `False`.
        markers (Sequence[Marker]): Marked points. Defaults to none.
        lines (Sequence[Line]): Lines drawn over the heatmap. Defaults to none.
    """

    values: NDArray[np.float64]
    x_values: NDArray[np.float64]
    y_values: NDArray[np.float64]
    title: str = ""
    x_label: str = ""
    y_label: str = ""
    color_label: str = ""
    log_axes: bool = False
    log_color: bool = False
    markers: Sequence[Marker] = field(default_factory=tuple)
    lines: Sequence[Line] = field(default_factory=tuple)

    def __post_init__(self) -> None:
        _check_grid_shape(self.values, self.x_values, self.y_values)

    def draw(self, figure: Figure, axis: Axes) -> None:
        """Draw the panel with its color bar on `axis`."""
        valid, norm = _find_valid_cells_and_norm(self.values, self.log_color)
        image = axis.pcolormesh(
            self.x_values,
            self.y_values,
            np.ma.masked_where(~valid, self.values),
            shading="nearest",
            norm=norm,
        )
        axis.grid(False)
        if self.log_axes:
            axis.set_xscale("log")
            axis.set_yscale("log")
        axis.set_xlim(self.x_values.min(), self.x_values.max())
        axis.set_ylim(self.y_values.min(), self.y_values.max())
        for marker in self.markers:
            axis.plot(marker.x, marker.y, marker.style, markersize=10, label=marker.label)
        for line in self.lines:
            axis.plot(line.x_values, line.y_values, line.style, linewidth=0.8, label=line.label)
        if axis.get_legend_handles_labels()[0]:
            axis.legend(loc="lower left", frameon=True, framealpha=0.85)
        axis.set_xlabel(self.x_label)
        axis.set_ylabel(self.y_label)
        axis.set_title(self.title)
        figure.colorbar(image, ax=axis, label=self.color_label)


# ==================================================================================================
@dataclass(frozen=True)
class TablePanel:
    """One panel: a table of results, as colored cells of equal size labeled with their values.

    The tick labels are the grid values. Cells without a finite value are hatched and marked
    "n/a".

    Attributes:
        values (np.ndarray): The values, shape `(len(y_values), len(x_values))`.
        x_values (np.ndarray): Grid values of the columns, shape `(num_columns,)`.
        y_values (np.ndarray): Grid values of the rows, plotted bottom to top, shape `(num_rows,)`.
        title (str): Title of the panel. Defaults to none.
        x_label (str): Label of the horizontal axis. Defaults to none.
        y_label (str): Label of the vertical axis. Defaults to none.
        color_label (str): Label of the color bar. Defaults to none.
        log_color (bool): Logarithmic color scale over the positive finite values. Defaults to
            `False`.
    """

    values: NDArray[np.float64]
    x_values: NDArray[np.float64]
    y_values: NDArray[np.float64]
    title: str = ""
    x_label: str = ""
    y_label: str = ""
    color_label: str = ""
    log_color: bool = False

    def __post_init__(self) -> None:
        _check_grid_shape(self.values, self.x_values, self.y_values)

    def draw(self, figure: Figure, axis: Axes) -> None:
        """Draw the panel with its color bar on `axis`."""
        valid, norm = _find_valid_cells_and_norm(self.values, self.log_color)
        image = axis.imshow(
            np.ma.masked_where(~valid, self.values),
            origin="lower",
            norm=norm,
            aspect="auto",
        )
        axis.grid(False)
        for row, column in np.argwhere(~valid):
            axis.add_patch(Rectangle((column - 0.5, row - 0.5), 1, 1, fill=False, hatch="//"))
            axis.text(column, row, "n/a", ha="center", va="center", fontsize="small")
        for row, column in np.argwhere(valid):
            # Text in black or white, whichever contrasts with the color of the cell
            red, green, blue, _ = image.cmap(image.norm(self.values[row, column]))
            is_bright = 0.299 * red + 0.587 * green + 0.114 * blue > 0.5
            axis.text(
                column,
                row,
                f"{self.values[row, column]:.3g}",
                ha="center",
                va="center",
                fontsize="small",
                color="black" if is_bright else "white",
            )
        axis.set_xticks(range(len(self.x_values)), [f"{value:g}" for value in self.x_values])
        axis.set_yticks(range(len(self.y_values)), [f"{value:g}" for value in self.y_values])
        axis.set_xlabel(self.x_label)
        axis.set_ylabel(self.y_label)
        axis.set_title(self.title)
        figure.colorbar(image, ax=axis, label=self.color_label)

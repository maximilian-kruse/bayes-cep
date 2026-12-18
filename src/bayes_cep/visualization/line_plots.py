"""Line plots: the lines of a panel, with reference lines.

What is plotted, and its meaning, is given by the data, the labels and the reference lines that the
caller passes, so the same panel draws an autocorrelation function, a loss history or the
correlation against the distance. The panels are laid out by `panel_plots.plot_panels`.

Classes:
    Line: One line of a panel.
    LinePanel: One panel: its lines, axes and reference lines.
"""

import textwrap
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field

import numpy as np
from matplotlib.axes import Axes
from matplotlib.figure import Figure
from numpy.typing import NDArray


# ==================================================================================================
@dataclass(frozen=True)
class Line:
    """One line of a panel.

    Attributes:
        x_values (np.ndarray): Horizontal coordinates, shape `(num_points,)`.
        y_values (np.ndarray): Vertical coordinates, same shape.
        label (str | None): Legend entry. Defaults to none.
        style (str): Matplotlib format string, e.g. `"-"`, `"o"` or `"ro--"`. Defaults to `"-"`.
        drawstyle (str): Matplotlib draw style, e.g. `"steps-mid"` for a histogram of counts.
            Defaults to `"default"`.
        band (tuple[np.ndarray, np.ndarray] | None): Lower and upper values at the `x_values`,
            drawn as a shaded band in the color of the line, e.g. the range over seeds. Defaults to
            none.
    """

    x_values: NDArray[np.float64]
    y_values: NDArray[np.float64]
    label: str | None = None
    style: str = "-"
    drawstyle: str = "default"
    band: (
        tuple[
            NDArray[np.float64],
            NDArray[np.float64],
        ]
        | None
    ) = None

    def __post_init__(self) -> None:
        if self.x_values.shape != self.y_values.shape or self.x_values.ndim != 1:
            raise ValueError(
                f"x_values and y_values must be 1D of equal shape, got {self.x_values.shape} and "
                f"{self.y_values.shape}."
            )
        if self.band is not None and any(edge.shape != self.x_values.shape for edge in self.band):
            raise ValueError(
                f"The band must have the shape {self.x_values.shape} of the line, got "
                f"{self.band[0].shape} and {self.band[1].shape}."
            )


# ==================================================================================================
@dataclass(frozen=True)
class LinePanel:
    """One panel: its lines, axes and reference lines.

    Attributes:
        lines (Sequence[Line]): The lines.
        title (str): Title of the panel. Defaults to none.
        x_label (str): Label of the horizontal axis. Defaults to none.
        y_label (str): Label of the vertical axis. Defaults to none.
        log_x (bool): Logarithmic horizontal axis. Defaults to `False`.
        log_y (bool): Logarithmic vertical axis. Defaults to `False`.
        vertical_lines (Mapping[str, float]): Horizontal positions of reference lines, by legend
            entry; an entry that is not finite is skipped, one with an empty name is drawn without
            legend entry. Defaults to none.
        horizontal_lines (Mapping[str, float]): Vertical positions of reference lines, by legend
            entry, with the same rules. Defaults to none.
        shaded_x_span (tuple[float, float] | None): Horizontal range marked by a gray background,
            e.g. what is not in a fit. Defaults to none.
        x_tick_labels (Sequence[str] | None): Labels at the `x_values` of the first line, for a
            categorical axis. Defaults to numeric ticks.
        failure_reason (str | None): Why the computation of the panel failed, or `None`. The panel
            is then marked in red with this message. Defaults to `None`.
    """

    lines: Sequence[Line]
    title: str = ""
    x_label: str = ""
    y_label: str = ""
    log_x: bool = False
    log_y: bool = False
    vertical_lines: Mapping[str, float] = field(default_factory=dict)
    horizontal_lines: Mapping[str, float] = field(default_factory=dict)
    shaded_x_span: tuple[float, float] | None = None
    x_tick_labels: Sequence[str] | None = None
    failure_reason: str | None = None

    def draw(self, figure: Figure, axis: Axes) -> None:
        """Draw the panel on `axis`."""
        if self.shaded_x_span is not None:
            axis.axvspan(*self.shaded_x_span, color="gray", alpha=0.15)
        for line in self.lines:
            (drawn,) = axis.plot(
                line.x_values,
                line.y_values,
                line.style,
                label=line.label,
                drawstyle=line.drawstyle,
            )
            if line.band is not None:
                axis.fill_between(line.x_values, *line.band, color=drawn.get_color(), alpha=0.2)
        for label, position in self.horizontal_lines.items():
            if np.isfinite(position):
                axis.axhline(position, color="gray", linestyle=":", label=label or None)
        for label, position in self.vertical_lines.items():
            if np.isfinite(position):
                axis.axvline(position, color="gray", linestyle="--", label=label or None)
        if self.log_x:
            axis.set_xscale("log")
        if self.log_y:
            axis.set_yscale("log")
        if self.x_tick_labels is not None:
            axis.set_xticks(self.lines[0].x_values, list(self.x_tick_labels))
        axis.set_xlabel(self.x_label)
        axis.set_ylabel(self.y_label)
        axis.set_title(self.title)
        if axis.get_legend_handles_labels()[0]:
            axis.legend()
        if self.failure_reason is not None:
            _mark_failure(axis, self.failure_reason)


def _mark_failure(axis: Axes, reason: str) -> None:
    """Mark a failed computation on `axis`: a red frame and a red message box in its center."""
    for spine in axis.spines.values():
        spine.set_edgecolor("red")
        spine.set_linewidth(2.0)
    axis.text(
        0.5,
        0.5,
        f"FAILED\n{textwrap.fill(reason, width=40)}",
        transform=axis.transAxes,
        ha="center",
        va="center",
        color="red",
        fontweight="bold",
        bbox={"facecolor": "white", "edgecolor": "red", "alpha": 0.85},
    )

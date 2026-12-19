r"""Plots of the distribution of values within categories: violins and strips.

A category is e.g. a prior, a noise model or a seed; its values are e.g. the errors at the vertices
or the final losses of the runs. What is plotted, and its meaning, is given by the data and the
labels that the caller passes. The categories are drawn side by side at the positions
$0, 1, \dots$ of the horizontal axis. The panels are laid out by `panel_plots.plot_panels`.

Classes:
    ViolinPanel: One panel: a kernel density estimate per category, optionally two per category.
    StripPanel: One panel: the values of every category as points on a vertical line.

Functions:
    estimate_bounded_density: Kernel density estimate of a variable with known bounds.
"""

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Literal

import matplotlib as mpl
import numpy as np
from matplotlib.axes import Axes
from matplotlib.figure import Figure
from numpy.typing import NDArray
from scipy.stats import gaussian_kde

AxisScale = Literal["linear", "log", "symlog"]

NUM_DENSITY_GRID_POINTS = 200
# The density is estimated this many bandwidths beyond the extreme values (as seaborn's `cut=2`)
DENSITY_CUT_IN_BANDWIDTHS = 2.0
# Half of the width of the widest violin, in units of the distance of two categories
MAX_HALF_WIDTH = 0.45
VIOLIN_FILL_ALPHA = 0.6
STRIP_POINT_ALPHA = 0.6
STRIP_MEAN_HALF_WIDTH = 0.25


# ==================================================================================================
def estimate_bounded_density(
    values: NDArray[np.float64],
    lower_bound: float | None,
    upper_bound: float | None,
    num_grid_points: int = NUM_DENSITY_GRID_POINTS,
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    r"""Gaussian kernel density estimate of a variable that cannot leave an interval.

    A plain estimate spills over a bound and, cut off there, is too low near it (half as high at the
    bound of a density that is flat up to it). The values are therefore reflected at every bound
    given, $x \mapsto 2b - x$, before the estimate: the kernels that would leave the interval are
    folded back into it, and the density on the interval integrates to one. The bandwidth is
    Scott's rule of the original values, $n^{-1/5}$ times their standard deviation.

    The grid runs from `DENSITY_CUT_IN_BANDWIDTHS` bandwidths below the smallest value to as many
    above the largest, but not beyond a bound.

    Args:
        values (np.ndarray): The finite values, shape `(num_values,)`, at least two with a positive
            standard deviation.
        lower_bound (float | None): The smallest value that the variable can take, or `None`.
        upper_bound (float | None): The largest value that the variable can take, or `None`.
        num_grid_points (int): Number of points of the grid. Defaults to
            `NUM_DENSITY_GRID_POINTS`.

    Returns:
        tuple[np.ndarray, np.ndarray]: The grid and the density at it, both of shape
            `(num_grid_points,)`.

    Raises:
        ValueError: If there are fewer than two values, if they do not vary, or if one lies outside
            the bounds.
    """
    if values.ndim != 1 or values.size < 2 or not np.all(np.isfinite(values)):
        raise ValueError(
            f"The values must be at least two finite numbers in one dimension, got shape "
            f"{values.shape}."
        )
    standard_deviation = float(np.std(values, ddof=1))
    if standard_deviation <= 0.0:
        raise ValueError(f"The values do not vary (all equal {values[0]}): no density to estimate.")
    if (lower_bound is not None and values.min() < lower_bound) or (
        upper_bound is not None and values.max() > upper_bound
    ):
        raise ValueError(
            f"The values range from {values.min()} to {values.max()}, outside the bounds "
            f"[{lower_bound}, {upper_bound}]."
        )
    bandwidth = values.size ** (-1.0 / 5.0) * standard_deviation
    reflected = [values]
    if lower_bound is not None:
        reflected.append(2.0 * lower_bound - values)
    if upper_bound is not None:
        reflected.append(2.0 * upper_bound - values)
    augmented = np.concatenate(reflected)
    # `gaussian_kde` takes the bandwidth as a factor of the standard deviation of its data
    estimate = gaussian_kde(augmented, bw_method=bandwidth / float(np.std(augmented, ddof=1)))
    grid_start = values.min() - DENSITY_CUT_IN_BANDWIDTHS * bandwidth
    grid_end = values.max() + DENSITY_CUT_IN_BANDWIDTHS * bandwidth
    if lower_bound is not None:
        grid_start = max(grid_start, lower_bound)
    if upper_bound is not None:
        grid_end = min(grid_end, upper_bound)
    grid = np.linspace(grid_start, grid_end, num_grid_points)
    return grid, len(reflected) * estimate(grid)


def _check_categories(
    groups: Sequence[NDArray[np.float64]], labels: Sequence[str], what: str
) -> None:
    """Raise a `ValueError` if `groups` is empty, differs in length from `labels` or has a group
    without a finite value."""
    if len(groups) == 0:
        raise ValueError(f"{what} needs at least one category.")
    if len(groups) != len(labels):
        raise ValueError(f"Got {len(groups)} categories for {len(labels)} labels.")
    for label, group in zip(labels, groups, strict=True):
        if group.ndim != 1 or not np.isfinite(group).any():
            raise ValueError(
                f"The category {label!r} needs a one-dimensional array with a finite value, got "
                f"shape {group.shape}."
            )


def _check_axis_scale(
    groups: Sequence[NDArray[np.float64]], y_scale: AxisScale, symlog_linear_threshold: float
) -> None:
    """Raise a `ValueError` for an unknown scale, a logarithmic scale with non-positive values or a
    non-positive linear range of the symmetric logarithmic scale."""
    if y_scale not in ("linear", "log", "symlog"):
        raise ValueError(f"y_scale must be 'linear', 'log' or 'symlog', got {y_scale!r}.")
    if y_scale == "log" and any((group[np.isfinite(group)] <= 0.0).any() for group in groups):
        raise ValueError("A logarithmic axis needs positive values.")
    if y_scale == "symlog" and symlog_linear_threshold <= 0.0:
        raise ValueError(
            f"symlog_linear_threshold must be positive, got {symlog_linear_threshold}."
        )


def _set_categorical_axis(axis: Axes, labels: Sequence[str], rotation: float) -> None:
    """Label the positions $0, 1, \\dots$ of the horizontal axis with `labels`, and keep the
    vertical grid lines off."""
    axis.set_xticks(np.arange(len(labels)), list(labels), rotation=rotation)
    axis.set_xlim(-0.5, len(labels) - 0.5)
    axis.grid(axis="x", visible=False)


# ==================================================================================================
@dataclass(frozen=True)
class ViolinPanel:
    """One panel: a violin per category, the kernel density estimate of its values.

    With `second_values` the violin is split: the density of `values` is drawn on its left, that of
    `second_values` on its right, e.g. the errors at observed and at unobserved vertices of one
    prior. Inside each violin the median is a solid and the quartiles are dashed lines. All violins
    have the same largest width, so that their shapes, not their areas, are compared.

    The density is estimated on the displayed axis: for `y_scale="log"` or `"symlog"` the values
    are transformed first, so that the violin shows the density as the eye reads it, not stretched
    by the scale. A variable with bounds (an absolute angle between 0 and 90 degrees) gives
    `lower_bound` and `upper_bound`: the violin ends there and the density is reflected, not cut
    off (see `estimate_bounded_density`).

    Attributes:
        values (Sequence[np.ndarray]): The values of every category, each of shape `(num_values,)`;
            non-finite entries are ignored. At least two different finite values each.
        labels (Sequence[str]): Name of every category, drawn at its position of the horizontal
            axis.
        second_values (Sequence[np.ndarray] | None): The values of the right half of every violin,
            in the same order, or `None` for whole violins. Defaults to `None`.
        series_labels (tuple[str, str] | None): Legend entries of the left and the right half of a
            split violin. Defaults to none.
        x_label (str): Label of the horizontal axis. Defaults to none.
        y_label (str): Label of the vertical axis. Defaults to none.
        title (str): Title of the panel. Defaults to none.
        y_scale (str): `"linear"`, `"log"` or `"symlog"` (linear up to `symlog_linear_threshold`,
            logarithmic beyond, on both sides of zero). Defaults to `"linear"`.
        symlog_linear_threshold (float): Absolute value up to which the `"symlog"` axis is linear.
            Defaults to 1.
        lower_bound (float | None): The smallest value the variable can take, or `None`. Defaults to
            `None`.
        upper_bound (float | None): The largest value the variable can take, or `None`. Defaults to
            `None`.
        x_tick_rotation (float): Rotation of the category labels in degrees, e.g. 45 for long
            labels. Defaults to 0.
    """

    values: Sequence[NDArray[np.float64]]
    labels: Sequence[str]
    second_values: Sequence[NDArray[np.float64]] | None = None
    series_labels: tuple[str, str] | None = None
    x_label: str = ""
    y_label: str = ""
    title: str = ""
    y_scale: AxisScale = "linear"
    symlog_linear_threshold: float = 1.0
    lower_bound: float | None = None
    upper_bound: float | None = None
    x_tick_rotation: float = 0.0

    def __post_init__(self) -> None:
        groups = list(self.values)
        if self.second_values is not None:
            groups += list(self.second_values)
            if len(self.second_values) != len(self.values):
                raise ValueError(
                    f"Got {len(self.values)} categories on the left and {len(self.second_values)} "
                    "on the right."
                )
        elif self.series_labels is not None:
            raise ValueError("series_labels name the halves of a split violin: give second_values.")
        _check_categories(self.values, self.labels, "A violin plot")
        _check_axis_scale(groups, self.y_scale, self.symlog_linear_threshold)

    def draw(self, figure: Figure, axis: Axes) -> None:
        """Draw the panel on `axis`."""
        if self.y_scale == "symlog":
            axis.set_yscale("symlog", linthresh=self.symlog_linear_threshold)
        else:
            axis.set_yscale(self.y_scale)
        to_axis = axis.yaxis.get_transform()
        colors = mpl.rcParams["axes.prop_cycle"].by_key()["color"]
        for position, left_values in enumerate(self.values):
            if self.second_values is None:
                self._draw_half(axis, to_axis, left_values, position, "both", colors[0], None)
            else:
                labels = self.series_labels if position == 0 and self.series_labels else (None,) * 2
                self._draw_half(axis, to_axis, left_values, position, "left", colors[0], labels[0])
                self._draw_half(
                    axis,
                    to_axis,
                    self.second_values[position],
                    position,
                    "right",
                    colors[1 % len(colors)],
                    labels[1],
                )
        _set_categorical_axis(axis, self.labels, self.x_tick_rotation)
        axis.set_xlabel(self.x_label)
        axis.set_ylabel(self.y_label)
        axis.set_title(self.title)
        if axis.get_legend_handles_labels()[0]:
            axis.legend()

    def _draw_half(
        self,
        axis: Axes,
        to_axis: mpl.transforms.Transform,
        values: NDArray[np.float64],
        position: int,
        side: Literal["left", "right", "both"],
        color: str,
        label: str | None,
    ) -> None:
        """Draw the violin of `values` (or its left or right half) at `position`, with the median
        and the quartiles inside."""
        finite_values = values[np.isfinite(values)]
        displayed = to_axis.transform_non_affine(finite_values)
        grid, density = estimate_bounded_density(
            displayed,
            self._transform_bound(to_axis, self.lower_bound),
            self._transform_bound(to_axis, self.upper_bound),
        )
        half_width = MAX_HALF_WIDTH * density / density.max()
        left_edge = (
            position - half_width if side in ("left", "both") else np.full_like(grid, position)
        )
        right_edge = (
            position + half_width if side in ("right", "both") else np.full_like(grid, position)
        )
        axis.fill_betweenx(
            to_axis.inverted().transform_non_affine(grid),
            left_edge,
            right_edge,
            color=color,
            alpha=VIOLIN_FILL_ALPHA,
            label=label,
        )
        for quantile, line_style in ((25.0, "--"), (50.0, "-"), (75.0, "--")):
            level = float(np.percentile(finite_values, quantile))
            reach = np.interp(
                float(to_axis.transform_non_affine(np.array([level]))[0]), grid, half_width
            )
            start = position - reach if side in ("left", "both") else position
            end = position + reach if side in ("right", "both") else position
            axis.hlines(
                level,
                start,
                end,
                color=mpl.rcParams["text.color"],
                linestyle=line_style,
                linewidth=1.0,
            )

    @staticmethod
    def _transform_bound(to_axis: mpl.transforms.Transform, bound: float | None) -> float | None:
        """A bound in the coordinates of the displayed axis."""
        if bound is None:
            return None
        return float(to_axis.transform_non_affine(np.array([bound]))[0])


# ==================================================================================================
@dataclass(frozen=True)
class StripPanel:
    """One panel: the values of every category as points on a vertical line, without a box.

    For few values per category, e.g. the final losses of the runs of the seeds of one prior: every
    value is seen, and the spread is the extent of the points. The points are not shifted
    sideways, so values that are equal lie on top of each other.

    Attributes:
        values (Sequence[np.ndarray]): The values of every category, each of shape `(num_values,)`;
            non-finite entries are ignored. At least one finite value each.
        labels (Sequence[str]): Name of every category, drawn at its position of the horizontal
            axis.
        x_label (str): Label of the horizontal axis. Defaults to none.
        y_label (str): Label of the vertical axis. Defaults to none.
        title (str): Title of the panel. Defaults to none.
        y_scale (str): `"linear"`, `"log"` or `"symlog"`, as for `ViolinPanel`. Defaults to
            `"linear"`.
        symlog_linear_threshold (float): Absolute value up to which the `"symlog"` axis is linear.
            Defaults to 1.
        mark_mean (bool): Whether a short horizontal line marks the mean of every category.
            Defaults to `True`.
        x_tick_rotation (float): Rotation of the category labels in degrees. Defaults to 0.
    """

    values: Sequence[NDArray[np.float64]]
    labels: Sequence[str]
    x_label: str = ""
    y_label: str = ""
    title: str = ""
    y_scale: AxisScale = "linear"
    symlog_linear_threshold: float = 1.0
    mark_mean: bool = True
    x_tick_rotation: float = 0.0

    def __post_init__(self) -> None:
        _check_categories(self.values, self.labels, "A strip plot")
        _check_axis_scale(self.values, self.y_scale, self.symlog_linear_threshold)

    def draw(self, figure: Figure, axis: Axes) -> None:
        """Draw the panel on `axis`."""
        if self.y_scale == "symlog":
            axis.set_yscale("symlog", linthresh=self.symlog_linear_threshold)
        else:
            axis.set_yscale(self.y_scale)
        color = mpl.rcParams["axes.prop_cycle"].by_key()["color"][0]
        for position, values in enumerate(self.values):
            finite_values = values[np.isfinite(values)]
            axis.plot(
                np.full(finite_values.shape, float(position)),
                finite_values,
                "o",
                color=color,
                alpha=STRIP_POINT_ALPHA,
            )
            if self.mark_mean:
                axis.hlines(
                    float(finite_values.mean()),
                    position - STRIP_MEAN_HALF_WIDTH,
                    position + STRIP_MEAN_HALF_WIDTH,
                    color=mpl.rcParams["text.color"],
                    linewidth=1.5,
                )
        _set_categorical_axis(axis, self.labels, self.x_tick_rotation)
        axis.set_xlabel(self.x_label)
        axis.set_ylabel(self.y_label)
        axis.set_title(self.title)

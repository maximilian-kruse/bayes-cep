"""Scatter plots of two estimates of the same quantity.

Classes:
    ScatterPanel: One panel: the points and the line $y = x$.
"""

from dataclasses import dataclass

import numpy as np
from matplotlib.axes import Axes
from matplotlib.figure import Figure
from numpy.typing import NDArray


# ==================================================================================================
@dataclass(frozen=True)
class ScatterPanel:
    """One panel: two estimates of the same quantity against each other, with the line $y = x$
    from zero to the largest value.

    Attributes:
        x_values (np.ndarray): Values on the horizontal axis, shape `(num_points,)`.
        y_values (np.ndarray): Values on the vertical axis, same shape.
        x_label (str): Label of the horizontal axis. Defaults to none.
        y_label (str): Label of the vertical axis. Defaults to none.
        title (str): Title of the panel. Defaults to none.
    """

    x_values: NDArray[np.float64]
    y_values: NDArray[np.float64]
    x_label: str = ""
    y_label: str = ""
    title: str = ""

    def __post_init__(self) -> None:
        if self.x_values.shape != self.y_values.shape or self.x_values.ndim != 1:
            raise ValueError(
                f"x_values and y_values must be 1D of equal shape, got {self.x_values.shape} and "
                f"{self.y_values.shape}."
            )

    def draw(self, figure: Figure, axis: Axes) -> None:
        """Draw the panel on `axis`."""
        axis.scatter(self.x_values, self.y_values, s=2, alpha=0.3)
        limit = max(np.nanmax(self.x_values), np.nanmax(self.y_values))
        axis.plot([0, limit], [0, limit], color="gray", linewidth=0.8)
        axis.set_xlabel(self.x_label)
        axis.set_ylabel(self.y_label)
        axis.set_title(self.title)

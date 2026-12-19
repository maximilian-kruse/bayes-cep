"""Histograms of the entries of an array.

Classes:
    HistogramPanel: One panel: the histogram of the finite entries of an array.
"""

from dataclasses import dataclass

import numpy as np
from matplotlib.axes import Axes
from matplotlib.figure import Figure
from numpy.typing import NDArray


# ==================================================================================================
@dataclass(frozen=True)
class HistogramPanel:
    """One panel: the histogram of the finite entries of an array.

    Attributes:
        values (np.ndarray): Values, shape `(num_values,)`; non-finite entries are ignored.
        x_label (str): Label of the horizontal axis. Defaults to none.
        y_label (str): Label of the vertical axis. Defaults to `"Count"`.
        title (str): Title of the panel. Defaults to none.
        num_bins (int): Number of bins. Defaults to 50.
    """

    values: NDArray[np.float64]
    x_label: str = ""
    y_label: str = "Count"
    title: str = ""
    num_bins: int = 50

    def __post_init__(self) -> None:
        if not np.isfinite(self.values).any():
            raise ValueError("values has no finite entry to plot.")

    def draw(self, figure: Figure, axis: Axes) -> None:
        """Draw the panel on `axis`."""
        axis.hist(self.values[np.isfinite(self.values)], bins=self.num_bins)
        axis.set_xlabel(self.x_label)
        axis.set_ylabel(self.y_label)
        axis.set_title(self.title)

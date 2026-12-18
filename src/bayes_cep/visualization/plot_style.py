"""The look of the matplotlib plots: a seaborn-like style from a plot configuration.

`PlotStyle` holds the colors and sizes; `PlotStyle.apply` turns them into matplotlib `rcParams` for
the duration of a plot (`rc_context`, so nothing global changes). The look follows seaborn's
`whitegrid` style and its `deep` palette, with matplotlib alone: seaborn is not a dependency. The
panels hold no colors or font sizes of their own, except those that carry a meaning (the red of a
failed computation, the gray of reference lines), so that this module is the one place to change
the look. The plots of the mesh (`mesh_plots`) are rendered by `pyvista` and are not affected.

Classes:
    PlotStyle: Colors and sizes of the plots.

Constants:
    DEFAULT_PLOT_STYLE: The style the plot functions use unless given another one.
"""

from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass

import matplotlib as mpl
from cycler import cycler
from matplotlib.colors import LinearSegmentedColormap

SEQUENTIAL_COLORMAP_NAME = "bayes_cep_sequential"


# ==================================================================================================
@dataclass(frozen=True)
class PlotStyle:
    """Colors and sizes of the plots.

    Attributes:
        palette (tuple[str, ...]): Colors of successive lines, as hex strings.
        sequential_colors (tuple[str, ...]): Colors from low to high of the color map of heatmaps,
            as hex strings, interpolated linearly.
        font_size (float): Size of the text in points; titles and axis labels have this size, tick
            labels and legends are smaller.
        line_width (float): Width of the lines in points.
        text_color (str): Color of text and ticks.
        frame_color (str): Color of the frame of an axes.
        grid_color (str): Color of the grid lines.
        background_color (str): Color of the figure and the axes.
    """

    palette: tuple[str, ...]
    sequential_colors: tuple[str, ...]
    font_size: float
    line_width: float
    text_color: str
    frame_color: str
    grid_color: str
    background_color: str

    def __post_init__(self) -> None:
        if not self.palette:
            raise ValueError("The palette needs at least one color.")
        if len(self.sequential_colors) < 2:
            raise ValueError("The sequential color map needs at least two colors.")
        if self.font_size <= 0.0 or self.line_width <= 0.0:
            raise ValueError(
                f"font_size and line_width must be positive, got {self.font_size} and "
                f"{self.line_width}."
            )

    def build_sequential_colormap(self) -> LinearSegmentedColormap:
        """The color map of heatmaps, from `sequential_colors`."""
        return LinearSegmentedColormap.from_list(
            SEQUENTIAL_COLORMAP_NAME, list(self.sequential_colors), N=256
        )

    def build_rc_params(self) -> dict[str, object]:
        """The matplotlib `rcParams` of the style (the entries of seaborn's `whitegrid`)."""
        return {
            "figure.facecolor": self.background_color,
            "axes.facecolor": self.background_color,
            "savefig.facecolor": self.background_color,
            "axes.edgecolor": self.frame_color,
            "axes.linewidth": 1.0,
            "axes.grid": True,
            "axes.axisbelow": True,
            "grid.color": self.grid_color,
            "grid.linewidth": 0.8,
            "axes.labelcolor": self.text_color,
            "text.color": self.text_color,
            "xtick.color": self.text_color,
            "ytick.color": self.text_color,
            "xtick.direction": "out",
            "ytick.direction": "out",
            "xtick.major.size": 3.5,
            "ytick.major.size": 3.5,
            "xtick.major.width": 1.0,
            "ytick.major.width": 1.0,
            "axes.prop_cycle": cycler(color=list(self.palette)),
            "image.cmap": SEQUENTIAL_COLORMAP_NAME,
            "lines.linewidth": self.line_width,
            "lines.markersize": 5.0,
            "lines.solid_capstyle": "round",
            "patch.edgecolor": self.background_color,
            "patch.force_edgecolor": True,
            "font.family": "sans-serif",
            "font.sans-serif": ["Arial", "Liberation Sans", "DejaVu Sans", "sans-serif"],
            "font.size": self.font_size,
            "axes.labelsize": self.font_size,
            "axes.titlesize": self.font_size,
            "xtick.labelsize": 0.9 * self.font_size,
            "ytick.labelsize": 0.9 * self.font_size,
            "legend.fontsize": 0.85 * self.font_size,
            "legend.frameon": False,
            "figure.titlesize": 1.1 * self.font_size,
        }

    @contextmanager
    def apply(self) -> Iterator[None]:
        """Use the style inside a `with` block; the `rcParams` are restored afterwards.

        The color map of the heatmaps is registered under `SEQUENTIAL_COLORMAP_NAME`, which is what
        `image.cmap` names, so that a panel that asks for no color map gets it.
        """
        if SEQUENTIAL_COLORMAP_NAME in mpl.colormaps:
            mpl.colormaps.unregister(SEQUENTIAL_COLORMAP_NAME)  # registering over it warns
        mpl.colormaps.register(self.build_sequential_colormap(), name=SEQUENTIAL_COLORMAP_NAME)
        with mpl.rc_context(self.build_rc_params()):
            yield


# The colors of seaborn's `deep` palette; the heatmap colors approximate its `rocket` color map
DEFAULT_PLOT_STYLE = PlotStyle(
    palette=(
        "#4C72B0",
        "#DD8452",
        "#55A868",
        "#C44E52",
        "#8172B3",
        "#937860",
        "#DA8BC3",
        "#8C8C8C",
        "#CCB974",
        "#64B5CD",
    ),
    sequential_colors=("#03051A", "#7C1D6F", "#DC3977", "#F6905F", "#FAEBDD"),
    font_size=10.0,
    line_width=1.5,
    text_color="#262626",
    frame_color="#CCCCCC",
    grid_color="#CCCCCC",
    background_color="#FFFFFF",
)

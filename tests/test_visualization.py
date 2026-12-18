"""The plotting layer renders to a file; the look of the plots is not tested."""

import warnings
from pathlib import Path

import numpy as np

from bayes_cep.visualization.heatmap_plots import TablePanel
from bayes_cep.visualization.line_plots import Line, LinePanel
from bayes_cep.visualization.panel_plots import plot_panels
from bayes_cep.visualization.plot_style import DEFAULT_PLOT_STYLE


def test_panels_are_written_to_a_file(tmp_path: Path) -> None:
    line_panel = LinePanel([Line(np.arange(3.0), np.arange(3.0), "line")], "x", "y")
    table_panel = TablePanel(
        np.arange(4.0).reshape(2, 2), np.array([0.1, 0.2]), np.array([1.0, 2.0]), title="table"
    )

    plot_panels([line_panel, table_panel], tmp_path / "panels.pdf")

    assert (tmp_path / "panels.pdf").stat().st_size > 0


def test_the_style_can_be_applied_repeatedly_without_a_warning() -> None:
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        for _ in range(2):
            with DEFAULT_PLOT_STYLE.apply():
                pass

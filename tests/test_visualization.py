"""The plotting layer renders to a file; the look of the plots is not tested."""

import warnings
from collections.abc import Callable
from pathlib import Path

import numpy as np
import pytest
from matplotlib.figure import Figure

from bayes_cep.visualization.distribution_plots import (
    StripPanel,
    SymlogLocatorWithoutCrowdedTicks,
    ViolinPanel,
    estimate_bounded_density,
)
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


# The density tests use samples from a seeded generator. The estimate from 20_000 samples has a
# statistical error of a few percent of the density; the tolerance of 0.1 is above that and far
# below the 0.5 that a cut-off, unreflected estimate would give at a bound (the claim tested).
DENSITY_SAMPLE_SIZE = 20_000
DENSITY_TOLERANCE = 0.1


def test_the_bounded_density_of_a_uniform_variable_is_flat_up_to_the_bounds(
    rng: np.random.Generator,
) -> None:
    values = rng.uniform(0.0, 1.0, DENSITY_SAMPLE_SIZE)

    grid, density = estimate_bounded_density(values, 0.0, 1.0)

    assert grid[0] == 0.0
    assert grid[-1] == 1.0
    np.testing.assert_allclose(density, 1.0, atol=DENSITY_TOLERANCE)
    # The density integrates to one (trapezoidal rule on the grid)
    assert np.sum(0.5 * (density[1:] + density[:-1]) * np.diff(grid)) == pytest.approx(
        1.0, abs=DENSITY_TOLERANCE / 5.0
    )


def test_the_unbounded_density_extends_beyond_the_values(rng: np.random.Generator) -> None:
    values = rng.normal(size=DENSITY_SAMPLE_SIZE)

    grid, _ = estimate_bounded_density(values, None, None)

    assert grid[0] < values.min()
    assert grid[-1] > values.max()


@pytest.mark.parametrize(
    "values, lower_bound",
    [
        (np.array([1.0]), None),  # one value
        (np.array([2.0, 2.0, 2.0]), None),  # no variation
        (np.array([-1.0, 0.5, 1.0]), 0.0),  # a value below the bound
    ],
)
def test_the_bounded_density_rejects_values_that_it_cannot_estimate(
    values: np.ndarray, lower_bound: float | None
) -> None:
    with pytest.raises(ValueError):
        estimate_bounded_density(values, lower_bound, None)


def test_violins_and_strips_are_written_to_a_file(tmp_path: Path, rng: np.random.Generator) -> None:
    errors = [rng.uniform(0.0, 90.0, 500) for _ in range(3)]
    other_errors = [rng.uniform(0.0, 90.0, 500) for _ in range(3)]
    losses = [rng.normal(10.0, 1.0, 5) for _ in range(3)]
    labels = ["a", "b", "c"]
    panels = [
        ViolinPanel(errors, labels, lower_bound=0.0, upper_bound=90.0),
        ViolinPanel(
            errors,
            labels,
            second_values=other_errors,
            series_labels=("observed", "unobserved"),
            y_scale="symlog",
            symlog_linear_threshold=10.0,
        ),
        ViolinPanel([np.abs(values) + 1e-3 for values in errors], labels, y_scale="log"),
        StripPanel(losses, labels),
    ]

    plot_panels(panels, tmp_path / "distributions.pdf")

    assert (tmp_path / "distributions.pdf").stat().st_size > 0


def test_a_violin_does_not_leave_its_bounds(rng: np.random.Generator) -> None:
    panel = ViolinPanel([rng.uniform(0.0, 90.0, 500)], ["a"], lower_bound=0.0, upper_bound=90.0)
    figure = plot_panels([panel], None)

    lower, upper = figure.axes[0].get_ylim()
    polygon = figure.axes[0].collections[0].get_paths()[0].vertices

    assert polygon[:, 1].min() >= 0.0
    assert polygon[:, 1].max() <= 90.0
    assert lower <= 0.0 <= upper or lower > -10.0


@pytest.mark.parametrize(
    "build_panel",
    [
        lambda: ViolinPanel([], []),  # no category
        lambda: ViolinPanel([np.arange(3.0)], ["a", "b"]),  # labels of another length
        lambda: ViolinPanel([np.arange(3.0)], ["a"], series_labels=("x", "y")),  # halves unnamed
        lambda: ViolinPanel([np.arange(3.0)], ["a"], second_values=[]),  # categories differ
        lambda: ViolinPanel([np.array([0.0, 1.0])], ["a"], y_scale="log"),  # zero on a log axis
        lambda: ViolinPanel([np.arange(3.0)], ["a"], y_scale="cubic"),  # type: ignore[arg-type]
        lambda: StripPanel([np.array([np.nan])], ["a"]),  # no finite value
    ],
)
def test_distribution_panels_reject_inconsistent_input(build_panel: Callable[[], object]) -> None:
    with pytest.raises(ValueError):
        build_panel()


def test_the_symlog_locator_drops_the_ticks_in_the_linear_region_but_keeps_zero() -> None:
    figure = Figure()
    axis = figure.subplots()
    axis.set_yscale("symlog", linthresh=0.03)
    locator = SymlogLocatorWithoutCrowdedTicks(axis.yaxis.get_transform(), 0.03)

    ticks = locator.tick_values(-50.0, 50.0)

    # 0.01 and -0.01 lie in the linear region, which reaches to 0.03
    assert 0.0 in ticks
    assert 0.01 not in ticks
    assert -0.01 not in ticks
    assert {0.1, 1.0, 10.0} <= set(ticks)
    assert {-0.1, -1.0, -10.0} <= set(ticks)


def test_the_symlog_locator_follows_the_limits_of_the_axis() -> None:
    figure = Figure()
    axis = figure.subplots()
    axis.set_yscale("symlog", linthresh=0.03)
    locator = SymlogLocatorWithoutCrowdedTicks(axis.yaxis.get_transform(), 0.03)

    narrow = locator.tick_values(-2.0, 2.0)

    assert np.max(np.abs(narrow)) <= 10.0
    assert 100.0 not in narrow


@pytest.mark.parametrize("largest_value", [1e8, 1e12])
def test_the_symlog_locator_labels_every_few_decades_when_there_are_many(
    largest_value: float,
) -> None:
    figure = Figure()
    axis = figure.subplots()
    axis.set_yscale("symlog", linthresh=1e-3)
    locator = SymlogLocatorWithoutCrowdedTicks(axis.yaxis.get_transform(), 1e-3)

    ticks = locator.tick_values(-largest_value, largest_value)

    for side in (ticks[ticks > 0], -ticks[ticks < 0][::-1]):
        exponents = np.round(np.log10(side)).astype(int)
        # More than eight decades on a side are thinned out, evenly spaced, and never emptied
        assert 2 <= exponents.size <= 8
        assert len(set(np.diff(exponents))) == 1
    assert 0.0 in ticks
    np.testing.assert_array_equal(ticks, np.sort(ticks))

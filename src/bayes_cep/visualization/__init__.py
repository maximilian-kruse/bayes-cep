"""Plotting utilities for the results of runs and for the exploration notebooks.

Plotting needs `pyvista` off-screen rendering and `matplotlib`, which a cluster node may lack, so
nothing here is imported by the runs themselves: it is imported only by the separate report step
(`Run.report`). The utilities take arrays and paths, never run configurations, and they are named
after the type of plot, not after what is plotted: the meaning comes from the labels and reference
lines that the caller passes. What to plot for which run type is decided in the `report` method of
that run in `runs/`. The notebooks use the same functions, so they hold no plotting code of their
own: a plot of panels with the path `None` returns the figure for display, and
`plot_fields` without a path opens an interactive view.

Modules:
    plot_style: `PlotStyle`, the colors and sizes of the matplotlib plots (seaborn-like, without
        seaborn).
    plot_labels: Axis labels and titles in the notation of the documentation (symbols of
        the prior parameters, the noise variance, the parameter, ...), defined once.
    panel_plots: The grid of panels that `plot_panels` writes, and the `Panel` they all provide.
    line_plots: Panels of lines.
    scatter_plots: Scatter panels.
    histogram_plots: Histogram panels.
    distribution_plots: Panels of the distribution of values per category (violins, strips).
    heatmap_plots: Heatmap panels over a grid of two variables, also as a table of results.
    mesh_plots: Fields on the mesh (`FieldPanel`, `plot_fields`), shown in an interactive window or
        written to an image file.
"""

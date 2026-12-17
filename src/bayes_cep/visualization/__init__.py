"""Generic plotting utilities for the results of runs.

Plotting needs `pyvista` off-screen rendering and `matplotlib`, which a cluster node may lack, so
nothing here is imported by the runs themselves: it is imported only by the separate report step
(`Run.report`). The utilities take arrays and paths, never run configurations; what to plot for
which run type is decided in the `report` method of that run in `single_runs/`.

Modules:
    mesh_plots: Fields on the mesh (`FieldPanel`, `plot_fields`), shown in an interactive window or
        written to an image file.
    curve_plots: Line plots, e.g. autocorrelation functions and optimization histories.
    summary_plots: Plots that summarize a whole study: heatmaps over parameters and loss maps.
"""

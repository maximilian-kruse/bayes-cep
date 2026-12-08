r"""Postprocess MCMC chains that did not finish, capped at a number of samples.

A chain that hit the time limit leaves its samples in `results/samples.zarr` (the store grows with
every flush) but no summary, diagnostics or metrics, and its state is not `done`, so neither
`report` nor `scripts/pool_mcmc_chains.py` use it. This script computes, from the first
`--max-samples` samples of every run, what the end of a run would have computed, with the same
functions and the burn-in and `max_lag` of the run's `config.json`:

- `<run>/capped_<N>/results/`: `PosteriorSummary` and `ChainDiagnostics` files (the format of a
  finished run), for all vertices, `nan` at the unused ones;
- `<run>/capped_<N>/metrics.json`: the metrics the plots need, and the number of samples used;
- with `--plots`, `<run>/capped_<N>/plots/` (needs the mesh and the plotting packages);
- with `--plots-only`, only the plots, from the files of an earlier call. Copy the small
  `capped_<N>` directories (no samples) to a machine with the mesh, and plot there.

The status, the metrics and the samples of the run are not touched. A run that wrote fewer than
`--max-samples` samples uses all it has; the number used is in `metrics.json`. Use the same cap
for every chain you compare or pool.

Usage: python scripts/postprocess_truncated_chains.py --max-samples 4800 [--plots | --plots-only]
           RUN_DIR [RUN_DIR ...]
"""

import argparse
import json
from pathlib import Path

import numpy as np
from ls_bayesian.mcmc.storage import SampleStore, open_zarr_samples

from bayes_cep.mcmc.builder import SAMPLE_STORE_NAME
from bayes_cep.statistics.axial_diagnostics import (
    compute_axial_autocorrelation,
    compute_axial_effective_sample_size,
)
from bayes_cep.statistics.axial_statistics import (
    compute_axial_mean_and_variance,
    compute_standard_deviation_degrees,
)
from bayes_cep.statistics.vertex_selection import ColumnSelectedSampleStore, scatter_to_vertices
from single_runs.inference import load_used_vertex_mask
from single_runs.mcmc import ChainDiagnostics, PosteriorSummary
from single_runs.mcmc_stored_laplace import StoredLaplaceMcmcRun


# ==================================================================================================
class CappedSampleStore:
    """The first `num_samples` rows of a sample store; nothing is copied."""

    def __init__(self, base: SampleStore, num_samples: int) -> None:
        self._base = base
        self.shape = (num_samples, base.shape[1])

    def __getitem__(self, key: slice, /) -> np.ndarray:
        start, stop, step = key.indices(self.shape[0])
        return self._base[start:stop:step]


# ==================================================================================================
def postprocess_run(run_dir: Path, max_samples: int, output_name: str) -> Path:
    """Summary, diagnostics and metrics of the first `max_samples` samples of a run."""
    run = StoredLaplaceMcmcRun(
        StoredLaplaceMcmcRun.config_type.from_json_dict(
            json.loads((run_dir / "config.json").read_text())
        )
    )
    config = run.config
    settings = config.diagnostics
    chain = open_zarr_samples(run_dir / "results" / SAMPLE_STORE_NAME)
    num_written, num_vertices = chain.shape
    num_used = min(max_samples, num_written)
    num_kept = num_used - settings.burn_in
    if num_kept < 2 * settings.max_lag + 2:
        raise ValueError(
            f"{run_dir}: {num_used} samples leave {num_kept} after the burn-in, too few for "
            f"max_lag {settings.max_lag} (the chain is split into two halves)."
        )
    print(f"{run_dir.name}: {num_written} samples written, using {num_used}")

    used_indices = np.flatnonzero(load_used_vertex_mask(config.problem))
    capped = CappedSampleStore(chain, num_used)
    selected = ColumnSelectedSampleStore(capped, used_indices)

    axial_mean, axial_variance = compute_axial_mean_and_variance(selected, settings.burn_in)
    result = compute_axial_effective_sample_size(selected, settings.max_lag, settings.burn_in)
    summary = PosteriorSummary(
        axial_mean=scatter_to_vertices(axial_mean, used_indices, num_vertices),
        axial_variance=scatter_to_vertices(axial_variance, used_indices, num_vertices),
    )
    indices = np.array(settings.plotted_components, dtype=np.int64)
    traces = np.asarray(chain.get_orthogonal_selection((slice(None), indices)))[:num_used]
    diagnostics = ChainDiagnostics(
        effective_sample_size=scatter_to_vertices(
            result.effective_sample_size, used_indices, num_vertices
        ),
        integrated_autocorrelation_time=scatter_to_vertices(
            result.integrated_autocorrelation_time, used_indices, num_vertices
        ),
        truncated=scatter_to_vertices(result.truncated, used_indices, num_vertices, fill_value=False),
        component_indices=indices,
        component_traces=traces,
        component_autocorrelation=compute_axial_autocorrelation(
            traces, settings.max_lag, settings.burn_in
        ),
    )
    output = run_dir / output_name
    results_dir = output / "results"
    results_dir.mkdir(parents=True, exist_ok=True)
    summary.save(results_dir)
    diagnostics.save(results_dir)
    std_degrees = compute_standard_deviation_degrees(summary.axial_variance)[used_indices]
    metrics = {
        "num_samples_used": num_used,
        "num_samples_written": num_written,
        "burn_in": settings.burn_in,
        "max_lag": settings.max_lag,
        "posterior_std_mean_deg": float(np.mean(std_degrees)),
        "posterior_std_max_deg": float(np.max(std_degrees)),
        "effective_sample_size_min": float(np.nanmin(result.effective_sample_size)),
        "effective_sample_size_median": float(np.nanmedian(result.effective_sample_size)),
        "autocorrelation_time_median": float(
            np.nanmedian(result.integrated_autocorrelation_time)
        ),
        "autocorrelation_time_max": float(np.nanmax(result.integrated_autocorrelation_time)),
        "fraction_truncated": float(result.truncated.mean()),
        "num_used_vertices": int(used_indices.size),
    }
    (output / "metrics.json").write_text(json.dumps(metrics, indent=2))
    print(
        f"  ESS min {metrics['effective_sample_size_min']:.1f}, median "
        f"{metrics['effective_sample_size_median']:.1f}, tau max "
        f"{metrics['autocorrelation_time_max']:.1f}, truncated "
        f"{100 * metrics['fraction_truncated']:.1f} %"
    )
    return output


# ==================================================================================================
def plot_run(run_dir: Path, output_name: str) -> None:
    """Plots of the files of an earlier call."""
    output = run_dir / output_name
    run = StoredLaplaceMcmcRun(
        StoredLaplaceMcmcRun.config_type.from_json_dict(
            json.loads((run_dir / "config.json").read_text())
        )
    )
    metrics = json.loads((output / "metrics.json").read_text())
    run.render_report(output / "plots", output / "results", metrics)
    print(f"{run_dir.name}: plots in {output / 'plots'}")


# ==================================================================================================
def main() -> None:
    """Postprocess the given runs."""
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("run_dirs", nargs="+", type=Path, help="Run directories.")
    parser.add_argument("--max-samples", type=int, required=True, help="Samples used per chain.")
    parser.add_argument("--plots", action="store_true", help="Also write the plots.")
    parser.add_argument("--plots-only", action="store_true", help="Only plots, no computation.")
    arguments = parser.parse_args()
    name = f"capped_{arguments.max_samples}"
    for run_dir in arguments.run_dirs:
        if not arguments.plots_only:
            postprocess_run(run_dir, arguments.max_samples, name)
        if arguments.plots or arguments.plots_only:
            plot_run(run_dir, name)


if __name__ == "__main__":
    main()

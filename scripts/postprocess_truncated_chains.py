r"""Postprocess MCMC chains that did not finish, capped at a number of samples.

A chain that hit the time limit leaves its samples in `results/samples.zarr` (the store grows with
every flush) but no summary, diagnostics or metrics, and its state is not `done`, so neither
`report` nor `scripts/postprocess_mcmc_study.py` use it. This script computes, from the first
`--max-samples` samples of every run, what the end of a run would have computed, with the same
functions and the burn-in and `max_lag` of the run's `config.json`:

- `<run>/capped_<N>/results/`: `PosteriorSummary` and `ChainDiagnostics` files (the format of a
  finished run), for all vertices;
- `<run>/capped_<N>/metrics.json`: the metrics the plots need, and the number of samples used;
- with `--plots`, `<run>/capped_<N>/plots/` (needs the mesh and the plotting packages);
- with `--plots-only`, only the plots, from the files of an earlier call. Copy the small
  `capped_<N>` directories (no samples) to a machine with the mesh, and plot there.

The status, the metrics and the samples of the run are not touched. A run that wrote fewer than
`--max-samples` samples uses all it has; the number used is in `metrics.json`. Use the same cap
for every chain you compare or pool.

Usage: pixi run python scripts/postprocess_truncated_chains.py --max-samples 4800
           [--plots | --plots-only] RUN_DIR [RUN_DIR ...]
"""

import argparse
import json
from pathlib import Path

import numpy as np
from ls_bayesian.mcmc.storage import ZarrStorage
from pystuds.directories import RunDirectory

from bayes_cep.mcmc.builder import SAMPLE_STORE_NAME
from runs.run_types.mcmc import (
    McmcRun,
    McmcRunConfig,
    compute_chain_diagnostics,
    compute_posterior_summary,
)
from runs.shared.project import PROJECT


def load_run(run_dir: Path) -> McmcRun:
    """The MCMC run of a run directory, rebuilt from its recorded configuration."""
    config = McmcRunConfig.from_json_dict(RunDirectory(run_dir).read_config())
    return McmcRun(config, PROJECT, write_to_console=False)


def postprocess_run(run_dir: Path, max_samples: int, output_name: str) -> Path:
    """Summary, diagnostics and metrics of the first `max_samples` samples of a run.

    The samples are read into memory (`max_samples` times the number of vertices doubles).
    """
    settings = load_run(run_dir).config.diagnostics
    store = ZarrStorage.open_samples(run_dir / "results" / SAMPLE_STORE_NAME)
    num_written = store.shape[0]
    num_used = min(max_samples, num_written)
    num_kept = num_used - settings.burn_in
    if num_kept < 2 * settings.max_lag + 2:
        raise ValueError(
            f"{run_dir}: {num_used} samples leave {num_kept} after the burn-in, too few for "
            f"max_lag {settings.max_lag} (the chain is split into two halves)."
        )
    print(f"{run_dir.name}: {num_written} samples written, using {num_used}")

    chain = np.asarray(store[:num_used], dtype=np.float64)
    summary = compute_posterior_summary(chain, settings.burn_in, block_size=chain.shape[0])
    diagnostics = compute_chain_diagnostics(chain, settings)
    output = run_dir / output_name
    results_dir = output / "results"
    results_dir.mkdir(parents=True, exist_ok=True)
    summary.save(results_dir)
    diagnostics.save(results_dir)
    std_degrees = np.degrees(summary.axial_std)
    effective_sample_size = diagnostics.effective_sample_size
    metrics = {
        "num_samples_used": num_used,
        "num_samples_written": num_written,
        "burn_in": settings.burn_in,
        "max_lag": settings.max_lag,
        "posterior_std_mean_deg": float(np.mean(std_degrees)),
        "posterior_std_max_deg": float(np.max(std_degrees)),
        "effective_sample_size_min": float(np.nanmin(effective_sample_size)),
        "effective_sample_size_median": float(np.nanmedian(effective_sample_size)),
        "autocorrelation_time_median": float(np.nanmedian(diagnostics.autocorrelation_time)),
        "autocorrelation_time_max": float(np.nanmax(diagnostics.autocorrelation_time)),
    }
    (output / "metrics.json").write_text(json.dumps(metrics, indent=2))
    print(
        f"  ESS min {metrics['effective_sample_size_min']:.1f}, median "
        f"{metrics['effective_sample_size_median']:.1f}, tau max "
        f"{metrics['autocorrelation_time_max']:.1f}"
    )
    return output


def plot_run(run_dir: Path, output_name: str) -> None:
    """Plots of the files of an earlier call."""
    output = run_dir / output_name
    metrics = json.loads((output / "metrics.json").read_text())
    load_run(run_dir).render_report(output / "plots", output / "results", metrics)
    print(f"{run_dir.name}: plots in {output / 'plots'}")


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

r"""Compare the samplers of one or more MCMC studies over the step width, and pool their chains.

Reads `<study>/summary/run_table.csv` (written by `bcep-study collect`) of every given study
and writes into the `summary/` directory of the first one:

- `mcmc_metrics_summary.csv`: for every study, algorithm and step width, the mean, minimum and
  maximum over the chain seeds of every metric in `METRICS`, and the number of runs.
- `mcmc_step_width_comparison.pdf`: one panel per metric against the step width (logarithmic),
  one line per algorithm and study (the mean over the seeds, with the range as a band); give a
  study of plain chains (`approximation` `None`) and one with a Laplace approximation together to
  compare the preconditioned samplers with the plain ones.

Second, the chains that differ only by their seed (the same study, algorithm and step width, at
least two of them) are pooled into one posterior summary of the fiber-angle field, in
`pooled/<study>_<algorithm>_<step width>/` of the first study. A production result is the posterior
of many chains together, not of one. Per group the script writes:

- `pooled_axial_mean.npy`, `pooled_axial_variance.npy`: per vertex, the axial mean and variance of
  all samples after the burn-in of every chain (the mean resultant of the doubled angles, pooled
  with the number of samples of each chain; see `bayes_cep.statistics.axial_statistics`).
- `rhat_summary.npy`: a between/within estimate $\sqrt{1 + B/W}$ per vertex from the axial means and
  variances of the chains, with $B$ the variance of the chain means about the pooled mean and $W$
  the mean axial variance. It needs no samples and approximates the split R-hat for concentrated
  posteriors.
- `effective_sample_size_sum.npy`: the sum of the effective sample sizes of the chains (from the
  runs); a pooled ESS if the chains agree, i.e. the R-hat is close to 1.
- with `--samples`, which streams the Zarr stores of the chains: `rhat_split.npy` (the split R-hat
  of $s = \sin(2(\theta - \mu))$ with $\mu$ the pooled mean, from the first and the last
  `min length / 2` samples of every chain), `interval_lower.npy` and `interval_upper.npy` (the
  equal-tailed credible interval of the angle at the level `--level`, from every `--thinning`-th
  sample, about the pooled mean on the branch $(-\pi/2, \pi/2]$ of the deviation).
- `pooled_summary.json`: the number of chains and samples, the quantiles of the R-hats and ESS, the
  error metrics of the pooled axial mean against the ground truth of the data of the runs (per
  vertex, not per simplex; `bayes_cep.statistics.axial_error_metrics`) and, with `--samples`, the
  fraction of vertices whose interval contains the truth.

Only runs in the state `done` are used. Chains may differ in length and burn-in. The posterior of
one chain is a sample of the same distribution only if the chains agree: look at the R-hat first.
The metrics of the comparison are those of the run (`acceptance_rate`, effective sample size per
second, autocorrelation time), which makes the comparison between the plain and the preconditioned
run fair only if the chains have the same length.

Usage: pixi run python scripts/postprocess_mcmc_study.py [--samples] [--level 0.9] [--thinning 10]
           STUDY_DIR [STUDY_DIR ...]
"""

import argparse
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from ls_bayesian.mcmc.storage import ZarrStorage
from pystuds.directories import RunDirectory, RunState, StudyDirectory

from bayes_cep.mcmc.builder import SAMPLE_STORE_NAME
from bayes_cep.statistics.axial_error_metrics import compute_axial_error_metrics
from bayes_cep.statistics.axial_statistics import compute_axial_data_diff
from bayes_cep.visualization.line_plots import Line, LinePanel
from bayes_cep.visualization.panel_plots import plot_panels
from runs.run_types.mcmc import ChainDiagnostics
from runs.shared.posterior_summary import PosteriorSummary
from runs.shared.preprocessed_data import PreprocessedData
from runs.shared.project import PROJECT

# (column, axis label, logarithmic axis)
METRICS = (
    ("acceptance_rate", "acceptance rate", False),
    ("effective_sample_size_min", "minimum effective sample size", True),
    ("effective_sample_size_per_second_min", "minimum effective sample size per second", True),
    ("autocorrelation_time_max", "maximum autocorrelation time [samples]", True),
)
ESS_FILE = ChainDiagnostics.FILE_NAMES["effective_sample_size"]
MEAN_FILE = PosteriorSummary.FILE_NAMES["axial_mean"]
STD_FILE = PosteriorSummary.FILE_NAMES["axial_std"]
GROUND_TRUTH_FILE = PreprocessedData.FILE_NAMES["ground_truth"]
BLOCK_SIZE = 200
RHAT_THRESHOLDS = (1.01, 1.05, 1.1)


def main() -> None:
    arguments = _parse_arguments()
    tables = {}
    for study_dir in arguments.study_dirs:
        study = StudyDirectory(study_dir)
        table = pd.read_csv(study.summary_dir / "run_table.csv")
        done = table[table["state"] == "done"]
        if done.empty:
            raise SystemExit(f"No finished run in {study_dir}.")
        tables[study_dir.name] = _add_sampler_columns(study, done)
    summary_dir = StudyDirectory(arguments.study_dirs[0]).summary_dir

    summary = _summarize(tables)
    summary.to_csv(summary_dir / "mcmc_metrics_summary.csv", index=False)

    panels = []
    for column, label, logarithmic in METRICS:
        lines = []
        for (study_name, algorithm), group in summary.groupby(["study", "algorithm"]):
            group = group.sort_values("step_width")
            lines.append(
                Line(
                    group["step_width"].to_numpy(),
                    group[f"{column}_mean"].to_numpy(),
                    f"{study_name}: {algorithm}",
                    "o-",
                    band=(group[f"{column}_min"].to_numpy(), group[f"{column}_max"].to_numpy()),
                )
            )
        panels.append(
            LinePanel(lines, x_label="step width", y_label=label, log_x=True, log_y=logarithmic)
        )
    plot_panels(
        panels, summary_dir / "mcmc_step_width_comparison.pdf", max_num_columns=len(METRICS)
    )
    print(f"Wrote the summary to {summary_dir}.")

    for (study_name, algorithm, step_width), group in _group_by_seed(tables):
        _pool_group(
            group, summary_dir / "pooled" / f"{study_name}_{algorithm}_{step_width:g}", arguments
        )


def _parse_arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument(
        "study_dirs", type=Path, nargs="+", help="The directories of the studies to compare."
    )
    parser.add_argument(
        "--samples",
        action="store_true",
        help="Stream the chains for the split R-hat and the interval.",
    )
    parser.add_argument("--level", type=float, default=0.9, help="Credible level of the interval.")
    parser.add_argument("--thinning", type=int, default=10, help="Thinning of the interval.")
    return parser.parse_args()


def _add_sampler_columns(study: StudyDirectory, table: pd.DataFrame) -> pd.DataFrame:
    """Add the algorithm and the step width, read from the configuration of every run.

    The run table lists only swept parameters, and the algorithm is the type of the settings of the
    sampler, so a study that sweeps it sweeps the whole object.
    """
    samplers = [study.run_directory(run_id).read_config()["sampler"] for run_id in table["run_id"]]
    return table.assign(
        algorithm=[sampler["__type__"].removesuffix("Settings").upper() for sampler in samplers],
        step_width=[float(sampler["step_width"]) for sampler in samplers],
        run_dir=[study.run_directory(run_id).path for run_id in table["run_id"]],
    )


def _summarize(tables: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """Mean, minimum and maximum over the seeds of the metrics, per study, algorithm and width."""
    rows = []
    for study_name, table in tables.items():
        for (algorithm, step_width), group in table.groupby(["algorithm", "step_width"]):
            row = {
                "study": study_name,
                "algorithm": algorithm,
                "step_width": float(step_width),
                "num_runs": len(group),
            }
            for column, _, _ in METRICS:
                row[f"{column}_mean"] = group[column].mean()
                row[f"{column}_min"] = group[column].min()
                row[f"{column}_max"] = group[column].max()
            rows.append(row)
    return pd.DataFrame(rows)


# ==================================================================================================
@dataclass(frozen=True)
class ChainSummary:
    """What a finished run records about its chain.

    Attributes:
        run_dir (Path): The run directory.
        config (dict): The configuration of the run, as stored.
        num_kept (int): Number of samples after the burn-in.
        burn_in (int): Number of samples discarded.
        axial_mean (np.ndarray): Axial mean per vertex, shape `(V,)`.
        axial_variance (np.ndarray): Axial variance per vertex, shape `(V,)`.
        effective_sample_size (np.ndarray): Effective sample size per vertex, shape `(V,)`.
    """

    run_dir: Path
    config: dict
    num_kept: int
    burn_in: int
    axial_mean: np.ndarray
    axial_variance: np.ndarray
    effective_sample_size: np.ndarray

    @property
    def store_path(self) -> Path:
        """The Zarr store of the chain."""
        return self.run_dir / "results" / SAMPLE_STORE_NAME


def read_chain_summary(run_dir: Path) -> ChainSummary | None:
    """The summary of a run, or `None` if it is not in the state `done`."""
    directory = RunDirectory(run_dir)
    if directory.read_state() != RunState.DONE:
        return None
    config = directory.read_config()
    burn_in = int(config["diagnostics"]["burn_in"])
    results = run_dir / "results"
    return ChainSummary(
        run_dir=run_dir,
        config=config,
        num_kept=int(config["num_samples"]) - burn_in,
        burn_in=burn_in,
        axial_mean=np.load(results / MEAN_FILE),
        axial_variance=np.load(results / STD_FILE) ** 2,
        effective_sample_size=np.load(results / ESS_FILE),
    )


def wrap_deviation(angle: np.ndarray, reference: np.ndarray) -> np.ndarray:
    r"""The axial deviation $\frac12\arg e^{2i(\theta - \mu)}\in(-\pi/2, \pi/2]$."""
    return 0.5 * np.angle(np.exp(2j * (angle - reference)))


def pool_summaries(
    chains: list[ChainSummary],
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    r"""Pool the axial means and variances of chains.

    The mean resultant of the doubled angles of a chain is $R e^{2i\mu}$ with $R = e^{-2\sigma^2}$
    (the axial variance is $\sigma^2 = -\frac12\ln R$); the pooled one is the mean of these,
    weighted by the number of samples.

    Args:
        chains (list[ChainSummary]): The chains, at least one.

    Returns:
        tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]: The pooled axial mean and variance,
            the between/within R-hat estimate $\sqrt{1 + B/W}$ and the sum of the effective sample
            sizes, each of shape `(V,)`.
    """
    weights = np.array([chain.num_kept for chain in chains], dtype=float)
    weights /= weights.sum()
    resultants = np.stack(
        [np.exp(-2.0 * chain.axial_variance) * np.exp(2j * chain.axial_mean) for chain in chains]
    )
    pooled = np.tensordot(weights, resultants, axes=1)
    pooled_mean = 0.5 * np.angle(pooled)
    pooled_variance = -0.5 * np.log(np.maximum(np.abs(pooled), 1e-300))
    deviations = np.stack([wrap_deviation(chain.axial_mean, pooled_mean) for chain in chains])
    variances = np.stack([chain.axial_variance for chain in chains])
    if len(chains) > 1:
        between = np.tensordot(weights, deviations**2, axes=1)
        within = np.tensordot(weights, variances, axes=1)
        rhat = np.sqrt(1.0 + between / np.maximum(within, 1e-12))
    else:
        rhat = np.full(pooled_mean.shape, np.nan)
    effective = np.sum([chain.effective_sample_size for chain in chains], axis=0)
    return pooled_mean, pooled_variance, rhat, effective


def stream_chains(
    chains: list[ChainSummary],
    pooled_mean: np.ndarray,
    thinning: int,
    level: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    r"""Split R-hat and credible interval from the samples of the chains.

    $s = \sin(2(\theta - \mu))$ with $\mu$ the pooled axial mean; every chain contributes its first
    and its last `min length // 2` samples (after the burn-in) as two chains to the R-hat of
    Gelman and Rubin. The interval is the equal-tailed quantile interval of the axial deviation
    $\theta - \mu$ of every `thinning`-th sample of all chains, added to $\mu$.

    Args:
        chains (list[ChainSummary]): The chains, at least one.
        pooled_mean (np.ndarray): Pooled axial mean, shape `(V,)`.
        thinning (int): Every `thinning`-th sample enters the interval.
        level (float): Credible level in $(0, 1)$.

    Returns:
        tuple[np.ndarray, np.ndarray, np.ndarray]: The split R-hat and the lower and upper end of
            the interval, each of shape `(V,)`.
    """
    half = min(chain.num_kept for chain in chains) // 2
    num_vertices = pooled_mean.size
    sums = np.zeros((len(chains), 2, num_vertices))
    squares = np.zeros((len(chains), 2, num_vertices))
    thinned = []
    for position, chain in enumerate(chains):
        store = ZarrStorage.open_samples(chain.store_path)
        kept = store.shape[0] - chain.burn_in
        for start in range(0, kept, BLOCK_SIZE):
            stop = min(start + BLOCK_SIZE, kept)
            block = np.asarray(store[chain.burn_in + start : chain.burn_in + stop])
            deviation = wrap_deviation(block, pooled_mean)
            sine = np.sin(2.0 * deviation)
            rows = np.arange(start, stop)
            for part, selected in enumerate(
                (rows < half, rows >= kept - half)
            ):  # first and last half samples
                if selected.any():
                    sums[position, part] += sine[selected].sum(axis=0)
                    squares[position, part] += (sine[selected] ** 2).sum(axis=0)
            keep = (rows % thinning) == 0
            thinned.append(deviation[keep].astype(np.float32))
    means = sums / half
    variances = (squares - half * means**2) / (half - 1)
    means = means.reshape(-1, num_vertices)
    within = variances.reshape(-1, num_vertices).mean(axis=0)
    between = half * means.var(axis=0, ddof=1)
    rhat = np.sqrt(((half - 1) / half * within + between / half) / np.maximum(within, 1e-300))
    deviations = np.concatenate(thinned)
    tail = 0.5 * (1.0 - level)
    lower, upper = np.quantile(deviations, [tail, 1.0 - tail], axis=0)
    return rhat, pooled_mean + lower, pooled_mean + upper


def _quantiles(values: np.ndarray) -> dict[str, float]:
    finite = values[np.isfinite(values)]
    if finite.size == 0:
        return {}
    return {
        "min": float(finite.min()),
        "p10": float(np.percentile(finite, 10)),
        "median": float(np.median(finite)),
        "p90": float(np.percentile(finite, 90)),
        "p99": float(np.percentile(finite, 99)),
        "max": float(finite.max()),
    }


def _group_by_seed(
    tables: dict[str, pd.DataFrame],
) -> list[tuple[tuple[str, str, float], pd.DataFrame]]:
    """The runs of every study, algorithm and step width; groups of a single chain are left out."""
    groups = []
    for study_name, table in tables.items():
        for (algorithm, step_width), group in table.groupby(["algorithm", "step_width"]):
            if len(group) < 2:
                print(f"{study_name}: {algorithm} at {step_width:g} has one chain, not pooled.")
                continue
            groups.append(((study_name, algorithm, float(step_width)), group))
    return groups


def _pool_group(group: pd.DataFrame, output: Path, arguments: argparse.Namespace) -> None:
    """Pool the chains of the runs of `group` and write the arrays and the summary to `output`."""
    summaries = [read_chain_summary(Path(run_dir)) for run_dir in group["run_dir"]]
    chains = [summary for summary in summaries if summary is not None]
    output.mkdir(parents=True, exist_ok=True)

    mean, variance, rhat_summary, effective = pool_summaries(chains)
    arrays = {
        "pooled_axial_mean": mean,
        "pooled_axial_variance": variance,
        "rhat_summary": rhat_summary,
        "effective_sample_size_sum": effective,
    }
    summary: dict = {
        "num_chains": len(chains),
        "num_samples": int(sum(chain.num_kept for chain in chains)),
        "rhat_summary": _quantiles(rhat_summary),
        "effective_sample_size_sum": _quantiles(effective),
    }
    for threshold in RHAT_THRESHOLDS:
        summary[f"fraction_rhat_summary_above_{threshold}"] = float(
            np.mean(rhat_summary > threshold)
        )

    lower = upper = None
    if arguments.samples:
        rhat, lower, upper = stream_chains(chains, mean, arguments.thinning, arguments.level)
        arrays |= {"rhat_split": rhat, "interval_lower": lower, "interval_upper": upper}
        summary["rhat_split"] = _quantiles(rhat)
        for threshold in RHAT_THRESHOLDS:
            summary[f"fraction_rhat_split_above_{threshold}"] = float(np.mean(rhat > threshold))
        width = wrap_deviation(upper, lower)
        summary["interval_width_deg"] = _quantiles(np.degrees(np.abs(width)))

    data_dir = PROJECT.resolve_path(Path(chains[0].config["problem"]["data_dir"]))
    truth = np.load(data_dir / GROUND_TRUTH_FILE)
    summary["error_of_pooled_mean"] = compute_axial_error_metrics(
        compute_axial_data_diff(mean, truth)
    )
    if lower is not None and upper is not None:
        offset = wrap_deviation(truth, mean)
        covered = (offset >= wrap_deviation(lower, mean)) & (offset <= wrap_deviation(upper, mean))
        summary["interval_coverage_of_truth"] = float(np.mean(covered))

    for name, array in arrays.items():
        np.save(output / f"{name}.npy", array)
    (output / "pooled_summary.json").write_text(json.dumps(summary, indent=2))
    print(f"Pooled {len(chains)} chains into {output}.")


if __name__ == "__main__":
    main()

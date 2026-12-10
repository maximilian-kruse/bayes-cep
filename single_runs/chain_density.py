r"""Negative log posterior along a stored MCMC chain.

The PHMC runs store the states of the chain, not the value of the posterior at them. This run
evaluates the two parts of the negative log posterior, the likelihood cost $\Phi(F(m))$ and the prior
cost $R(m)$, at every `thinning`-th state of a finished chain after the burn-in (one forward solve
per state). It answers: are the chains in the same region of the posterior (the same level of
$J = \Phi + R$), or does one of them sit in a state of different weight, e.g. a second mode or a
metastable region that other chains do not visit?

Classes:
    ChainDensityRunConfig: The chain and the posterior it samples.
    ChainDensityResults: The arrays the run writes.
    ChainDensityRun: The evaluation run.
"""

import time
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import ClassVar, override

import numpy as np
from ls_bayesian.common.logging import BaseLogger
from ls_bayesian.mcmc.storage import open_zarr_samples

from bayes_cep.run.config import RunConfig
from bayes_cep.run.directories import ArrayRecord, resolve_repository_path
from bayes_cep.run.progress import StepReporter
from bayes_cep.run.template import Metrics, Run
from single_runs.inference import InferenceProblemConfig, assemble_posterior_components


# ==================================================================================================
@dataclass(frozen=True)
class ChainDensityRunConfig(RunConfig):
    """The chain and the posterior it samples.

    Attributes:
        problem (InferenceProblemConfig): The posterior the chain samples.
        chain_path (Path): The Zarr store (`samples.zarr`) of an MCMC run of `problem`, read to the
            end of the store (a chain cut by the time limit holds the samples written before it).
        burn_in (int): Number of samples discarded from the start of the chain.
        thinning (int): Every `thinning`-th sample after the burn-in is evaluated.
    """

    problem: InferenceProblemConfig
    chain_path: Path
    burn_in: int
    thinning: int

    def __post_init__(self) -> None:
        if self.burn_in < 0 or self.thinning < 1:
            raise ValueError(
                f"burn_in must be non-negative and thinning positive, got {self.burn_in} and "
                f"{self.thinning}."
            )


# ==================================================================================================
@dataclass(frozen=True)
class ChainDensityResults(ArrayRecord):
    r"""The arrays a density run writes; $N$ is the number of evaluated states.

    Attributes:
        sample_indices (np.ndarray): Index in the store of every evaluated state, shape `(N,)`.
        likelihood_cost (np.ndarray): $\Phi(F(m))$ at the states, shape `(N,)`.
        prior_cost (np.ndarray): $R(m)$ at the states, shape `(N,)`.
    """

    FILE_NAMES: ClassVar[Mapping[str, str]] = {
        "sample_indices": "sample_indices.npy",
        "likelihood_cost": "likelihood_cost.npy",
        "prior_cost": "prior_cost.npy",
    }

    sample_indices: np.ndarray
    likelihood_cost: np.ndarray
    prior_cost: np.ndarray


_FILES = ChainDensityResults.FILE_NAMES  # the names of the result files, defined once there


# ==================================================================================================
class ChainDensityRun(Run[ChainDensityRunConfig]):
    """Evaluate the negative log posterior along a stored chain."""

    config_type = ChainDensityRunConfig
    name = "chain-density"
    outputs = {
        f"results/{_FILES['sample_indices']}": "Store index of every evaluated state.",
        f"results/{_FILES['likelihood_cost']}": "Likelihood cost at the evaluated states.",
        f"results/{_FILES['prior_cost']}": "Prior cost at the evaluated states.",
    }

    # ----------------------------------------------------------------------------------------------
    @override
    def input_files(self) -> list[Path]:
        # The chain is a directory (a Zarr store) and not hashed.
        return self.config.problem.input_files()

    # ----------------------------------------------------------------------------------------------
    @override
    def report(self, run_dir: Path) -> None:
        """No plots: the arrays are compared across the runs of a study."""

    # ----------------------------------------------------------------------------------------------
    @override
    def _execute(self, run_dir: Path, logger: BaseLogger) -> Metrics:
        config = self.config
        steps = StepReporter(logger)
        assembled = assemble_posterior_components(config.problem, steps, logger)
        log_posterior = assembled.components.to_log_posterior()

        chain = open_zarr_samples(resolve_repository_path(config.chain_path))
        num_samples = chain.shape[0]
        indices = np.arange(config.burn_in, num_samples, config.thinning)
        if indices.size == 0:
            raise ValueError(
                f"The chain has {num_samples} samples, none after the burn-in {config.burn_in}."
            )
        likelihood_cost = np.empty(indices.size)
        prior_cost = np.empty(indices.size)
        start = time.perf_counter()
        with steps.step(f"Evaluating {indices.size} of {num_samples} samples"):
            for position, index in enumerate(indices):
                state = np.asarray(chain[int(index) : int(index) + 1])[0].astype(np.float64)
                likelihood_cost[position] = log_posterior.evaluate_likelihood_cost(state)
                prior_cost[position] = log_posterior.evaluate_prior_cost(state)
                if (position + 1) % 50 == 0:
                    logger.info(
                        f"      {position + 1} of {indices.size}, mean cost "
                        f"{np.mean(likelihood_cost[: position + 1] + prior_cost[: position + 1]):.1f}"
                    )
        seconds = time.perf_counter() - start

        ChainDensityResults(
            sample_indices=indices,
            likelihood_cost=likelihood_cost,
            prior_cost=prior_cost,
        ).save(self.results_dir(run_dir))
        total = likelihood_cost + prior_cost
        return {
            "num_samples_in_store": int(num_samples),
            "num_evaluated": int(indices.size),
            "seconds_evaluation": seconds,
            "total_cost_mean": float(total.mean()),
            "total_cost_std": float(total.std(ddof=1)) if total.size > 1 else float("nan"),
            "likelihood_cost_mean": float(likelihood_cost.mean()),
            "prior_cost_mean": float(prior_cost.mean()),
        }

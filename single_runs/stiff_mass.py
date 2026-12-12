r"""A fixed mass from the Laplace approximation with a low-rank correction of its stiff end.

The `MassDesignRun` scored this out of sample: the correction raises the step angle limit of PHMC
about 3 times (rank 100) to 4 times (rank 200). This run builds the masses to sample with.

In the coordinates $c = V^T\Gamma_0^{-1}u$ of the stored Laplace eigenvectors the Laplace mass has
the covariance $\Sigma_0 = \mathrm{diag}(1/(1+\lambda_i))$. At states of finished chains the run
computes the Gauss-Newton precision $P_s = I + V^TH(u_s)V$ of the coefficients and the whitened
precision $W_s = F P_s F$, $F = \Sigma_0^{1/2}$, whose largest eigenvalue $\omega^2$ sets the step
limit. With the top $r$ eigenpairs $(\mu_i, q_i)$ of the mean $\bar W$ (values clipped at 1) the
mass is

$$
\Sigma = F\,(I - Q\,\mathrm{diag}(1 - 1/\mu)\,Q^T)\,F, \qquad
G = \Sigma^{-1} = F^{-1}(I + Q\,\mathrm{diag}(\mu - 1)\,Q^T)F^{-1},
$$

stored as the metric $G$: the precision of the coefficients, to be used as `metric_path` of a
`StoredLaplaceMcmcRun` with `MHMC` and `block_size` 0 (PHMC with this mass). The Hessians are
projected on the stored eigenvectors of the Laplace run, the ones the chains use.

Classes:
    StiffMassRunConfig: The posterior, the Laplace run, the chains and the ranks.
    StiffMassResults: The arrays the run writes.
    StiffMassRun: The run.
"""

from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import ClassVar, override

import numpy as np
from ls_bayesian.common.logging import BaseLogger
from ls_bayesian.mcmc.storage import open_zarr_samples
from scipy.linalg import eigh

from bayes_cep.run.config import RunConfig
from bayes_cep.run.directories import ArrayRecord, resolve_repository_path
from bayes_cep.run.progress import StepReporter, describe_array
from bayes_cep.run.template import Metrics, Run
from single_runs.hessian_average import project_gauss_newton_hessian
from single_runs.inference import InferenceProblemConfig, assemble_posterior_components
from single_runs.laplace import LaplaceResults
from single_runs.mass_stability import step_angle_limit


# ==================================================================================================
@dataclass(frozen=True)
class StiffMassRunConfig(RunConfig):
    """The posterior, the Laplace run, the chains and the ranks.

    Attributes:
        problem (InferenceProblemConfig): The posterior the chains sample.
        laplace_path (Path): The `results` directory of the Laplace run whose eigenpairs the chains
            use.
        chain_paths (tuple[Path, ...]): Zarr stores of finished chains of `problem`.
        burn_in (int): Samples discarded from the start of each chain.
        states_per_chain (int): States of each chain, evenly spaced after the burn-in.
        ranks (tuple[int, ...]): Ranks of the correction, one metric each; `0` is the Laplace
            metric $\\mathrm{diag}(1 + \\lambda_i)$, e.g. as the control of a sampling run.
    """

    problem: InferenceProblemConfig
    laplace_path: Path
    chain_paths: tuple[Path, ...]
    burn_in: int
    states_per_chain: int
    ranks: tuple[int, ...]

    def __post_init__(self) -> None:
        if len(self.chain_paths) == 0 or self.states_per_chain < 1 or self.burn_in < 0:
            raise ValueError("Chains, states_per_chain >= 1 and burn_in >= 0 are needed.")
        if len(self.ranks) == 0 or min(self.ranks) < 0:
            raise ValueError("ranks must be non-empty and not negative.")


# ==================================================================================================
@dataclass(frozen=True)
class StiffMassResults(ArrayRecord):
    """The arrays of a run; $R$ ranks, $K$ eigenpairs.

    Attributes:
        ranks (np.ndarray): The ranks, shape `(R,)`.
        metrics (np.ndarray): The metrics $G$, shape `(R, K, K)`.
        mean_eigenvalues (np.ndarray): Eigenvalues of the mean whitened precision, ascending,
            shape `(K,)`.
        omega_squared_max (np.ndarray): Largest eigenvalue of the whitened precision at each state
            without and with each correction (in sample), shape `(S, R + 1)`, the first column
            without.
    """

    FILE_NAMES: ClassVar[Mapping[str, str]] = {
        "ranks": "ranks.npy",
        "metrics": "metrics.npy",
        "mean_eigenvalues": "mean_eigenvalues.npy",
        "omega_squared_max": "omega_squared_max.npy",
    }

    ranks: np.ndarray
    metrics: np.ndarray
    mean_eigenvalues: np.ndarray
    omega_squared_max: np.ndarray


_FILES = StiffMassResults.FILE_NAMES


# ==================================================================================================
class StiffMassRun(Run[StiffMassRunConfig]):
    """The metric of the Laplace mass with a low-rank correction of its stiffest directions."""

    config_type = StiffMassRunConfig
    name = "stiff-mass"
    outputs = {
        f"results/{_FILES['ranks']}": "Ranks of the corrections.",
        f"results/{_FILES['metrics']}": "Metrics G of the masses, one per rank.",
        f"results/{_FILES['mean_eigenvalues']}": "Eigenvalues of the mean whitened precision.",
        f"results/{_FILES['omega_squared_max']}": "Largest omega^2 per state, in sample.",
    }

    # ----------------------------------------------------------------------------------------------
    @override
    def input_files(self) -> list[Path]:
        laplace_dir = resolve_repository_path(self.config.laplace_path)
        return [
            *self.config.problem.input_files(),
            *(
                laplace_dir / LaplaceResults.FILE_NAMES[key]
                for key in ("eigenvalues", "eigenvectors")
            ),
        ]

    # ----------------------------------------------------------------------------------------------
    @override
    def report(self, run_dir: Path) -> None:
        """No plots."""

    # ----------------------------------------------------------------------------------------------
    @override
    def _execute(self, run_dir: Path, logger: BaseLogger) -> Metrics:
        config = self.config
        steps = StepReporter(logger)
        components = assemble_posterior_components(config.problem, steps, logger).components
        laplace_dir = resolve_repository_path(config.laplace_path)
        eigenvalues = np.load(laplace_dir / LaplaceResults.FILE_NAMES["eigenvalues"])
        eigenvectors = np.load(laplace_dir / LaplaceResults.FILE_NAMES["eigenvectors"])
        size = eigenvalues.size
        if max(config.ranks) > size:
            raise ValueError(f"A rank exceeds the {size} eigenpairs.")
        logger.info(f"      {describe_array('eigenvalues', eigenvalues)}")
        root = 1.0 / np.sqrt(1.0 + eigenvalues)  # F = Sigma_0^{1/2}

        states = []
        for chain_path in config.chain_paths:
            chain = open_zarr_samples(resolve_repository_path(chain_path))
            indices = np.linspace(config.burn_in, chain.shape[0] - 1, config.states_per_chain)
            states.extend(np.asarray(chain[int(index)]) for index in indices.astype(int))
        num_states = len(states)

        identity = np.eye(size)
        whitened = np.empty((num_states, size, size))
        for position, state in enumerate(states):
            with steps.step(f"Hessian at state {position + 1} of {num_states}"):
                precision = identity + project_gauss_newton_hessian(components, state, eigenvectors)
                product = root[:, None] * precision * root[None, :]
                whitened[position] = 0.5 * (product + product.T)

        mean = whitened.mean(axis=0)
        mean_eigenvalues, mean_vectors = eigh(mean)
        omega = np.full((num_states, len(config.ranks) + 1), np.nan)
        omega[:, 0] = [
            eigh(w, eigvals_only=True, subset_by_index=[size - 1] * 2)[0] for w in whitened
        ]
        metrics = np.empty((len(config.ranks), size, size))
        for column, rank in enumerate(config.ranks):
            with steps.step(f"Metric of rank {rank}"):
                values = np.maximum(mean_eigenvalues[size - rank :], 1.0)
                vectors = mean_vectors[:, size - rank :]
                scale = np.sqrt(1.0 + eigenvalues)
                inner = identity + vectors @ ((values - 1.0)[:, None] * vectors.T)
                metric = scale[:, None] * inner * scale[None, :]
                metrics[column] = 0.5 * (metric + metric.T)
                inverse_root = identity + vectors @ ((values**-0.5 - 1.0)[:, None] * vectors.T)
                for position in range(num_states):
                    corrected = inverse_root @ whitened[position] @ inverse_root
                    omega[position, column + 1] = eigh(
                        0.5 * (corrected + corrected.T),
                        eigvals_only=True,
                        subset_by_index=[size - 1] * 2,
                    )[0]

        StiffMassResults(
            ranks=np.asarray(config.ranks),
            metrics=metrics,
            mean_eigenvalues=mean_eigenvalues,
            omega_squared_max=omega,
        ).save(self.results_dir(run_dir))
        limits = np.vectorize(step_angle_limit)(omega)
        result: Metrics = {"num_states": int(num_states)}
        for column, label in enumerate(("rank0", *(f"rank{r}" for r in config.ranks))):
            result[f"{label}_step_limit_median_in_sample"] = float(np.median(limits[:, column]))
        return result

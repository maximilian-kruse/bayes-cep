r"""Where the directions in which the local posterior deviates from the Laplace mass live.

At a state $u_s$ of a chain the Gauss-Newton precision in the coefficients $c$ of the Laplace
eigenvectors is $P_s = I + K_s$, the Laplace mass has the covariance $L = \operatorname{diag}(1/
(1+\lambda_i))$. The eigenvectors $w$ of $L^{1/2}P_sL^{1/2}$ (eigenvalues $\omega^2$) are the
directions in which the local posterior is stiffer ($\omega^2 > 1$, they limit the step angle) or
softer ($\omega^2 < 1$, they are the slow ones) than the Laplace mass says. A state-dependent
preconditioner that corrects the leading ranks of the Laplace approximation locally only helps if
those directions have their weight on the leading coefficients. The run computes, per state, the
spectrum and, for the `num_directions` stiffest and softest directions, the share of the squared
weight $w_i^2$ that lies in each bin of coefficient indices.

Classes:
    LocalDirectionsRunConfig: The posterior, the chains and the bins.
    LocalDirectionsResults: The arrays the run writes.
    LocalDirectionsRun: The run.
"""

from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import ClassVar, override

import numpy as np
from ls_bayesian.common.logging import BaseLogger
from ls_bayesian.mcmc.storage import open_zarr_samples

from bayes_cep.laplace.builder import LaplaceBuilder, LaplaceSettings
from bayes_cep.run.config import RunConfig
from bayes_cep.run.directories import ArrayRecord, resolve_repository_path
from bayes_cep.run.progress import StepReporter, describe_array
from bayes_cep.run.template import Metrics, Run
from single_runs.hessian_average import project_gauss_newton_hessian
from single_runs.inference import InferenceProblemConfig, assemble_posterior_components


# ==================================================================================================
@dataclass(frozen=True)
class LocalDirectionsRunConfig(RunConfig):
    """The posterior, the chains, the states and the bins of the coefficient indices.

    Attributes:
        problem (InferenceProblemConfig): The posterior the chains sample.
        map_estimate_path (Path): `.npy` file with the MAP estimate the Laplace approximation is
            centered at.
        laplace (LaplaceSettings): Eigensolver and rank of the eigenproblem at the MAP estimate.
        chain_paths (tuple[Path, ...]): The Zarr stores (`samples.zarr`) of MCMC runs of `problem`.
        burn_in (int): Number of samples discarded from the start of each chain.
        states_per_chain (int): Number of states of each chain, evenly spaced after the burn-in.
        num_directions (int): Number of stiffest and of softest directions analysed per state.
        bin_edges (tuple[int, ...]): Increasing edges of the bins of coefficient indices, from 0
            to the rank.
    """

    problem: InferenceProblemConfig
    map_estimate_path: Path
    laplace: LaplaceSettings
    chain_paths: tuple[Path, ...]
    burn_in: int
    states_per_chain: int
    num_directions: int
    bin_edges: tuple[int, ...]

    def __post_init__(self) -> None:
        if self.burn_in < 0 or self.states_per_chain < 1 or self.num_directions < 1:
            raise ValueError("burn_in must be non-negative, the other counts positive.")
        if len(self.chain_paths) == 0:
            raise ValueError("At least one chain is needed.")
        if len(self.bin_edges) < 2 or any(np.diff(self.bin_edges) <= 0) or self.bin_edges[0] != 0:
            raise ValueError(f"bin_edges must start at 0 and increase, got {self.bin_edges}.")


# ==================================================================================================
@dataclass(frozen=True)
class LocalDirectionsResults(ArrayRecord):
    """The arrays a run writes; $S$ states, $K$ the rank, $T$ directions, $B$ bins.

    Attributes:
        eigenvalues (np.ndarray): Eigenvalues of the Laplace approximation, shape `(K,)`.
        state_origin (np.ndarray): Position of the chain of each state, shape `(S,)`.
        state_indices (np.ndarray): Sample index of each state in its chain, shape `(S,)`.
        omega_squared (np.ndarray): $\\omega^2$ of each state, descending, shape `(S, K)`.
        stiff_weights (np.ndarray): Share of the squared weight of the $T$ stiffest directions
            (descending $\\omega^2$) in each bin of coefficient indices, shape `(S, T, B)`.
        soft_weights (np.ndarray): The same for the $T$ softest directions (ascending $\\omega^2$),
            shape `(S, T, B)`.
        bin_edges (np.ndarray): The bin edges, shape `(B + 1,)`.
    """

    FILE_NAMES: ClassVar[Mapping[str, str]] = {
        "eigenvalues": "hessian_eigenvalues.npy",
        "state_origin": "state_origin.npy",
        "state_indices": "state_indices.npy",
        "omega_squared": "omega_squared.npy",
        "stiff_weights": "stiff_weights.npy",
        "soft_weights": "soft_weights.npy",
        "bin_edges": "bin_edges.npy",
    }

    eigenvalues: np.ndarray
    state_origin: np.ndarray
    state_indices: np.ndarray
    omega_squared: np.ndarray
    stiff_weights: np.ndarray
    soft_weights: np.ndarray
    bin_edges: np.ndarray


_FILES = LocalDirectionsResults.FILE_NAMES


# ==================================================================================================
def binned_weights(vectors: np.ndarray, bin_edges: np.ndarray) -> np.ndarray:
    """Share of the squared entries of each column of `vectors` in each bin of row indices.

    Args:
        vectors (np.ndarray): Unit-norm columns, shape `(K, T)`.
        bin_edges (np.ndarray): Increasing edges from 0 to `K`, shape `(B + 1,)`.

    Returns:
        np.ndarray: Shape `(T, B)`, each row summing to 1.
    """
    squared = vectors**2
    cumulative = np.vstack([np.zeros((1, squared.shape[1])), np.cumsum(squared, axis=0)])
    return (cumulative[bin_edges[1:]] - cumulative[bin_edges[:-1]]).T


# ==================================================================================================
class LocalDirectionsRun(Run[LocalDirectionsRunConfig]):
    """Coefficient-index profile of the stiffest and softest local directions at chain states."""

    config_type = LocalDirectionsRunConfig
    name = "local-directions"
    outputs = {
        f"results/{_FILES['eigenvalues']}": "Eigenvalues of the Laplace approximation.",
        f"results/{_FILES['state_origin']}": "Chain of each state.",
        f"results/{_FILES['state_indices']}": "Sample index of each state.",
        f"results/{_FILES['omega_squared']}": "Spectrum of the Laplace-preconditioned precision.",
        f"results/{_FILES['stiff_weights']}": "Index profile of the stiffest directions.",
        f"results/{_FILES['soft_weights']}": "Index profile of the softest directions.",
        f"results/{_FILES['bin_edges']}": "Edges of the coefficient-index bins.",
    }

    # ----------------------------------------------------------------------------------------------
    @override
    def input_files(self) -> list[Path]:
        # The chains are directories (Zarr stores) and not hashed.
        return [*self.config.problem.input_files(), resolve_repository_path(self.config.map_estimate_path)]

    # ----------------------------------------------------------------------------------------------
    @override
    def report(self, run_dir: Path) -> None:
        """No plots: the arrays are analysed across the runs of a study."""

    # ----------------------------------------------------------------------------------------------
    @override
    def _execute(self, run_dir: Path, logger: BaseLogger) -> Metrics:
        config = self.config
        steps = StepReporter(logger)
        components = assemble_posterior_components(config.problem, steps, logger).components
        map_estimate = np.load(resolve_repository_path(config.map_estimate_path))
        with steps.step(f"Eigenproblem of rank {config.laplace.num_eigenvalues} at the MAP"):
            pairs = LaplaceBuilder(config.laplace, components).build(map_estimate).eigenpairs
        eigenvalues, eigenvectors = pairs.eigenvalues, pairs.eigenvectors
        rank = eigenvalues.size
        logger.info(f"      {describe_array('eigenvalues', eigenvalues)}")
        edges = np.asarray(config.bin_edges)
        if edges[-1] != rank:
            raise ValueError(f"The last bin edge {edges[-1]} must be the rank {rank}.")
        num_directions = min(config.num_directions, rank)
        scale = np.sqrt(1.0 / (1.0 + eigenvalues))

        states, origin, indices = [], [], []
        for position, chain_path in enumerate(config.chain_paths):
            chain = open_zarr_samples(resolve_repository_path(chain_path))
            chain_indices = np.linspace(
                config.burn_in, chain.shape[0] - 1, config.states_per_chain
            ).astype(int)
            states.extend(np.asarray(chain[int(index)]) for index in chain_indices)
            origin.extend([position] * chain_indices.size)
            indices.extend(chain_indices)

        omega_squared = np.empty((len(states), rank))
        stiff = np.empty((len(states), num_directions, edges.size - 1))
        soft = np.empty_like(stiff)
        identity = np.eye(rank)
        for position, state in enumerate(states):
            with steps.step(f"Hessian at state {position + 1} of {len(states)}"):
                precision = identity + project_gauss_newton_hessian(components, state, eigenvectors)
                whitened = scale[:, None] * precision * scale[None, :]
                values, vectors = np.linalg.eigh(0.5 * (whitened + whitened.T))
                omega_squared[position] = values[::-1]
                stiff[position] = binned_weights(vectors[:, ::-1][:, :num_directions], edges)
                soft[position] = binned_weights(vectors[:, :num_directions], edges)

        LocalDirectionsResults(
            eigenvalues=eigenvalues,
            state_origin=np.asarray(origin),
            state_indices=np.asarray(indices),
            omega_squared=omega_squared,
            stiff_weights=stiff,
            soft_weights=soft,
            bin_edges=edges,
        ).save(self.results_dir(run_dir))
        return {
            "num_states": len(states),
            "omega_squared_max_median": float(np.median(omega_squared[:, 0])),
            "num_stiff_above_10_median": float(np.median((omega_squared > 10).sum(axis=1))),
            "num_soft_below_0.1_median": float(np.median((omega_squared < 0.1).sum(axis=1))),
        }

r"""Fixed mass matrices from a soft-end calibration and a low-rank stiff correction, out of sample.

Candidates for the mass matrix of PHMC, all independent of the state of the chain (a state-dependent
mass is invalid for a whole trajectory). In the coordinates of the Laplace eigenvectors the
precision of the posterior at a state $u_s$ is $P_s = I + V^TH(u_s)V$, and a mass with covariance
$FF^T$ has the preconditioned precision $W_s = F^TP_sF$; its largest eigenvalue $\omega^2$ sets the
limit of the step angle (see `single_runs.mass_stability`).

- The base covariance is the Laplace covariance $\operatorname{diag}(1/(1+\lambda_i))$ with its
  leading `soft_size` coefficients replaced by the calibrated covariance of the chains (`0`: no
  replacement). The calibration of the leading 100 coefficients keeps the soft directions
  (variances 100 times and more above the Laplace ones) and leaves the stiff ones, which lie in the
  tail, to the Laplace mass.
- The stiff correction of rank $r$: with $\bar W$ the mean of $W_s$ over the training states and
  $(a_j, u_j)$ its $r$ largest eigenpairs, the mass precision in the whitened coordinates is $Q =
  I + \sum_j (a_j - 1)u_ju_j^T$ ($a_j > 1$) and the preconditioned precision becomes $Q^{-1/2}W_s
  Q^{-1/2}$. If the directions of the stiffest curvature are the same at all states, the largest
  eigenvalue at states not used for the mean falls with $r$; if they move between states it does
  not.

Two folds split the chains in half (training chains give $\bar W$, the other half is evaluated), so
that every state is scored out of sample. The calibrated covariance was fitted to all the chains,
which makes the soft part optimistic for the test chains.

The run also writes the overlap of the subspaces of the `subspace_rank` stiffest directions of all
pairs of states, $\|U_s^TU_t\|_F^2/m$ (1 for equal subspaces, about $m/R$ for random ones), to see
whether those directions are stable within a chain and across chains.

Classes:
    MassDesignRunConfig: As the stability run, plus the soft sizes, ranks and the subspace rank.
    MassDesignResults: The arrays the run writes.
    MassDesignRun: The run.
"""

from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import ClassVar, override

import numpy as np
from ls_bayesian.common.logging import BaseLogger
from ls_bayesian.mcmc.storage import open_zarr_samples
from scipy.linalg import eigh

from bayes_cep.laplace.builder import LaplaceBuilder
from bayes_cep.run.directories import ArrayRecord, resolve_repository_path
from bayes_cep.run.progress import StepReporter, describe_array
from bayes_cep.run.template import Metrics, Run
from single_runs.calibrate import CalibrationResults
from single_runs.hessian_average import project_gauss_newton_hessian
from single_runs.inference import assemble_posterior_components
from single_runs.mass_stability import MassStabilityRunConfig, step_angle_limit


# ==================================================================================================
@dataclass(frozen=True)
class MassDesignRunConfig(MassStabilityRunConfig):
    """As `MassStabilityRunConfig`; `calibration_path` supplies the calibrated covariance, whose
    leading `soft_size` block is used, and its saved states are not used.

    Attributes:
        soft_sizes (tuple[int, ...]): Numbers of leading coefficients with the calibrated
            covariance; `0` is the Laplace mass.
        ranks (tuple[int, ...]): Ranks of the stiff correction; `0` is none.
        subspace_rank (int): Number of stiffest directions of a state in the overlap of subspaces.
    """

    soft_sizes: tuple[int, ...] = (0, 100)
    ranks: tuple[int, ...] = (0, 10, 25, 50, 100, 200)
    subspace_rank: int = 50

    def __post_init__(self) -> None:
        super().__post_init__()
        if len(self.chain_paths) < 2:
            raise ValueError("At least two chains are needed to hold some out.")
        if min(self.soft_sizes) < 0 or min(self.ranks) < 0 or self.subspace_rank < 1:
            raise ValueError("Sizes and ranks must not be negative, subspace_rank positive.")


# ==================================================================================================
@dataclass(frozen=True)
class MassDesignResults(ArrayRecord):
    """The arrays of a run; $S$ states, $C$ candidates (`soft_sizes` outer, `ranks` inner).

    Attributes:
        state_origin (np.ndarray): Position of the chain of each state, shape `(S,)`.
        state_indices (np.ndarray): Sample index of each state in its chain, shape `(S,)`.
        omega_squared_max (np.ndarray): Largest $\\omega^2$ per state and candidate, out of
            sample, shape `(S, C)`.
        step_limits (np.ndarray): The step angle limit of it, shape `(S, C)`.
        subspace_overlap (np.ndarray): Overlap of the stiffest subspaces of all pairs of states,
            shape `(S, S)`.
    """

    FILE_NAMES: ClassVar[Mapping[str, str]] = {
        "state_origin": "state_origin.npy",
        "state_indices": "state_indices.npy",
        "omega_squared_max": "omega_squared_max.npy",
        "step_limits": "step_limits.npy",
        "subspace_overlap": "subspace_overlap.npy",
    }

    state_origin: np.ndarray
    state_indices: np.ndarray
    omega_squared_max: np.ndarray
    step_limits: np.ndarray
    subspace_overlap: np.ndarray


_FILES = MassDesignResults.FILE_NAMES


# ==================================================================================================
def _largest_eigenvalue(matrix: np.ndarray) -> float:
    return float(eigh(matrix, eigvals_only=True, subset_by_index=[matrix.shape[0] - 1] * 2)[0])


# ==================================================================================================
class MassDesignRun(Run[MassDesignRunConfig]):
    """Out-of-sample step limits of fixed masses with a soft calibration and a stiff correction."""

    config_type = MassDesignRunConfig
    name = "mass-design"
    outputs = {
        f"results/{_FILES['state_origin']}": "Chain of each state.",
        f"results/{_FILES['state_indices']}": "Sample index of each state.",
        f"results/{_FILES['omega_squared_max']}": "Largest preconditioned eigenvalue, per state "
        "and candidate mass, out of sample.",
        f"results/{_FILES['step_limits']}": "Step angle limit per state and candidate.",
        f"results/{_FILES['subspace_overlap']}": "Overlap of the stiffest subspaces of the states.",
    }

    # ----------------------------------------------------------------------------------------------
    @override
    def input_files(self) -> list[Path]:
        calibration_dir = resolve_repository_path(self.config.calibration_path)
        return [
            *self.config.problem.input_files(),
            resolve_repository_path(self.config.map_estimate_path),
            *CalibrationResults.file_paths(calibration_dir),
        ]

    # ----------------------------------------------------------------------------------------------
    @override
    def report(self, run_dir: Path) -> None:
        """No plots: the arrays are analysed in a notebook."""

    # ----------------------------------------------------------------------------------------------
    @override
    def _execute(self, run_dir: Path, logger: BaseLogger) -> Metrics:
        config = self.config
        steps = StepReporter(logger)
        components = assemble_posterior_components(config.problem, steps, logger).components
        map_estimate = np.load(resolve_repository_path(config.map_estimate_path))
        calibration = CalibrationResults.load(resolve_repository_path(config.calibration_path))

        with steps.step(f"Eigenproblem of rank {config.laplace.num_eigenvalues} at the MAP"):
            pairs = LaplaceBuilder(config.laplace, components).build(map_estimate).eigenpairs
        eigenvalues, eigenvectors = pairs.eigenvalues, pairs.eigenvectors
        rank = eigenvalues.size
        if not np.array_equal(calibration.eigenvalues, eigenvalues):
            raise ValueError("The eigenvalues of the calibration differ from those of this run.")
        calibrated = calibration.calibrated_covariance
        if max(config.soft_sizes) > calibrated.shape[0]:
            raise ValueError(f"A soft size exceeds the {calibrated.shape[0]} calibrated values.")
        laplace_variances = 1.0 / (1.0 + eigenvalues)

        states, origin, indices = [], [], []
        for position, chain_path in enumerate(config.chain_paths):
            chain = open_zarr_samples(resolve_repository_path(chain_path))
            chain_indices = np.linspace(
                config.burn_in, chain.shape[0] - 1, config.states_per_chain
            ).astype(int)
            states.extend(np.asarray(chain[int(index)]) for index in chain_indices)
            origin.extend([position] * chain_indices.size)
            indices.extend(chain_indices)
        origin_array = np.asarray(origin)
        num_states = len(states)

        identity = np.eye(rank)
        precisions = np.empty((num_states, rank, rank))
        for position, state in enumerate(states):
            with steps.step(f"Hessian at state {position + 1} of {num_states}"):
                precisions[position] = identity + project_gauss_newton_hessian(
                    components, state, eigenvectors
                )

        # Folds: the first and the second half of the chains are trained on in turn.
        half = len(config.chain_paths) // 2
        training = [origin_array < half, origin_array >= half]
        candidates = [(soft, r) for soft in config.soft_sizes for r in config.ranks]
        omega_max = np.full((num_states, len(candidates)), np.nan)
        overlap = np.empty((num_states, num_states))

        for base_position, soft in enumerate(config.soft_sizes):
            covariance = np.diag(laplace_variances)
            if soft > 0:
                covariance[:soft, :soft] = calibrated[:soft, :soft]
            factor = np.linalg.cholesky(0.5 * (covariance + covariance.T))
            with steps.step(f"Preconditioned precisions of the base with {soft} soft coefficients"):
                whitened = np.empty_like(precisions)
                for position in range(num_states):
                    product = factor.T @ precisions[position] @ factor
                    whitened[position] = 0.5 * (product + product.T)
            if soft == 0:
                with steps.step("Subspaces of the stiffest directions"):
                    subspaces = np.empty((num_states, rank, config.subspace_rank))
                    for position in range(num_states):
                        _, vectors = eigh(
                            whitened[position],
                            subset_by_index=[rank - config.subspace_rank, rank - 1],
                        )
                        subspaces[position] = vectors
                    flat = subspaces.transpose(1, 0, 2).reshape(rank, -1)
                    gram = flat.T @ flat
                    for first in range(num_states):
                        row = gram[
                            first * config.subspace_rank : (first + 1) * config.subspace_rank
                        ].reshape(config.subspace_rank, num_states, config.subspace_rank)
                        overlap[first] = (row**2).sum(axis=(0, 2)) / config.subspace_rank
            for column_rank, correction_rank in enumerate(config.ranks):
                column = base_position * len(config.ranks) + column_rank
                with steps.step(f"Soft {soft}, stiff correction of rank {correction_rank}"):
                    if correction_rank == 0:
                        for position in range(num_states):
                            omega_max[position, column] = _largest_eigenvalue(whitened[position])
                        continue
                    for train in training:
                        mean = whitened[train].mean(axis=0)
                        values, vectors = eigh(
                            mean, subset_by_index=[rank - correction_rank, rank - 1]
                        )
                        values = np.maximum(values, 1.0)
                        inverse_root = identity + vectors @ (
                            (values**-0.5 - 1.0)[:, None] * vectors.T
                        )
                        for position in np.flatnonzero(~train):
                            corrected = inverse_root @ whitened[position] @ inverse_root
                            omega_max[position, column] = _largest_eigenvalue(
                                0.5 * (corrected + corrected.T)
                            )

        step_limits = np.vectorize(step_angle_limit)(omega_max)
        MassDesignResults(
            state_origin=origin_array,
            state_indices=np.asarray(indices),
            omega_squared_max=omega_max,
            step_limits=step_limits,
            subspace_overlap=overlap,
        ).save(self.results_dir(run_dir))

        metrics: Metrics = {"num_states": int(num_states)}
        for column, (soft, correction_rank) in enumerate(candidates):
            limits = step_limits[:, column]
            tag = f"soft{soft}_rank{correction_rank}"
            metrics[f"{tag}_step_limit_min"] = float(limits.min())
            metrics[f"{tag}_step_limit_p10"] = float(np.percentile(limits, 10))
            metrics[f"{tag}_step_limit_median"] = float(np.median(limits))
        same = origin_array[:, None] == origin_array[None, :]
        off_diagonal = ~np.eye(num_states, dtype=bool)
        metrics["subspace_overlap_same_chain"] = float(overlap[same & off_diagonal].mean())
        metrics["subspace_overlap_other_chain"] = float(overlap[~same].mean())
        metrics["subspace_overlap_random"] = float(config.subspace_rank / rank)
        logger.info(f"      {describe_array('limits', step_limits)}")
        return metrics

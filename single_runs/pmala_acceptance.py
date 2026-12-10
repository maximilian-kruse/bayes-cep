r"""Acceptance of block pMALA proposals with a local Gauss-Newton metric, from states of a chain.

In the coefficients $c$ of the Laplace eigenvectors ($u' = u + V\Delta c$, prior precision $I$, the
complement of the leading $K$ coefficients held fixed) a preconditioned MALA step with the metric
$G(c)$ is

$$c' = c - \tfrac h2 G(c)^{-1}\nabla J(c) + \sqrt h\,G(c)^{-1/2}\xi,$$

accepted with $\min(1, e^{\log\alpha})$,
$\log\alpha = J(c) - J(c') + \log q(c|c') - \log q(c'|c)$, where $\log q(c'|c) = \tfrac12\log\det
G(c) - \frac1{2h}(c' - \mu(c))^TG(c)(c' - \mu(c))$ (simplified manifold MALA: the derivative of $G$
is not in the drift; the Metropolis correction makes it exact). The metric is a deterministic
function of the state, so detailed balance holds.

Metrics compared, all at the same states and with the same noise $\xi$:

- `laplace`: $G = \operatorname{diag}(1 + \lambda_i)$, the fixed Laplace metric;
- local with rank $k$: with the whitened spectrum $L^{1/2}(I + K_c)L^{1/2} = W\operatorname{diag}
  (\omega^2)W^T$ ($L = \operatorname{diag}(1/(1+\lambda))$) the $k$ directions with the largest
  $|\ln\omega^2|$ get their local $\omega^2$ and the others stay at 1 (the Laplace metric);
  $k$ equal to the rank is the full local Gauss-Newton metric $I + K_c$.

Per state, metric, and step size $h$ the run proposes once and evaluates the true acceptance
ratio: the cost at the proposal, its gradient, and its Gauss-Newton Hessian in the coefficients
(the metric at the proposal enters the reverse density). It stores $\log\alpha$, the change of the
cost, and the squared jump measured in the full local metric at the state, $\Delta c^T(I + K_c)
\Delta c/K$ (the squared jump in units of the local posterior standard deviation, averaged over the
directions; the mean of acceptance probability times it is the expected squared jump distance, the
efficiency measure that is comparable across metrics).

Classes:
    PmalaAcceptanceRunConfig: The posterior, the chain, the metrics and the step sizes.
    PmalaAcceptanceResults: The arrays the run writes.
    PmalaAcceptanceRun: The run.

Functions:
    local_metric: The metric of a given rank from the Gauss-Newton Hessian in the coefficients.
    propose_and_score: One proposal and its log acceptance ratio.
"""

import time
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import ClassVar, NamedTuple, override

import numpy as np
from ls_bayesian.common.logging import BaseLogger
from ls_bayesian.mcmc.storage import open_zarr_samples
from scipy.linalg import cho_solve, solve_triangular

from bayes_cep.laplace.builder import LaplaceBuilder, LaplaceSettings
from bayes_cep.run.config import RunConfig
from bayes_cep.run.directories import ArrayRecord, resolve_repository_path
from bayes_cep.run.progress import StepReporter, describe_array
from bayes_cep.run.template import Metrics, Run
from single_runs.hessian_average import project_gauss_newton_hessian
from single_runs.inference import InferenceProblemConfig, assemble_posterior_components


# ==================================================================================================
@dataclass(frozen=True)
class PmalaAcceptanceRunConfig(RunConfig):
    """The posterior, the chain whose states are used, the metric ranks and the step sizes.

    Attributes:
        problem (InferenceProblemConfig): The posterior the chain samples.
        map_estimate_path (Path): `.npy` file with the MAP estimate the Laplace approximation is
            centered at.
        laplace (LaplaceSettings): Eigensolver and rank of the eigenproblem at the MAP estimate.
        chain_path (Path): The Zarr store (`samples.zarr`) of an MCMC run of `problem`.
        burn_in (int): Number of samples discarded from the start of the chain.
        num_states (int): Number of states of the chain, evenly spaced after the burn-in.
        local_ranks (tuple[int, ...]): Ranks of the local metrics; the rank of the Laplace
            approximation is the full local Gauss-Newton metric.
        local_step_sizes (tuple[float, ...]): Step sizes $h$ of the local metrics.
        laplace_step_sizes (tuple[float, ...]): Step sizes $h$ of the fixed Laplace metric (it
            needs much smaller ones and is cheap: no Hessian at the proposal).
        seed (int): Seed of the proposal noise; the noise of a state is the same for all metrics.
    """

    problem: InferenceProblemConfig
    map_estimate_path: Path
    laplace: LaplaceSettings
    chain_path: Path
    burn_in: int
    num_states: int
    local_ranks: tuple[int, ...]
    local_step_sizes: tuple[float, ...]
    laplace_step_sizes: tuple[float, ...]
    seed: int

    def __post_init__(self) -> None:
        if self.burn_in < 0 or self.num_states < 1:
            raise ValueError("burn_in must be non-negative and num_states positive.")
        if min(self.local_ranks, default=1) < 1:
            raise ValueError(f"The ranks must be positive, got {self.local_ranks}.")
        if min((*self.local_step_sizes, *self.laplace_step_sizes), default=1.0) <= 0.0:
            raise ValueError("The step sizes must be positive.")


# ==================================================================================================
@dataclass(frozen=True)
class PmalaAcceptanceResults(ArrayRecord):
    """The arrays a run writes; $S$ states, $R$ ranks, $H$ and $H_L$ step sizes, $K$ the rank.

    Attributes:
        eigenvalues (np.ndarray): Eigenvalues of the Laplace approximation, shape `(K,)`.
        state_indices (np.ndarray): Sample index of each state in the chain, shape `(S,)`.
        omega_squared (np.ndarray): Local $\\omega^2$ at each state, descending, shape `(S, K)`.
        local_ranks (np.ndarray): The ranks of the local metrics, shape `(R,)`.
        local_step_sizes (np.ndarray): Their step sizes, shape `(H,)`.
        laplace_step_sizes (np.ndarray): The step sizes of the Laplace metric, shape `(H_L,)`.
        local_log_alpha (np.ndarray): $\\log\\alpha$ of the local metrics, `-inf` where the
            proposal failed, shape `(R, S, H)`.
        local_cost_change (np.ndarray): $J(c') - J(c)$, shape `(R, S, H)`.
        local_jump (np.ndarray): Squared jump in the full local metric per direction, shape
            `(R, S, H)`.
        laplace_log_alpha (np.ndarray): The same for the Laplace metric, shape `(S, H_L)`.
        laplace_cost_change (np.ndarray): Shape `(S, H_L)`.
        laplace_jump (np.ndarray): Shape `(S, H_L)`.
        seconds_metric (np.ndarray): Wall time of the Hessian projection at each state, `(S,)`.
    """

    FILE_NAMES: ClassVar[Mapping[str, str]] = {
        "eigenvalues": "hessian_eigenvalues.npy",
        "state_indices": "state_indices.npy",
        "omega_squared": "omega_squared.npy",
        "local_ranks": "local_ranks.npy",
        "local_step_sizes": "local_step_sizes.npy",
        "laplace_step_sizes": "laplace_step_sizes.npy",
        "local_log_alpha": "local_log_alpha.npy",
        "local_cost_change": "local_cost_change.npy",
        "local_jump": "local_jump.npy",
        "laplace_log_alpha": "laplace_log_alpha.npy",
        "laplace_cost_change": "laplace_cost_change.npy",
        "laplace_jump": "laplace_jump.npy",
        "seconds_metric": "seconds_metric.npy",
    }

    eigenvalues: np.ndarray
    state_indices: np.ndarray
    omega_squared: np.ndarray
    local_ranks: np.ndarray
    local_step_sizes: np.ndarray
    laplace_step_sizes: np.ndarray
    local_log_alpha: np.ndarray
    local_cost_change: np.ndarray
    local_jump: np.ndarray
    laplace_log_alpha: np.ndarray
    laplace_cost_change: np.ndarray
    laplace_jump: np.ndarray
    seconds_metric: np.ndarray


_FILES = PmalaAcceptanceResults.FILE_NAMES


# ==================================================================================================
class Metric(NamedTuple):
    """A symmetric positive definite metric $G$ and its Cholesky factor.

    Attributes:
        matrix (np.ndarray): $G$, shape `(K, K)`.
        cholesky (np.ndarray): Lower Cholesky factor of $G$.
        log_det (float): $\\log\\det G$.
    """

    matrix: np.ndarray
    cholesky: np.ndarray
    log_det: float


def make_metric(matrix: np.ndarray) -> Metric:
    """The metric with its Cholesky factor and log determinant."""
    symmetric = 0.5 * (matrix + matrix.T)
    cholesky = np.linalg.cholesky(symmetric)
    return Metric(symmetric, cholesky, 2.0 * float(np.sum(np.log(np.diag(cholesky)))))


# ==================================================================================================
def local_metrics(
    gauss_newton: np.ndarray, eigenvalues: np.ndarray, ranks: tuple[int, ...]
) -> tuple[dict[int, Metric], np.ndarray]:
    r"""The local metrics of the given ranks from the Gauss-Newton Hessian in the coefficients.

    Args:
        gauss_newton (np.ndarray): $K_c = V^TH(u)V$, shape `(K, K)`.
        eigenvalues (np.ndarray): Eigenvalues $\lambda_i$ of the Laplace approximation, `(K,)`.
        ranks (tuple[int, ...]): Number of corrected directions; a rank of at least `K` gives the
            full local metric $I + K_c$.

    Returns:
        tuple[dict[int, Metric], np.ndarray]: The metric of each rank, and the $\omega^2$ of the
            state, descending.
    """
    size = eigenvalues.size
    root = np.sqrt(1.0 / (1.0 + eigenvalues))  # L^{1/2}
    full = np.eye(size) + gauss_newton
    whitened = root[:, None] * full * root[None, :]
    values, vectors = np.linalg.eigh(0.5 * (whitened + whitened.T))
    order = np.argsort(-np.abs(np.log(values)))
    metrics: dict[int, Metric] = {}
    for rank in ranks:
        if rank >= size:
            metrics[rank] = make_metric(full)
            continue
        chosen = order[:rank]
        directions = vectors[:, chosen]
        corrected = np.eye(size) + (directions * (values[chosen] - 1.0)) @ directions.T
        metrics[rank] = make_metric(corrected / root[:, None] / root[None, :])
    return metrics, values[::-1]


# ==================================================================================================
class Proposal(NamedTuple):
    """A proposal $\\Delta c$ from a state, with the cost change and the forward log density.

    Attributes:
        step (np.ndarray): $\\Delta c = c' - c$.
        log_forward (float): $\\log q(c'|c)$ up to the constant shared with the reverse move.
    """

    step: np.ndarray
    log_forward: float


def propose(metric: Metric, gradient: np.ndarray, step_size: float, noise: np.ndarray) -> Proposal:
    """One pMALA step from a state with the gradient `gradient` of the cost in the coefficients."""
    drift = -0.5 * step_size * cho_solve((metric.cholesky, True), gradient)
    scaled_noise = np.sqrt(step_size) * solve_triangular(
        metric.cholesky.T, noise, lower=False, check_finite=False
    )
    step = drift + scaled_noise
    # c' - mu(c) = scaled_noise; the quadratic form is |L^T scaled_noise|^2 / (2h) = |noise|^2 / 2.
    log_forward = 0.5 * metric.log_det - 0.5 * float(noise @ noise)
    return Proposal(step, log_forward)


def log_reverse(
    metric: Metric, gradient: np.ndarray, step_size: float, step: np.ndarray
) -> float:
    """$\\log q(c|c')$ for the step $\\Delta c = c' - c$, from the metric and gradient at $c'$."""
    offset = -step + 0.5 * step_size * cho_solve((metric.cholesky, True), gradient)
    quadratic = float(offset @ (metric.matrix @ offset))
    return 0.5 * metric.log_det - quadratic / (2.0 * step_size)


# ==================================================================================================
class PmalaAcceptanceRun(Run[PmalaAcceptanceRunConfig]):
    """True acceptance ratios of block pMALA proposals with Laplace and local metrics."""

    config_type = PmalaAcceptanceRunConfig
    name = "pmala-acceptance"
    outputs = {f"results/{file}": description for file, description in {
        _FILES["eigenvalues"]: "Eigenvalues of the Laplace approximation.",
        _FILES["state_indices"]: "Sample index of each state.",
        _FILES["omega_squared"]: "Local spectrum relative to the Laplace metric.",
        _FILES["local_ranks"]: "Ranks of the local metrics.",
        _FILES["local_step_sizes"]: "Step sizes of the local metrics.",
        _FILES["laplace_step_sizes"]: "Step sizes of the Laplace metric.",
        _FILES["local_log_alpha"]: "Log acceptance ratio, local metrics.",
        _FILES["local_cost_change"]: "Cost change of the proposal, local metrics.",
        _FILES["local_jump"]: "Squared jump in the local metric, local metrics.",
        _FILES["laplace_log_alpha"]: "Log acceptance ratio, Laplace metric.",
        _FILES["laplace_cost_change"]: "Cost change of the proposal, Laplace metric.",
        _FILES["laplace_jump"]: "Squared jump in the local metric, Laplace metric.",
        _FILES["seconds_metric"]: "Wall time of the Hessian projection at each state.",
    }.items()}

    # ----------------------------------------------------------------------------------------------
    @override
    def input_files(self) -> list[Path]:
        # The chain is a directory (a Zarr store) and not hashed.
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
        log_posterior = components.to_log_posterior()
        map_estimate = np.load(resolve_repository_path(config.map_estimate_path))
        with steps.step(f"Eigenproblem of rank {config.laplace.num_eigenvalues} at the MAP"):
            pairs = LaplaceBuilder(config.laplace, components).build(map_estimate).eigenpairs
        eigenvalues, eigenvectors = pairs.eigenvalues, pairs.eigenvectors
        rank = eigenvalues.size
        logger.info(f"      {describe_array('eigenvalues', eigenvalues)}")
        laplace_metric = make_metric(np.diag(1.0 + eigenvalues))
        full_rank = max(rank, max(config.local_ranks, default=rank))

        chain = open_zarr_samples(resolve_repository_path(config.chain_path))
        indices = np.linspace(config.burn_in, chain.shape[0] - 1, config.num_states).astype(int)

        def cost_gradient_metrics(
            state: np.ndarray, ranks: tuple[int, ...]
        ) -> tuple[float, np.ndarray, dict[int, Metric], np.ndarray, float]:
            """Cost, coefficient gradient, metrics, local spectrum, Hessian seconds at a state."""
            cost = log_posterior.evaluate_cost(state)
            gradient = eigenvectors.T @ log_posterior.evaluate_gradient(state)
            start = time.perf_counter()
            gauss_newton = project_gauss_newton_hessian(components, state, eigenvectors)
            metrics, spectrum = local_metrics(gauss_newton, eigenvalues, (*ranks, full_rank))
            return cost, gradient, metrics, spectrum, time.perf_counter() - start

        num_ranks, num_local, num_laplace = (
            len(config.local_ranks), len(config.local_step_sizes), len(config.laplace_step_sizes)
        )
        shape = (num_ranks, indices.size, num_local)
        local_log_alpha = np.full(shape, -np.inf)
        local_cost_change = np.full(shape, np.nan)
        local_jump = np.full(shape, np.nan)
        laplace_shape = (indices.size, num_laplace)
        laplace_log_alpha = np.full(laplace_shape, -np.inf)
        laplace_cost_change = np.full(laplace_shape, np.nan)
        laplace_jump = np.full(laplace_shape, np.nan)
        omega_squared = np.empty((indices.size, rank))
        seconds_metric = np.empty(indices.size)

        for position, index in enumerate(indices):
            state = np.asarray(chain[int(index) : int(index) + 1])[0].astype(np.float64)
            with steps.step(f"State {position + 1} of {indices.size} (sample {int(index)})"):
                cost, gradient, metrics, spectrum, seconds = cost_gradient_metrics(
                    state, config.local_ranks
                )
                omega_squared[position], seconds_metric[position] = spectrum, seconds
                full_matrix = metrics[full_rank].matrix
                noise = np.random.default_rng([config.seed, position]).standard_normal(rank)

                def score(
                    metric: Metric,
                    step_size: float,
                    proposal_rank: int | None,
                ) -> tuple[float, float, float]:
                    """Log acceptance ratio, cost change and squared jump of one proposal."""
                    proposal = propose(metric, gradient, step_size, noise)
                    jump = float(proposal.step @ (full_matrix @ proposal.step)) / rank
                    candidate = state + eigenvectors @ proposal.step
                    try:
                        new_cost = log_posterior.evaluate_cost(candidate)
                        if not np.isfinite(new_cost):
                            return -np.inf, np.nan, jump
                        new_gradient = eigenvectors.T @ log_posterior.evaluate_gradient(candidate)
                        if proposal_rank is not None:
                            gauss_newton = project_gauss_newton_hessian(
                                components, candidate, eigenvectors
                            )
                            new_metric = local_metrics(gauss_newton, eigenvalues, (proposal_rank,))[0][
                                proposal_rank
                            ]
                        else:
                            new_metric = metric
                    except (FloatingPointError, np.linalg.LinAlgError, ValueError):
                        return -np.inf, np.nan, jump
                    reverse = log_reverse(new_metric, new_gradient, step_size, proposal.step)
                    log_alpha = cost - new_cost + reverse - proposal.log_forward
                    return log_alpha, new_cost - cost, jump

                for step_position, step_size in enumerate(config.laplace_step_sizes):
                    values = score(laplace_metric, step_size, None)
                    (laplace_log_alpha[position, step_position],
                     laplace_cost_change[position, step_position],
                     laplace_jump[position, step_position]) = values
                for rank_position, local_rank in enumerate(config.local_ranks):
                    for step_position, step_size in enumerate(config.local_step_sizes):
                        values = score(metrics[local_rank], step_size, local_rank)
                        (local_log_alpha[rank_position, position, step_position],
                         local_cost_change[rank_position, position, step_position],
                         local_jump[rank_position, position, step_position]) = values
            logger.info(
                f"      state {position + 1}: Hessian projection {seconds:.1f} s, acceptance "
                f"(mean over steps) laplace "
                f"{np.mean(np.minimum(1.0, np.exp(laplace_log_alpha[position]))):.3f}, "
                f"local ranks {np.round(np.mean(np.minimum(1.0, np.exp(local_log_alpha[:, position])), axis=1), 3)}"
            )

        PmalaAcceptanceResults(
            eigenvalues=eigenvalues,
            state_indices=indices,
            omega_squared=omega_squared,
            local_ranks=np.asarray(config.local_ranks),
            local_step_sizes=np.asarray(config.local_step_sizes),
            laplace_step_sizes=np.asarray(config.laplace_step_sizes),
            local_log_alpha=local_log_alpha,
            local_cost_change=local_cost_change,
            local_jump=local_jump,
            laplace_log_alpha=laplace_log_alpha,
            laplace_cost_change=laplace_cost_change,
            laplace_jump=laplace_jump,
            seconds_metric=seconds_metric,
        ).save(self.results_dir(run_dir))

        local_acceptance = np.minimum(1.0, np.exp(local_log_alpha))
        laplace_acceptance = np.minimum(1.0, np.exp(laplace_log_alpha))
        metrics_out: Metrics = {
            "num_states": int(indices.size),
            "seconds_projection_median": float(np.median(seconds_metric)),
            "laplace_best_expected_jump": float(
                np.max(np.nanmean(laplace_acceptance * laplace_jump, axis=0))
            ),
        }
        for rank_position, local_rank in enumerate(config.local_ranks):
            metrics_out[f"rank_{local_rank}_best_expected_jump"] = float(
                np.max(np.nanmean(local_acceptance[rank_position] * local_jump[rank_position], axis=0))
            )
        return metrics_out

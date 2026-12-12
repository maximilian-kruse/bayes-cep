r"""The stiffest directions of the true Hessian against those of the Gauss-Newton Hessian.

The fixed masses of `StiffMassRun` use the Gauss-Newton Hessian, which drops the term
"residual times second derivative of the forward map". Their step limits (0.2 to 0.3) did not
carry over to the chains: PHMC with them accepted nothing at 0.04, as with the Laplace mass. This
run tests whether the missing term is the reason.

In the whitened coefficients of `StiffMassRun`, the operator is $W = F(I + V^T H V)F$ with
$F = \mathrm{diag}((1 + \lambda_i)^{-1/2})$. The Gauss-Newton operator applies the Gauss-Newton
$H$. The true one applies the Hessian of the misfit as a central difference of its gradient,

$$
H d \approx \frac{\nabla\Phi(u + h d) - \nabla\Phi(u - h d)}{2h},
$$

with $d = V F y$ for a unit vector $y$ and the whitened step $h$ (in units of the standard
deviation of the Laplace mass). The largest eigenvalues come from Lanczos on each operator. The
forward map runs in float32, so a difference with a small $h$ is noise: the run reports the
Rayleigh quotient of the Gauss-Newton top eigenvector for several $h$, and the top eigenvalues of
the finite-difference operator for the largest of them, the secant curvature a leapfrog step sees.

Classes:
    TrueHessianRunConfig: The posterior, the Laplace run, the chains, and the steps.
    TrueHessianResults: The arrays the run writes.
    TrueHessianRun: The run.
"""

from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import ClassVar, override

import numpy as np
from ls_bayesian.common.logging import BaseLogger
from ls_bayesian.mcmc.storage import open_zarr_samples
from scipy.sparse.linalg import LinearOperator, eigsh

from bayes_cep.laplace.hessian import GaussNewtonMisfitHessian
from bayes_cep.run.config import RunConfig
from bayes_cep.run.directories import ArrayRecord, resolve_repository_path
from bayes_cep.run.progress import StepReporter, describe_array
from bayes_cep.run.template import Metrics, Run
from single_runs.inference import InferenceProblemConfig, assemble_posterior_components
from single_runs.laplace import LaplaceResults
from single_runs.mass_stability import step_angle_limit


# ==================================================================================================
@dataclass(frozen=True)
class TrueHessianRunConfig(RunConfig):
    """The posterior, the Laplace run, the chains, and the finite-difference steps.

    Attributes:
        problem (InferenceProblemConfig): The posterior the chains sample.
        laplace_path (Path): The `results` directory of the Laplace run whose eigenpairs the chains
            use.
        chain_paths (tuple[Path, ...]): Zarr stores of finished chains of `problem`.
        burn_in (int): Samples discarded from the start of each chain.
        states_per_chain (int): States of each chain, evenly spaced after the burn-in.
        steps (tuple[float, ...]): Whitened steps $h$ of the finite difference, ascending; the
            Lanczos of the finite-difference operator uses the last.
        num_eigenvalues (int): Largest eigenvalues taken of each operator.
    """

    problem: InferenceProblemConfig
    laplace_path: Path
    chain_paths: tuple[Path, ...]
    burn_in: int
    states_per_chain: int
    steps: tuple[float, ...]
    num_eigenvalues: int

    def __post_init__(self) -> None:
        if len(self.chain_paths) == 0 or self.states_per_chain < 1 or self.burn_in < 0:
            raise ValueError("Chains, states_per_chain >= 1 and burn_in >= 0 are needed.")
        if len(self.steps) == 0 or min(self.steps) <= 0 or list(self.steps) != sorted(self.steps):
            raise ValueError("steps must be non-empty, positive and ascending.")
        if self.num_eigenvalues < 1:
            raise ValueError("num_eigenvalues must be positive.")


# ==================================================================================================
@dataclass(frozen=True)
class TrueHessianResults(ArrayRecord):
    """The arrays of a run; $S$ states, $E$ steps, $T$ eigenvalues.

    Attributes:
        steps (np.ndarray): The whitened steps $h$, shape `(E,)`.
        gauss_newton_top (np.ndarray): Largest eigenvalues of the Gauss-Newton operator at each
            state, descending, shape `(S, T)`.
        finite_difference_top (np.ndarray): The same for the finite-difference operator at the
            largest step, shape `(S, T)`.
        rayleigh (np.ndarray): Rayleigh quotient of the finite-difference operator at each step
            for the top Gauss-Newton eigenvector, shape `(S, E)`.
        gradient_noise (np.ndarray): Relative difference of the likelihood gradient at one state
            between two evaluations of $u$ and $u$ plus a perturbation of relative size 1e-7,
            shape `(S,)`.
    """

    FILE_NAMES: ClassVar[Mapping[str, str]] = {
        "steps": "steps.npy",
        "gauss_newton_top": "gauss_newton_top.npy",
        "finite_difference_top": "finite_difference_top.npy",
        "rayleigh": "rayleigh.npy",
        "gradient_noise": "gradient_noise.npy",
    }

    steps: np.ndarray
    gauss_newton_top: np.ndarray
    finite_difference_top: np.ndarray
    rayleigh: np.ndarray
    gradient_noise: np.ndarray


_FILES = TrueHessianResults.FILE_NAMES


# ==================================================================================================
class TrueHessianRun(Run[TrueHessianRunConfig]):
    """Compare the stiffest eigenvalues of the true and the Gauss-Newton Hessian at chain states."""

    config_type = TrueHessianRunConfig
    name = "true-hessian"
    outputs = {
        f"results/{_FILES['steps']}": "Whitened steps of the finite difference.",
        f"results/{_FILES['gauss_newton_top']}": "Top eigenvalues of the Gauss-Newton operator.",
        f"results/{_FILES['finite_difference_top']}": "Top eigenvalues of the finite-difference "
        "operator.",
        f"results/{_FILES['rayleigh']}": "Rayleigh quotients of the Gauss-Newton top vector.",
        f"results/{_FILES['gradient_noise']}": "Relative noise of the likelihood gradient.",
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
        log_posterior = components.to_log_posterior()
        laplace_dir = resolve_repository_path(config.laplace_path)
        eigenvalues = np.load(laplace_dir / LaplaceResults.FILE_NAMES["eigenvalues"])
        eigenvectors = np.load(laplace_dir / LaplaceResults.FILE_NAMES["eigenvectors"])
        size = eigenvalues.size
        logger.info(f"      {describe_array('eigenvalues', eigenvalues)}")
        root = 1.0 / np.sqrt(1.0 + eigenvalues)

        states = []
        for chain_path in config.chain_paths:
            chain = open_zarr_samples(resolve_repository_path(chain_path))
            indices = np.linspace(config.burn_in, chain.shape[0] - 1, config.states_per_chain)
            states.extend(np.asarray(chain[int(index)]) for index in indices.astype(int))
        num_states = len(states)
        num_steps = len(config.steps)
        top = config.num_eigenvalues

        gauss_newton_top = np.empty((num_states, top))
        finite_difference_top = np.empty((num_states, top))
        rayleigh = np.empty((num_states, num_steps))
        gradient_noise = np.empty(num_states)

        for position, state in enumerate(states):
            with steps.step(f"Eigenvalues at state {position + 1} of {num_states}"):
                gradient = log_posterior.evaluate_likelihood_gradient(state)
                shifted = log_posterior.evaluate_likelihood_gradient(state * (1.0 + 1e-7))
                gradient_noise[position] = np.linalg.norm(shifted - gradient) / np.linalg.norm(
                    gradient
                )

                hessian = GaussNewtonMisfitHessian(
                    components.forward_map, components.likelihood, state
                )

                def apply_gauss_newton(
                    y: np.ndarray, hessian: GaussNewtonMisfitHessian = hessian
                ) -> np.ndarray:
                    direction = eigenvectors @ (root * y)
                    return root * y + root * (eigenvectors.T @ hessian.apply(direction))

                def apply_difference(
                    y: np.ndarray, step: float, state: np.ndarray = state
                ) -> np.ndarray:
                    direction = eigenvectors @ (root * y)
                    offset = step * direction
                    plus = log_posterior.evaluate_likelihood_gradient(state + offset)
                    minus = log_posterior.evaluate_likelihood_gradient(state - offset)
                    product = (plus - minus) / (2.0 * step)
                    return root * y + root * (eigenvectors.T @ product)

                gauss_newton = LinearOperator(
                    (size, size), matvec=apply_gauss_newton, dtype=np.float64
                )
                values, vectors = eigsh(gauss_newton, k=top, which="LA", tol=1e-3)
                order = np.argsort(-values)
                gauss_newton_top[position] = values[order]
                leading = vectors[:, order[0]]
                for column, step in enumerate(config.steps):
                    rayleigh[position, column] = leading @ apply_difference(leading, step)

                largest = config.steps[-1]
                difference = LinearOperator(
                    (size, size),
                    matvec=lambda y, step=largest, state=state: apply_difference(y, step, state),
                    dtype=np.float64,
                )
                values, _ = eigsh(difference, k=top, which="LA", tol=1e-3)
                finite_difference_top[position] = np.sort(values)[::-1]
            logger.info(
                f"      state {position + 1}: GN {gauss_newton_top[position, 0]:.3e}, "
                f"FD {finite_difference_top[position, 0]:.3e}, "
                f"Rayleigh {np.array2string(rayleigh[position], precision=3)}, "
                f"gradient noise {gradient_noise[position]:.2e}"
            )

        TrueHessianResults(
            steps=np.asarray(config.steps),
            gauss_newton_top=gauss_newton_top,
            finite_difference_top=finite_difference_top,
            rayleigh=rayleigh,
            gradient_noise=gradient_noise,
        ).save(self.results_dir(run_dir))
        gauss_newton_limits = np.vectorize(step_angle_limit)(gauss_newton_top[:, 0])
        difference_limits = np.vectorize(step_angle_limit)(finite_difference_top[:, 0])
        return {
            "num_states": int(num_states),
            "median_gauss_newton_top": float(np.median(gauss_newton_top[:, 0])),
            "median_finite_difference_top": float(np.median(finite_difference_top[:, 0])),
            "median_step_limit_gauss_newton": float(np.median(gauss_newton_limits)),
            "median_step_limit_finite_difference": float(np.median(difference_limits)),
        }

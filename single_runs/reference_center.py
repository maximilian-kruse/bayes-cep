r"""Energy error of PHMC trajectories centred on the prior mean and on the Laplace mean.

The Laplace mass $K = \Gamma$ (the low-rank Gaussian $\nu = \mathcal N(\bar m_\nu, \Gamma)$ at the
MAP estimate $\bar m_\nu$) is used in two formulations of the same sampler, which differ only in the
reference measure the leapfrog rotation is centred on:

- `prior_centered`: reference $\mu_0 = \mathcal N(\bar m_0, C)$, the prior. The drift is $g = (I -
  \Gamma C^{-1})u - \Gamma\nabla\Phi$ with $u = m - \bar m_0$, as in the current `PHMCAlgorithm`.
- `laplace_centered`: reference $\nu = \mathcal N(\bar m_\nu, \Gamma)$, so $K = C_\nu$ and $g =
  -\Gamma\nabla\Delta$ with $w = m - \bar m_\nu$. The potential is relative to $\nu$ (Pinski,
  Simpson, Stuart, Weber 2015), $\Delta = \Phi - \Phi_\nu$, $\frac{d\mu}{d\nu} \propto
  \exp(-\Delta)$.

Both are the same Hamiltonian target and the same mass, so both are valid samplers; they differ
in the splitting of the leapfrog. For a Gaussian posterior and the exact Laplace mass the second
one is exact ($\nabla\Delta \equiv 0$), the first one has the constant kick $-\Gamma H(\bar m_0 -
a)$ whenever the prior mean differs from the centre $a$ of the likelihood.

With $d = m - \bar m_\nu$, $\Gamma^{-1} - C^{-1} = P\Lambda P^T$ and $P = C^{-1}V$ (the columns of
the Laplace eigenvectors, computed once),

$$
\Delta(m) = \Phi(m) - \tfrac12\, d^T P\Lambda P^T d
    + \langle d, C^{-1}(\bar m_\nu - \bar m_0)\rangle + \mathrm{const}, \qquad
\nabla\Delta(m) = \nabla\Phi(m) - P\Lambda P^T d + C^{-1}(\bar m_\nu - \bar m_0).
$$

The prior precision is applied to the columns of $V$ and to the smooth vector $\bar m_\nu - \bar
m_0$ only, never to a state.

At states of finished chains the run draws velocities from $\mathcal N(0, \Gamma)$ and integrates
the same trajectory in both formulations, for a few step angles.

Classes:
    LaplaceRelativeTargetMeasure: The potential $\Delta$ relative to the Laplace Gaussian.
    ReferenceCenterRunConfig: The posterior, the Laplace mass, the states and the trajectories.
    ReferenceCenterResults: The arrays the run writes.
    ReferenceCenterRun: The run.
"""

from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import ClassVar, override

import numpy as np
from ls_bayesian.common.logging import BaseLogger
from ls_bayesian.lowrank.eigensolvers import GeneralizedEigenpairs
from ls_bayesian.lowrank.gaussian import LowRankGaussian
from ls_bayesian.mcmc.algorithms.phmc import PHMCAlgorithm
from ls_bayesian.mcmc.centering import CenteredGaussianMeasure
from ls_bayesian.mcmc.measures import DifferentiableTargetMeasure
from ls_bayesian.mcmc.model import MCMCModel
from ls_bayesian.mcmc.storage import open_zarr_samples

from bayes_cep.laplace.reference_covariance import PriorReferenceCovariance
from bayes_cep.mcmc.measures import (
    LikelihoodTargetMeasure,
    LowRankGaussianMeasure,
    PriorGaussianMeasure,
)
from bayes_cep.run.config import RunConfig
from bayes_cep.run.directories import ArrayRecord, resolve_repository_path
from bayes_cep.run.progress import StepReporter
from bayes_cep.run.template import Metrics, Run
from single_runs.inference import InferenceProblemConfig, assemble_posterior_components
from single_runs.laplace import LaplaceResults

_VARIANT_NAMES = ("prior_centered", "laplace_centered")


# ==================================================================================================
class LaplaceRelativeTargetMeasure(DifferentiableTargetMeasure):
    r"""The potential $\Delta = \Phi - \Phi_\nu$ of the target relative to a low-rank Gaussian $\nu
    = \mathcal N(\bar m_\nu, \Gamma)$ with $\Gamma^{-1} = C^{-1} + P\Lambda P^T$, and its gradient.

    $\Delta(m) = \Phi(m) - \frac12 d^T P\Lambda P^T d + \langle d, q\rangle$ up to a constant, with
    $d = m - \bar m_\nu$ and $q = C^{-1}(\bar m_\nu - \bar m_0)$, $\bar m_0$ the prior mean. The
    state is the absolute field $m$ (the algorithm shifts it by the mean of $\nu$).
    """

    # ----------------------------------------------------------------------------------------------
    def __init__(
        self,
        target: DifferentiableTargetMeasure,
        laplace_mean: np.ndarray,
        eigenvalues: np.ndarray,
        prior_weighted_eigenvectors: np.ndarray,
        prior_precision_offset: np.ndarray,
    ) -> None:
        r"""Wrap `target`, the potential $\Phi$ relative to the prior.

        Args:
            target (DifferentiableTargetMeasure): Potential $\Phi$ and gradient, relative to the
                prior.
            laplace_mean (np.ndarray): Mean $\bar m_\nu$ of the Laplace Gaussian, shape `(n,)`.
            eigenvalues (np.ndarray): Eigenvalues $\lambda_i$ of the Laplace approximation, shape
                `(k,)`.
            prior_weighted_eigenvectors (np.ndarray): $P = C^{-1}V$, shape `(n, k)`.
            prior_precision_offset (np.ndarray): $q = C^{-1}(\bar m_\nu - \bar m_0)$, shape `(n,)`.
        """
        self._target = target
        self._mean = laplace_mean
        self._eigenvalues = eigenvalues
        self._weighted = prior_weighted_eigenvectors
        self._offset = prior_precision_offset

    # ----------------------------------------------------------------------------------------------
    @override
    def evaluate_potential(self, state: np.ndarray) -> float:
        difference = state - self._mean
        coefficients = self._weighted.T @ difference
        return float(
            self._target.evaluate_potential(state)
            - 0.5 * np.sum(self._eigenvalues * coefficients**2)
            + difference @ self._offset
        )

    # ----------------------------------------------------------------------------------------------
    @override
    def evaluate_gradient(self, state: np.ndarray) -> np.ndarray:
        difference = state - self._mean
        coefficients = self._eigenvalues * (self._weighted.T @ difference)
        return self._target.evaluate_gradient(state) - self._weighted @ coefficients + self._offset


# ==================================================================================================
@dataclass(frozen=True)
class ReferenceCenterRunConfig(RunConfig):
    """The posterior, the Laplace mass, the states and the trajectories.

    Attributes:
        problem (InferenceProblemConfig): The posterior the chains sample.
        map_estimate_path (Path): `.npy` file with the MAP estimate the Laplace run was centered at.
        laplace_path (Path): The `results` directory of the Laplace run: the Laplace mass.
        chain_paths (tuple[Path, ...]): Zarr stores of finished chains of `problem`.
        burn_in (int): Samples discarded from the start of each chain.
        states_per_chain (int): States of each chain, evenly spaced after the burn-in.
        step_widths (tuple[float, ...]): Step angles.
        num_steps (int): Leapfrog steps of a trajectory.
        num_velocities (int): Velocity draws per state.
        seed (int): Seed of the velocities.
    """

    problem: InferenceProblemConfig
    map_estimate_path: Path
    laplace_path: Path
    chain_paths: tuple[Path, ...]
    burn_in: int
    states_per_chain: int
    step_widths: tuple[float, ...]
    num_steps: int
    num_velocities: int
    seed: int

    def __post_init__(self) -> None:
        if len(self.chain_paths) == 0 or self.states_per_chain < 1 or self.burn_in < 0:
            raise ValueError("Chains, states_per_chain >= 1 and burn_in >= 0 are needed.")
        if len(self.step_widths) == 0 or min(self.step_widths) <= 0:
            raise ValueError("step_widths must be non-empty and positive.")
        if self.num_steps < 1 or self.num_velocities < 1:
            raise ValueError("num_steps and num_velocities must be positive.")


# ==================================================================================================
@dataclass(frozen=True)
class ReferenceCenterResults(ArrayRecord):
    """The arrays of a run; $S$ states, $D$ step angles, $R$ velocity draws.

    Attributes:
        step_widths (np.ndarray): The step angles, shape `(D,)`.
        energy_change_prior_centered (np.ndarray): $\\Delta H$ with the rotation centred on the
            prior mean, shape `(S, D, R)`.
        energy_change_laplace_centered (np.ndarray): $\\Delta H$ with the rotation centred on the
            Laplace mean, shape `(S, D, R)`.
        end_distance (np.ndarray): Euclidean distance of the end points of the two, in the angle,
            shape `(S, D, R)`.
    """

    FILE_NAMES: ClassVar[Mapping[str, str]] = {
        "step_widths": "step_widths.npy",
        "energy_change_prior_centered": "energy_change_prior_centered.npy",
        "energy_change_laplace_centered": "energy_change_laplace_centered.npy",
        "end_distance": "end_distance.npy",
    }

    step_widths: np.ndarray
    energy_change_prior_centered: np.ndarray
    energy_change_laplace_centered: np.ndarray
    end_distance: np.ndarray


_FILES = ReferenceCenterResults.FILE_NAMES


# ==================================================================================================
class ReferenceCenterRun(Run[ReferenceCenterRunConfig]):
    """Energy errors of the same PHMC trajectories centred on the prior and on the Laplace mean."""

    config_type = ReferenceCenterRunConfig
    name = "reference-center"
    outputs = {
        f"results/{_FILES['step_widths']}": "Step angles.",
        f"results/{_FILES['energy_change_prior_centered']}": "Energy error, prior-centred.",
        f"results/{_FILES['energy_change_laplace_centered']}": "Energy error, Laplace-centred.",
        f"results/{_FILES['end_distance']}": "Distance of the end points of the two.",
    }

    # ----------------------------------------------------------------------------------------------
    @override
    def input_files(self) -> list[Path]:
        return [
            *self.config.problem.input_files(),
            resolve_repository_path(self.config.map_estimate_path),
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
        prior = components.prior
        log_posterior = components.to_log_posterior()
        reference = PriorReferenceCovariance(prior)
        map_estimate = np.load(resolve_repository_path(config.map_estimate_path))
        laplace_dir = resolve_repository_path(config.laplace_path)
        eigenvalues = np.load(laplace_dir / LaplaceResults.FILE_NAMES["eigenvalues"])
        eigenvectors = np.load(laplace_dir / LaplaceResults.FILE_NAMES["eigenvectors"])
        laplace = LowRankGaussian(
            reference, GeneralizedEigenpairs(eigenvalues, eigenvectors), mean=map_estimate
        )
        laplace_measure = LowRankGaussianMeasure(laplace)

        target = LikelihoodTargetMeasure(log_posterior)
        prior_measure = PriorGaussianMeasure(prior)
        prior_mean = np.asarray(prior.mean_vector, dtype=np.float64)
        laplace_mean = np.asarray(map_estimate, dtype=np.float64)

        with steps.step("prior precision on the Laplace eigenvectors and the mean offset"):
            weighted = np.stack(
                [reference.apply_precision_operator(column) for column in eigenvectors.T], axis=1
            )
            offset = reference.apply_precision_operator(laplace_mean - prior_mean)
        relative_target = LaplaceRelativeTargetMeasure(
            target, laplace_mean, np.asarray(eigenvalues), weighted, offset
        )

        # The rotation is centred on the prior mean with the Laplace mass (current formulation), or
        # on the Laplace mean with the Laplace Gaussian as reference and as mass (K = C_nu).
        prior_centered = PHMCAlgorithm(
            MCMCModel(target=target, reference=prior_measure, approximation=laplace_measure),
            0.01,
            1,
        )
        laplace_centered = PHMCAlgorithm(
            MCMCModel(
                target=relative_target,
                reference=laplace_measure,
                approximation=CenteredGaussianMeasure(laplace_measure),
            ),
            0.01,
            1,
        )

        states = []
        for chain_path in config.chain_paths:
            chain = open_zarr_samples(resolve_repository_path(chain_path))
            indices = np.linspace(config.burn_in, chain.shape[0] - 1, config.states_per_chain)
            states.extend(np.asarray(chain[int(index)]) for index in indices.astype(int))

        num_states = len(states)
        shape = (num_states, len(config.step_widths), config.num_velocities)
        energy_prior = np.full(shape, np.nan)
        energy_laplace = np.full(shape, np.nan)
        distance = np.full(shape, np.nan)
        rng = np.random.default_rng(config.seed)

        for state_position, state in enumerate(states):
            for angle_position, angle in enumerate(config.step_widths):
                for draw in range(config.num_velocities):
                    velocity = laplace_measure.apply_covariance_factorization(
                        rng.normal(size=laplace_measure.random_vector_size)
                    )
                    with steps.step(
                        f"state {state_position + 1} of {num_states}, angle {angle}, "
                        f"draw {draw + 1}"
                    ):
                        by_prior = prior_centered.integrate(
                            state - prior_mean, velocity, angle, config.num_steps
                        )
                        by_laplace = laplace_centered.integrate(
                            state - laplace_mean, velocity, angle, config.num_steps
                        )
                    index = (state_position, angle_position, draw)
                    energy_prior[index] = by_prior.energy_change
                    energy_laplace[index] = by_laplace.energy_change
                    distance[index] = float(
                        np.linalg.norm(
                            (by_prior.position + prior_mean) - (by_laplace.position + laplace_mean)
                        )
                    )

        ReferenceCenterResults(
            step_widths=np.asarray(config.step_widths),
            energy_change_prior_centered=energy_prior,
            energy_change_laplace_centered=energy_laplace,
            end_distance=distance,
        ).save(self.results_dir(run_dir))

        metrics: Metrics = {"num_states": int(num_states)}
        for angle_position, angle in enumerate(config.step_widths):
            for name, energy in zip(_VARIANT_NAMES, (energy_prior, energy_laplace), strict=True):
                values = energy[:, angle_position]
                tag = f"{name}_angle{angle}"
                metrics[f"{tag}_median_abs"] = float(np.median(np.abs(values)))
                metrics[f"{tag}_acceptance"] = float(np.mean(np.minimum(1.0, np.exp(-values))))
        return metrics

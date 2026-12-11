r"""Energy error of PHMC trajectories with the previous and the current formulation.

The previous formulation worked on the angle $u$ with the prior mean $\bar m$ moved into the
potential (`MeanTiltedTargetMeasure`: $\Phi(u) - \langle C^{-1}\bar m, u\rangle$) and formed the
drift from the vector $C^{-1}u$, $g = u - K(\nabla\tilde\Phi + C^{-1}u)$ and its image $C^{-1}g$.
The current one works on $w = u - \bar m$ with the potential $\Phi(w + \bar m)$ and evaluates $g$
and $C^{-1}g$ from the low-rank structure of $K$, without a vector $C^{-1}u$ (`compute_drift`).
Both are the same Hamiltonian, so their energy errors agree up to rounding; the difference is the
rounding error the previous one made on this posterior.

At states of finished chains the run draws velocities from the mass $\mathcal N(0, K)$ and
integrates the same trajectory with both, for a few step angles, for the Laplace mass and for the
calibrated mass.

Classes:
    FormulationCheckRunConfig: The posterior, the masses, the states and the trajectories.
    FormulationCheckResults: The arrays the run writes.
    FormulationCheckRun: The run.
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
from ls_bayesian.mcmc.measures import GaussianMeasure
from ls_bayesian.mcmc.model import MCMCModel
from ls_bayesian.mcmc.storage import open_zarr_samples

from bayes_cep.laplace.calibration import CalibratedGaussianRecord
from bayes_cep.laplace.reference_covariance import PriorReferenceCovariance
from bayes_cep.mcmc.measures import (
    CenteredGaussianMeasure,
    LikelihoodTargetMeasure,
    LowRankGaussianMeasure,
    MeanTiltedTargetMeasure,
    PriorGaussianMeasure,
)
from bayes_cep.run.config import RunConfig
from bayes_cep.run.directories import ArrayRecord, resolve_repository_path
from bayes_cep.run.progress import StepReporter
from bayes_cep.run.template import Metrics, Run
from single_runs.inference import InferenceProblemConfig, assemble_posterior_components
from single_runs.laplace import LaplaceResults

_MASS_NAMES = ("laplace", "calibrated")


# ==================================================================================================
@dataclass(frozen=True)
class FormulationCheckRunConfig(RunConfig):
    """The posterior, the masses, the states and the trajectories.

    Attributes:
        problem (InferenceProblemConfig): The posterior the chains sample.
        map_estimate_path (Path): `.npy` file with the MAP estimate the Laplace run was centered at.
        laplace_path (Path): The `results` directory of the Laplace run: the Laplace mass.
        calibration_path (Path): The `results` directory of the calibration run: the calibrated
            mass.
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
    calibration_path: Path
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
class FormulationCheckResults(ArrayRecord):
    """The arrays of a run; $M$ masses (`laplace`, `calibrated`), $S$ states, $D$ step angles, $R$
    velocity draws.

    Attributes:
        step_widths (np.ndarray): The step angles, shape `(D,)`.
        energy_change_previous (np.ndarray): $\\Delta H$ of the previous formulation, shape
            `(M, S, D, R)`.
        energy_change_current (np.ndarray): $\\Delta H$ of the current one, shape `(M, S, D, R)`.
        end_distance (np.ndarray): Euclidean distance of the end points of the two, in the angle,
            shape `(M, S, D, R)`.
    """

    FILE_NAMES: ClassVar[Mapping[str, str]] = {
        "step_widths": "step_widths.npy",
        "energy_change_previous": "energy_change_previous.npy",
        "energy_change_current": "energy_change_current.npy",
        "end_distance": "end_distance.npy",
    }

    step_widths: np.ndarray
    energy_change_previous: np.ndarray
    energy_change_current: np.ndarray
    end_distance: np.ndarray


_FILES = FormulationCheckResults.FILE_NAMES


# ==================================================================================================
class _PreviousDriftMeasure(GaussianMeasure):
    r"""The mass with the drift of the previous formulation: $C^{-1}$ applied to the state."""

    # ----------------------------------------------------------------------------------------------
    def __init__(self, mass: GaussianMeasure, prior: PriorGaussianMeasure) -> None:
        self._mass = mass
        self._prior = prior

    # ----------------------------------------------------------------------------------------------
    @property
    @override
    def mean(self) -> np.ndarray:
        return self._mass.mean

    # ----------------------------------------------------------------------------------------------
    @property
    @override
    def random_vector_size(self) -> int:
        return self._mass.random_vector_size

    # ----------------------------------------------------------------------------------------------
    @override
    def apply_covariance_factorization(self, random_vector: np.ndarray) -> np.ndarray:
        return self._mass.apply_covariance_factorization(random_vector)

    # ----------------------------------------------------------------------------------------------
    @override
    def apply_covariance_operator(self, vector: np.ndarray) -> np.ndarray:
        return self._mass.apply_covariance_operator(vector)

    # ----------------------------------------------------------------------------------------------
    @override
    def apply_precision_operator(self, vector: np.ndarray) -> np.ndarray:
        return self._mass.apply_precision_operator(vector)

    # ----------------------------------------------------------------------------------------------
    @override
    def compute_drift(
        self, state: np.ndarray, gradient: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray]:
        score = gradient + self._prior.apply_precision_operator(state)
        drift = state - self._mass.apply_covariance_operator(score)
        return drift, self._prior.apply_precision_operator(drift)


# ==================================================================================================
class FormulationCheckRun(Run[FormulationCheckRunConfig]):
    """Energy errors of the same PHMC trajectories with the previous and the current formulation."""

    config_type = FormulationCheckRunConfig
    name = "formulation-check"
    outputs = {
        f"results/{_FILES['step_widths']}": "Step angles.",
        f"results/{_FILES['energy_change_previous']}": "Energy error, previous formulation.",
        f"results/{_FILES['energy_change_current']}": "Energy error, current formulation.",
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
        laplace = LowRankGaussian(
            reference,
            GeneralizedEigenpairs(
                np.load(laplace_dir / LaplaceResults.FILE_NAMES["eigenvalues"]),
                np.load(laplace_dir / LaplaceResults.FILE_NAMES["eigenvectors"]),
            ),
            mean=map_estimate,
        )
        calibrated = CalibratedGaussianRecord.load(
            resolve_repository_path(config.calibration_path)
        ).build_gaussian(reference, seed=0)

        states = []
        for chain_path in config.chain_paths:
            chain = open_zarr_samples(resolve_repository_path(chain_path))
            indices = np.linspace(config.burn_in, chain.shape[0] - 1, config.states_per_chain)
            states.extend(np.asarray(chain[int(index)]) for index in indices.astype(int))

        target = LikelihoodTargetMeasure(log_posterior)
        prior_measure = PriorGaussianMeasure(prior)
        shift = np.asarray(prior.mean_vector, dtype=np.float64)
        num_masses, num_states = len(_MASS_NAMES), len(states)
        shape = (num_masses, num_states, len(config.step_widths), config.num_velocities)
        previous_energy = np.full(shape, np.nan)
        current_energy = np.full(shape, np.nan)
        distance = np.full(shape, np.nan)
        rng = np.random.default_rng(config.seed)

        for mass_position, gaussian in enumerate((laplace, calibrated)):
            mass = LowRankGaussianMeasure(gaussian)
            current = PHMCAlgorithm(
                MCMCModel(target=target, reference=prior_measure, approximation=mass), 0.01, 1
            )
            previous = PHMCAlgorithm(
                MCMCModel(
                    target=MeanTiltedTargetMeasure(target, prior),
                    reference=CenteredGaussianMeasure(prior_measure),
                    approximation=_PreviousDriftMeasure(mass, prior_measure),
                ),
                0.01,
                1,
            )
            for state_position, state in enumerate(states):
                for angle_position, angle in enumerate(config.step_widths):
                    for draw in range(config.num_velocities):
                        velocity = mass.apply_covariance_factorization(
                            rng.normal(size=mass.random_vector_size)
                        )
                        with steps.step(
                            f"{_MASS_NAMES[mass_position]}, state {state_position + 1} of "
                            f"{num_states}, angle {angle}, draw {draw + 1}"
                        ):
                            new = current.integrate(state - shift, velocity, angle, config.num_steps)
                            old = previous.integrate(state, velocity, angle, config.num_steps)
                        index = (mass_position, state_position, angle_position, draw)
                        current_energy[index] = new.energy_change
                        previous_energy[index] = old.energy_change
                        distance[index] = float(np.linalg.norm(new.position + shift - old.position))

        FormulationCheckResults(
            step_widths=np.asarray(config.step_widths),
            energy_change_previous=previous_energy,
            energy_change_current=current_energy,
            end_distance=distance,
        ).save(self.results_dir(run_dir))

        metrics: Metrics = {"num_states": int(num_states)}
        for mass_position, mass_name in enumerate(_MASS_NAMES):
            for angle_position, angle in enumerate(config.step_widths):
                tag = f"{mass_name}_angle{angle}"
                old = previous_energy[mass_position, :, angle_position]
                new = current_energy[mass_position, :, angle_position]
                metrics[f"{tag}_median_abs_previous"] = float(np.median(np.abs(old)))
                metrics[f"{tag}_median_abs_current"] = float(np.median(np.abs(new)))
                metrics[f"{tag}_median_abs_difference"] = float(np.median(np.abs(old - new)))
                metrics[f"{tag}_acceptance_previous"] = float(np.mean(np.minimum(1.0, np.exp(-old))))
                metrics[f"{tag}_acceptance_current"] = float(np.mean(np.minimum(1.0, np.exp(-new))))
        return metrics

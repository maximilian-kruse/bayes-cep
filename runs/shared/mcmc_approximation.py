"""Gaussian approximations of the posterior for the MCMC run, and the initial state drawn from one.

Classes:
    ApproximationBuild: An approximation as the sampler needs it, with its eigenvalues.
    ComputedLaplaceApproximation: The Laplace approximation, computed in the run.
    StoredLaplaceApproximation: The Laplace approximation of a finished Laplace run.
    LaplaceSampleInitialState: Start the chain at a draw from the approximation.
"""

import logging
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from ls_bayesian.lowrank.eigensolvers import GeneralizedEigenpairs
from ls_bayesian.lowrank.gaussian import LowRankGaussian
from ls_bayesian.posterior.posterior import LogPosterior
from numpy.typing import NDArray
from pystuds.run import Metrics, StepReporter

from bayes_cep.mcmc.measures import LowRankGaussianMeasure
from bayes_cep.model.prior_view import PriorGaussianView
from runs.run_types.laplace import LaplaceEigenproblemSettings, LaplaceResults
from runs.shared.records import describe_array


# ==================================================================================================
@dataclass(frozen=True)
class ApproximationBuild:
    """A Gaussian approximation for the sampler, as built by the strategies of the run.

    Attributes:
        measure (LowRankGaussianMeasure): The approximation.
        eigenvalues (np.ndarray): Its eigenvalues, descending, shape `(rank,)`.
        metrics (Metrics): Entries of the metrics of the run that describe the approximation.
    """

    measure: LowRankGaussianMeasure
    eigenvalues: np.ndarray
    metrics: Metrics


# ==================================================================================================
@dataclass(frozen=True)
class ComputedLaplaceApproximation:
    r"""The low-rank Laplace approximation $\mathcal N(m_\mathrm{MAP}, \Gamma)$ computed in the run.

    The Gauss-Newton Hessian is evaluated and its eigenpairs computed inside the run (see
    [`LaplaceBuilder`][bayes_cep.laplace.builder.LaplaceBuilder]), so the run depends on the MAP
    estimate file only.

    Attributes:
        laplace (LaplaceEigenproblemSettings): Eigensolver and rank of the approximation.
        map_estimate_path (Path): `.npy` file with the MAP estimate, one angle [rad] per vertex,
            e.g. the `map_estimate.npy` of a MAP run of the same problem. The Hessian is evaluated
            and the approximation centered there.
    """

    laplace: LaplaceEigenproblemSettings
    map_estimate_path: Path

    def input_files(self, resolve_path: Callable[[Path], Path]) -> list[Path]:
        """The files the approximation is computed from, for the hashes of the run metadata."""
        return [resolve_path(self.map_estimate_path)]

    def build(
        self,
        log_posterior: LogPosterior,
        resolve_path: Callable[[Path], Path],
        steps: StepReporter,
        logger: logging.Logger,
    ) -> ApproximationBuild:
        """Evaluate the Hessian at the MAP estimate and compute its eigenpairs."""
        map_estimate = np.load(resolve_path(self.map_estimate_path))
        logger.info(f"      {describe_array('MAP estimate [rad]', map_estimate)}")
        approximation, seconds = self.laplace.compute_approximation(
            log_posterior, map_estimate, steps, logger
        )
        eigenvalues = approximation.eigenpairs.eigenvalues
        return ApproximationBuild(
            measure=LowRankGaussianMeasure(approximation.gaussian),
            eigenvalues=eigenvalues,
            metrics={"seconds_approximation": seconds},
        )


# ==================================================================================================
@dataclass(frozen=True)
class StoredLaplaceApproximation:
    r"""The low-rank Laplace approximation of a finished Laplace run, read from its eigenpairs.

    No Hessian eigenproblem is solved, so many chains share one approximation. It must belong to
    the posterior of the run (same data, prior and rank) and be centered at the MAP estimate it was
    computed at; its eigenvectors are $\Gamma_0^{-1}$-orthonormal for the prior of that posterior,
    which the shape check cannot verify.

    Attributes:
        laplace_path (Path): The `results` directory of a finished Laplace run of this posterior.
            Its eigenvalues and eigenvectors are hashed into the metadata of the run.
        map_estimate_path (Path): `.npy` file with the MAP estimate the Laplace run was centered at
            (its `map_estimate_path`). The approximation is centered there.
    """

    laplace_path: Path
    map_estimate_path: Path

    def input_files(self, resolve_path: Callable[[Path], Path]) -> list[Path]:
        """The files the approximation is read from, for the hashes of the run metadata."""
        laplace_directory = resolve_path(self.laplace_path)
        return [
            *(laplace_directory / LaplaceResults.FILE_NAMES[name] for name in _EIGENPAIR_FIELDS),
            resolve_path(self.map_estimate_path),
        ]

    def build(
        self,
        log_posterior: LogPosterior,
        resolve_path: Callable[[Path], Path],
        steps: StepReporter,
        logger: logging.Logger,
    ) -> ApproximationBuild:
        """Read the eigenpairs and wrap them with the prior of the posterior.

        Raises:
            ValueError: If the eigenvectors or the MAP estimate do not have one entry per vertex.
        """
        prior = log_posterior.prior
        map_estimate = np.load(resolve_path(self.map_estimate_path))
        logger.info(f"      {describe_array('MAP estimate [rad]', map_estimate)}")
        laplace_directory = resolve_path(self.laplace_path)
        with steps.step(f"Loading the Laplace approximation from {self.laplace_path}"):
            eigenvalues = np.load(laplace_directory / LaplaceResults.FILE_NAMES["eigenvalues"])
            eigenvectors = np.load(laplace_directory / LaplaceResults.FILE_NAMES["eigenvectors"])
        num_vertices = prior.mean_vector.shape[0]
        if eigenvectors.shape[0] != num_vertices or map_estimate.shape != (num_vertices,):
            raise ValueError(
                f"The Laplace approximation has {eigenvectors.shape[0]} vertices and the MAP "
                f"estimate {map_estimate.shape[0]}, the posterior {num_vertices}."
            )
        gaussian = LowRankGaussian(
            PriorGaussianView(prior),
            GeneralizedEigenpairs(eigenvalues, eigenvectors),
            mean=map_estimate,
        )
        logger.info(
            f"      {eigenvalues.size} eigenpairs, eigenvalues from {eigenvalues.max():.3e} down "
            f"to {eigenvalues.min():.3e}"
        )
        return ApproximationBuild(
            measure=LowRankGaussianMeasure(gaussian), eigenvalues=eigenvalues, metrics={}
        )


_EIGENPAIR_FIELDS = ("eigenvalues", "eigenvectors")


# ==================================================================================================
@dataclass(frozen=True)
class LaplaceSampleInitialState:
    r"""Start the chain at a draw $m_0 = m_\mathrm{MAP} + \widehat\Gamma\,\xi$ from the
    approximation.

    The standard normal vector $\xi$ is drawn from a generator seeded with `seed`, independent of
    the seed of the chain and of the sample seed of the approximation, so the start varies with
    `seed` alone. The approximation exists only inside the run, so unlike the strategies of
    [`InitialGuessStrategy`][bayes_cep.optimization.initial_guess.InitialGuessStrategy] this one is
    built from it; it needs an `approximation` in the configuration.

    Attributes:
        seed (int): Seed of the draw.
    """

    seed: int

    def build(self, approximation: LowRankGaussianMeasure) -> NDArray[np.float64]:
        """Draw the initial state, shape `(approximation.random_vector_size,)`."""
        random_vector = np.random.default_rng(self.seed).standard_normal(
            approximation.random_vector_size
        )
        return approximation.mean + approximation.apply_covariance_factorization(random_vector)

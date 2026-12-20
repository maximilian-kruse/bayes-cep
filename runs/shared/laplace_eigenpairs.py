"""The eigenpairs of a Laplace approximation, as the Laplace and the MCMC run share them.

Classes:
    LaplaceEigenproblemSettings: The eigenproblem of the approximation, in a configuration.
    LaplaceSpectrum: The eigenvalues of an approximation, as a run writes them.

Constants:
    EIGENVALUES_FILE_NAME: File of the eigenvalues, in a Laplace run and in a run that uses one.
    EIGENVECTORS_FILE_NAME: File of the eigenvectors of a Laplace run.
"""

import logging
import time
from collections.abc import Mapping
from dataclasses import dataclass
from typing import ClassVar

import numpy as np
from ls_bayesian.lowrank.eigensolvers import (
    RandomizedDoublePassSettings,
    RandomizedDoublePassSolver,
)
from ls_bayesian.posterior.posterior import LogPosterior
from numpy.typing import NDArray
from pystuds.run import StepReporter

from bayes_cep.laplace.builder import LaplaceApproximation, LaplaceBuilder, LaplaceSettings
from runs.shared.records import ArrayRecord, describe_array

EIGENVALUES_FILE_NAME = "hessian_eigenvalues.npy"
EIGENVECTORS_FILE_NAME = "hessian_eigenvectors.npy"


# ==================================================================================================
@dataclass(frozen=True)
class LaplaceEigenproblemSettings:
    """The eigenproblem of the Laplace approximation, in a form a run configuration can hold.

    The library settings ([`LaplaceSettings`][bayes_cep.laplace.builder.LaplaceSettings]) hold an
    eigensolver object, which a configuration cannot serialize; this holds the settings of the
    randomized double-pass solver instead and builds the library settings.

    Attributes:
        eigensolver (RandomizedDoublePassSettings): Oversampling and seed of the sketch.
        num_eigenvalues (int): Number of dominant eigenpairs to compute.
        minimum_eigenvalue (float): Eigenpairs with an eigenvalue at most this large are dropped.
    """

    eigensolver: RandomizedDoublePassSettings
    num_eigenvalues: int
    minimum_eigenvalue: float

    def build_settings(self) -> LaplaceSettings:
        """The settings of [`LaplaceBuilder`][bayes_cep.laplace.builder.LaplaceBuilder]."""
        return LaplaceSettings(
            eigensolver=RandomizedDoublePassSolver(self.eigensolver),
            num_eigenvalues=self.num_eigenvalues,
            minimum_eigenvalue=self.minimum_eigenvalue,
        )

    def compute_approximation(
        self,
        log_posterior: LogPosterior,
        map_estimate: NDArray[np.float64],
        steps: StepReporter,
        logger: logging.Logger,
    ) -> tuple[LaplaceApproximation, float]:
        """Evaluate the Hessian at the MAP estimate and compute its dominant eigenpairs.

        Args:
            log_posterior (LogPosterior): The posterior.
            map_estimate (np.ndarray): The point the approximation is centered at, one angle [rad]
                per vertex.
            steps (StepReporter): Reporter of the run, for the numbered progress steps.
            logger (logging.Logger): Logger of the run.

        Returns:
            tuple[LaplaceApproximation, float]: The approximation and the seconds it took.
        """
        start = time.perf_counter()
        with steps.step(
            f"Computing {self.num_eigenvalues} eigenpairs of the misfit Hessian "
            "(randomized double pass)"
        ):
            approximation = LaplaceBuilder(self.build_settings(), log_posterior).build(map_estimate)
        seconds = time.perf_counter() - start
        eigenvalues = approximation.eigenpairs.eigenvalues
        logger.info(f"      {describe_array('eigenvalues', eigenvalues)}")
        logger.info(
            f"      kept {eigenvalues.size} of {self.num_eigenvalues} eigenpairs; "
            f"smallest kept eigenvalue {eigenvalues[-1]:.3e} "
            "(directions beyond it are not corrected)"
        )
        return approximation, seconds


# ==================================================================================================
@dataclass(frozen=True)
class LaplaceSpectrum(ArrayRecord):
    r"""The eigenvalues of the Laplace approximation of a run.

    Attributes:
        eigenvalues (np.ndarray): Retained eigenvalues $\lambda_i$ of the misfit Hessian relative
            to the prior precision, in descending order, shape `(rank,)`.
    """

    FILE_NAMES: ClassVar[Mapping[str, str]] = {"eigenvalues": EIGENVALUES_FILE_NAME}

    eigenvalues: np.ndarray

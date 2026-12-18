r"""A prior seen as the Gaussian reference of the low-rank and MCMC subpackages of `ls_bayesian`.

Classes:
    PriorGaussianView: A `GaussianPrior` as a `ReferenceCovariance` and a `GaussianMeasure`.
"""

from typing import override

import numpy as np
from ls_bayesian.lowrank.interfaces import ReferenceCovariance
from ls_bayesian.mcmc.measures import GaussianMeasure
from ls_bayesian.posterior.interfaces import GaussianPrior
from numpy.typing import NDArray


# ==================================================================================================
class PriorGaussianView(ReferenceCovariance, GaussianMeasure):
    r"""The prior $\mathcal N(\bar m, C)$ as the reference covariance $C$ of a low-rank Gaussian
    and as the reference measure of an MCMC model, by delegation.

    `ls_bayesian.posterior`, `ls_bayesian.lowrank` and `ls_bayesian.mcmc` were developed
    independently, so a `GaussianPrior` implements neither of the other two interfaces. The mean of
    a Laplace approximation is the MAP estimate, which is passed to `LowRankGaussian` separately,
    so `ReferenceCovariance` does not use `mean`. `evaluate_negative_log_density` is inherited: it
    is concrete in terms of `mean` and `apply_precision_operator`.
    """

    def __init__(self, prior: GaussianPrior) -> None:
        """Wrap `prior`, e.g. `LogPosterior.prior`, so that the same prior serves all three."""
        self._prior = prior

    @property
    @override
    def mean(self) -> NDArray[np.float64]:
        return self._prior.mean_vector

    @property
    @override
    def random_vector_size(self) -> int:
        return self._prior.random_vector_size

    @override
    def apply_covariance_factorization(
        self, random_vector: NDArray[np.float64]
    ) -> NDArray[np.float64]:
        return self._prior.apply_covariance_factorization(random_vector)

    @override
    def apply_covariance_operator(self, vector: NDArray[np.float64]) -> NDArray[np.float64]:
        return self._prior.apply_covariance_operator(vector)

    @override
    def apply_precision_operator(self, vector: NDArray[np.float64]) -> NDArray[np.float64]:
        return self._prior.apply_precision_operator(vector)

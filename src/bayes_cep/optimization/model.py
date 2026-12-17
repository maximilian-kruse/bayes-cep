r"""Adapts a `LogPosterior` to the `OptimizationModel` interface.

Classes:
    CameronMartinPosteriorModel: `OptimizationModel` expressing a `LogPosterior`'s gradient in the
        prior's Cameron-Martin inner product.
"""

from typing import override

import numpy as np
from ls_bayesian.optimization.model import OptimizationModel
from ls_bayesian.posterior.posterior import LogPosterior


# ==================================================================================================
class CameronMartinPosteriorModel(OptimizationModel):
    r"""A `LogPosterior` in the prior's Cameron-Martin geometry.

    The inner product is $(u, v)_\text{CM} = (\mathcal{C}^{-1}u, v)$ with the prior covariance
    $\mathcal{C}$, and gradient and Hessian-vector product are its Riesz representers. With the
    likelihood gradient $d(m)$ (the transposed-Jacobian action, `evaluate_likelihood_gradient`) and
    the prior gradient $\mathcal{C}^{-1}(m - \bar m)$ the representer is

    $$g(m) = \mathcal{C}\,(d(m) + \mathcal{C}^{-1}(m - \bar m)) = \mathcal{C}\,d(m) + m - \bar m,$$

    so the prior part is the identity and needs no operator application. The same holds for the
    Gauss-Newton Hessian $H_\text{GN} + \mathcal{C}^{-1}$, where $H_\text{GN}$ is the misfit part.
    """

    # ----------------------------------------------------------------------------------------------
    def __init__(self, log_posterior: LogPosterior) -> None:
        r"""Wrap a `LogPosterior`.

        Args:
            log_posterior (LogPosterior): Negative log-posterior to minimize; its `prior`
                supplies the Cameron-Martin covariance and precision operators.
        """
        self._log_posterior = log_posterior
        self._prior = log_posterior.prior

    # ----------------------------------------------------------------------------------------------
    @override
    def evaluate_cost(
        self, parameter_vector: np.ndarray[tuple[int], np.dtype[np.float64]]
    ) -> float:
        return self._log_posterior.evaluate_cost(parameter_vector)

    # ----------------------------------------------------------------------------------------------
    @override
    def evaluate_gradient(
        self, parameter_vector: np.ndarray[tuple[int], np.dtype[np.float64]]
    ) -> np.ndarray[tuple[int], np.dtype[np.float64]]:
        likelihood_gradient = self._log_posterior.evaluate_likelihood_gradient(parameter_vector)
        return self._prior.apply_covariance_operator(likelihood_gradient) + (
            parameter_vector - self._prior.mean_vector
        )

    # ----------------------------------------------------------------------------------------------
    @override
    def evaluate_hessian_vector_product(
        self,
        parameter_vector: np.ndarray[tuple[int], np.dtype[np.float64]],
        direction_vector: np.ndarray[tuple[int], np.dtype[np.float64]],
    ) -> np.ndarray[tuple[int], np.dtype[np.float64]]:
        r"""Gauss-Newton Hessian-vector product $\mathcal{C}\,H_\text{GN}\hat m + \hat m$.

        Symmetric positive definite in the Cameron-Martin inner product. It omits the second
        derivative of the forward map, so it is not the exact Hessian.
        """
        misfit_product = self._log_posterior.evaluate_gauss_newton_hessian_vector_product(
            parameter_vector, direction_vector
        )
        return self._prior.apply_covariance_operator(misfit_product) + direction_vector

    # ----------------------------------------------------------------------------------------------
    @override
    def evaluate_inner_product(
        self,
        first_vector: np.ndarray[tuple[int], np.dtype[np.float64]],
        second_vector: np.ndarray[tuple[int], np.dtype[np.float64]],
    ) -> float:
        return float(first_vector @ self._prior.apply_precision_operator(second_vector))

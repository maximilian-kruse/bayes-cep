r"""The state-dependent preconditioner of the manifold MALA from the local Gauss-Newton Hessian.

With the Laplace eigenpairs $(\lambda_i, v_i)$, $V^T\Gamma_0^{-1}V = I$, the coefficients $c$ of a
state are its coordinates along $V$ and $K_c(u) = V^TH(u)V$ is the Gauss-Newton Hessian in them. The
preconditioner is the prior with the block of the $K$ coefficients changed to a metric $G(u)$,

$$
K(u)^{-1} = \Gamma_0^{-1} + \Gamma_0^{-1}V\,(G(u) - I)\,V^T\Gamma_0^{-1},
\qquad K(u) = \Gamma_0 - V(I - G(u)^{-1})V^T,
$$

so that the complement of the coefficients keeps the prior covariance (the "split" construction of
Beskos et al. 2017, Sec. 3.4) and $\log\det(K(u)^{-1}\Gamma_0) = \log\det G(u)$. The block metric
is the Laplace metric $\operatorname{diag}(1 + \lambda_i)$ with the sub-block of the `block_size`
coefficients of largest $\lambda$ replaced by that of $I + K_c(u)$; `block_size = 0` is the fixed
Laplace preconditioner and `block_size` at least the rank the full local metric.

Classes:
    LaplaceBlockGaussian: $\mathcal N(0, K(u))$ for one block metric.
    LaplaceBlockPreconditioner: The map $u\mapsto K(u)$.
"""

from collections.abc import Callable
from typing import override

import numpy as np
from ls_bayesian.mcmc.algorithms.mmala import LocalGaussian, StatePreconditioner
from scipy.linalg import solve_triangular

from bayes_cep.posterior.prior import FiberAnglePrior


# ==================================================================================================
class LaplaceBlockGaussian(LocalGaussian):
    """$\\mathcal N(0, K)$: the prior except for a block metric $G$ in the span of $V$."""

    # ----------------------------------------------------------------------------------------------
    def __init__(
        self,
        prior: FiberAnglePrior,
        eigenvectors: np.ndarray,
        prior_weighted_eigenvectors: np.ndarray,
        metric: np.ndarray,
    ) -> None:
        """Store the pieces.

        Args:
            prior (FiberAnglePrior): The reference measure, with covariance $\\Gamma_0$.
            eigenvectors (np.ndarray): $V$, shape `(n, K)`, $\\Gamma_0^{-1}$-orthonormal.
            prior_weighted_eigenvectors (np.ndarray): $\\Gamma_0^{-1}V$, shape `(n, K)`.
            metric (np.ndarray): $G$, symmetric positive definite, shape `(K, K)`.
        """
        self._prior = prior
        self._eigenvectors = eigenvectors
        self._prior_weighted = prior_weighted_eigenvectors
        self._metric = metric
        self._cholesky = np.linalg.cholesky(metric)
        self._log_det = 2.0 * float(np.sum(np.log(np.diag(self._cholesky))))
        self._inverse_correction = np.eye(metric.shape[0]) - np.linalg.inv(metric)

    # ----------------------------------------------------------------------------------------------
    @property
    @override
    def random_vector_size(self) -> int:
        return self._prior.random_vector_size

    # ----------------------------------------------------------------------------------------------
    @property
    @override
    def log_determinant_ratio(self) -> float:
        return self._log_det

    # ----------------------------------------------------------------------------------------------
    @override
    def apply_covariance_operator(
        self, vector: np.ndarray[tuple[int], np.dtype[np.float64]]
    ) -> np.ndarray[tuple[int], np.dtype[np.float64]]:
        return self._prior.apply_covariance_operator(vector) - self._eigenvectors @ (
            self._inverse_correction @ (self._eigenvectors.T @ vector)
        )

    # ----------------------------------------------------------------------------------------------
    @override
    def apply_precision_operator(
        self, vector: np.ndarray[tuple[int], np.dtype[np.float64]]
    ) -> np.ndarray[tuple[int], np.dtype[np.float64]]:
        weighted = self._prior.apply_precision_operator(vector)
        coefficients = self._eigenvectors.T @ weighted
        return weighted + self._prior_weighted @ (
            (self._metric - np.eye(self._metric.shape[0])) @ coefficients
        )

    # ----------------------------------------------------------------------------------------------
    @override
    def compute_drift(
        self,
        state: np.ndarray[tuple[int], np.dtype[np.float64]],
        gradient: np.ndarray[tuple[int], np.dtype[np.float64]],
    ) -> tuple[
        np.ndarray[tuple[int], np.dtype[np.float64]], np.ndarray[tuple[int], np.dtype[np.float64]]
    ]:
        """$g = VDP^Tu - K\\nabla\\Phi$ and $\\Gamma_0^{-1}g = PD(P^Tu + V^T\\nabla\\Phi) -
        \\nabla\\Phi$, $D = I - G^{-1}$, $P = \\Gamma_0^{-1}V$: no reference precision is applied
        to the state or the gradient."""
        deviation = self._inverse_correction @ (self._prior_weighted.T @ state)
        gradient_coefficients = self._inverse_correction @ (self._eigenvectors.T @ gradient)
        drift = self._eigenvectors @ deviation - self.apply_covariance_operator(gradient)
        precision_drift = self._prior_weighted @ (deviation + gradient_coefficients) - gradient
        return drift, precision_drift

    # ----------------------------------------------------------------------------------------------
    @override
    def apply_covariance_factorization(
        self, random_vector: np.ndarray[tuple[int], np.dtype[np.float64]]
    ) -> np.ndarray[tuple[int], np.dtype[np.float64]]:
        """$z + V(R - I)V^T\\Gamma_0^{-1}z$, $z\\sim\\mathcal N(0,\\Gamma_0)$, $RR^T = G^{-1}$,
        $R = L^{-T}$; its covariance is $\\Gamma_0 + V(G^{-1} - I)V^T = K$."""
        sample = self._prior.apply_covariance_factorization(random_vector)
        coefficients = self._eigenvectors.T @ self._prior.apply_precision_operator(sample)
        rotated = solve_triangular(self._cholesky.T, coefficients, lower=False)
        return sample + self._eigenvectors @ (rotated - coefficients)


# ==================================================================================================
class LaplaceBlockPreconditioner(StatePreconditioner):
    """The state-dependent preconditioner $K(u)$ of the module docstring.

    Attributes:
        num_gauss_newton_evaluations (int): Number of Gauss-Newton Hessians computed.
    """

    # ----------------------------------------------------------------------------------------------
    def __init__(
        self,
        prior: FiberAnglePrior,
        eigenvalues: np.ndarray,
        eigenvectors: np.ndarray,
        gauss_newton: Callable[[np.ndarray, np.ndarray], np.ndarray],
        block_size: int,
    ) -> None:
        """Precompute $\\Gamma_0^{-1}V$.

        Args:
            prior (FiberAnglePrior): The reference measure.
            eigenvalues (np.ndarray): Laplace eigenvalues $\\lambda_i$, `(K,)`.
            eigenvectors (np.ndarray): $V$, `(n, K)`.
            gauss_newton (Callable): State and the indices of the local block to the block
                $V_D^TH(u)V_D$ of $K_c(u) = V^TH(u)V$, `(D, D)`: one product per index.
            block_size (int): Number of coefficients with the local metric; 0 for none.
        """
        if block_size < 0:
            raise ValueError(f"block_size must be non-negative, got {block_size}.")
        self._prior = prior
        self._eigenvalues = eigenvalues
        self._eigenvectors = eigenvectors
        self._gauss_newton = gauss_newton
        self._block_size = min(block_size, eigenvalues.size)
        self._leading = np.argsort(-eigenvalues)[: self._block_size]
        self._prior_weighted = np.stack(
            [prior.apply_precision_operator(eigenvectors[:, i]) for i in range(eigenvalues.size)],
            axis=1,
        )
        self.num_gauss_newton_evaluations = 0
        self._fixed: LaplaceBlockGaussian | None = None

    # ----------------------------------------------------------------------------------------------
    @override
    def at(self, state: np.ndarray[tuple[int], np.dtype[np.float64]]) -> LaplaceBlockGaussian:
        metric = np.diag(1.0 + self._eigenvalues)
        if self._block_size == 0:
            if self._fixed is None:
                self._fixed = self._build(metric)
            return self._fixed
        block = np.eye(self._block_size) + self._gauss_newton(state, self._leading)
        self.num_gauss_newton_evaluations += 1
        metric[np.ix_(self._leading, self._leading)] = block
        return self._build(0.5 * (metric + metric.T))

    # ----------------------------------------------------------------------------------------------
    def _build(self, metric: np.ndarray) -> LaplaceBlockGaussian:
        return LaplaceBlockGaussian(self._prior, self._eigenvectors, self._prior_weighted, metric)


# ==================================================================================================
class FixedMetricPreconditioner(StatePreconditioner):
    r"""The same $K$ at every state: the prior except for a given metric $G$ in the span of $V$.

    With the Hamiltonian of `MHMCAlgorithm` this is PHMC with the mass $K$ (its energy error and
    chain are those of `PHMCAlgorithm`, unit-tested). $G$ is the precision of the coefficients
    $c = V^T\Gamma_0^{-1}u$; the Laplace approximation is $G = \mathrm{diag}(1 + \lambda_i)$.
    """

    # ----------------------------------------------------------------------------------------------
    def __init__(
        self, prior: FiberAnglePrior, eigenvectors: np.ndarray, metric: np.ndarray
    ) -> None:
        """Precompute $\\Gamma_0^{-1}V$ and the Gaussian.

        Args:
            prior (FiberAnglePrior): The reference measure.
            eigenvectors (np.ndarray): $V$, `(n, K)`, $\\Gamma_0^{-1}$-orthonormal.
            metric (np.ndarray): $G$, symmetric positive definite, `(K, K)`.

        Raises:
            ValueError: If the metric does not match the eigenvectors or is not symmetric.
        """
        size = eigenvectors.shape[1]
        if metric.shape != (size, size):
            raise ValueError(f"The metric has shape {metric.shape}, expected {(size, size)}.")
        if not np.allclose(metric, metric.T, rtol=1e-8, atol=1e-10 * np.abs(metric).max()):
            raise ValueError("The metric is not symmetric.")
        prior_weighted = np.stack(
            [prior.apply_precision_operator(eigenvectors[:, i]) for i in range(size)], axis=1
        )
        self._local = LaplaceBlockGaussian(
            prior, eigenvectors, prior_weighted, 0.5 * (metric + metric.T)
        )

    # ----------------------------------------------------------------------------------------------
    @override
    def at(self, state: np.ndarray[tuple[int], np.dtype[np.float64]]) -> LaplaceBlockGaussian:
        return self._local

r"""The Gaussian priors of the fiber field, built on `ls_bayesian`'s SPDE prior.

Classes:
    PriorParameters: Bilaplacian SPDE parameters of the fiber-angle field.
    FiberAnglePrior: `GaussianPrior` adapter delegating to an `ls_bayesian` `SPDEPrior`.
    FiberVectorPrior: Two independent angle priors on the components of the doubled-angle vector.
    PriorGaussianView: A `GaussianPrior` as the reference of the low-rank and MCMC subpackages of
        `ls_bayesian`.

Functions:
    build_fiber_angle_prior: Build a `FiberAnglePrior` from a mean, parameters and a mesh.
    build_fiber_vector_prior: Build a `FiberVectorPrior` likewise.
    compute_component_seeds: The seeds of the two components of a vector prior.
"""

from collections.abc import Callable
from dataclasses import dataclass, replace
from typing import override

import dolfinx as dlx
import numpy as np
from ls_bayesian.common.logging import BaseLogger
from ls_bayesian.lowrank.interfaces import ReferenceCovariance
from ls_bayesian.mcmc.measures import GaussianMeasure
from ls_bayesian.posterior import interfaces
from ls_bayesian.spde_prior import builder, spde_prior, strategies
from numpy.typing import NDArray


# ==================================================================================================
@dataclass(frozen=True)
class PriorParameters:
    r"""Bilaplacian SPDE parameters of the fiber-angle field.

    There are no defaults: the reference values are in `runs.shared.reference`.

    Attributes:
        kappa (float): SPDE parameter $\kappa > 0$, controlling correlation length.
        tau (float): SPDE parameter $\tau > 0$, controlling marginal variance.
        seed (int): Random seed for prior sampling.
    """

    kappa: float
    tau: float
    seed: int


# ==================================================================================================
class FiberAnglePrior(interfaces.GaussianPrior):
    """`GaussianPrior` adapter delegating to an `ls_bayesian` `SPDEPrior`.

    `SPDEPrior` already matches the `GaussianPrior` interface structurally, but per `ls_bayesian`'s
    own architecture is not coupled to that interface directly (subpackages there don't import each
    other); this adapter makes the connection explicit for use in this package, by delegation.
    """

    def __init__(self, prior: spde_prior.SPDEPrior) -> None:
        """Wrap an already-built `SPDEPrior`."""
        self._prior = prior

    @property
    @override
    def random_vector_size(self) -> int:
        return self._prior.random_vector_size

    @property
    @override
    def mean_vector(self) -> NDArray[np.float64]:
        return self._prior.mean_vector

    @override
    def evaluate_cost(self, parameter_vector: NDArray[np.float64]) -> float:
        return self._prior.evaluate_cost(parameter_vector)

    @override
    def evaluate_gradient(self, parameter_vector: NDArray[np.float64]) -> NDArray[np.float64]:
        return self._prior.evaluate_gradient(parameter_vector)

    @override
    def evaluate_hessian_vector_product(
        self, direction_vector: NDArray[np.float64]
    ) -> NDArray[np.float64]:
        return self._prior.evaluate_hessian_vector_product(direction_vector)

    @override
    def generate_sample(self) -> NDArray[np.float64]:
        return self._prior.generate_sample()

    @override
    def apply_covariance_operator(
        self, parameter_vector: NDArray[np.float64]
    ) -> NDArray[np.float64]:
        return self._prior.apply_covariance_operator(parameter_vector)

    @override
    def apply_covariance_factorization(
        self, random_vector: NDArray[np.float64]
    ) -> NDArray[np.float64]:
        return self._prior.apply_covariance_factorization(random_vector)

    @override
    def apply_precision_operator(
        self, parameter_vector: NDArray[np.float64]
    ) -> NDArray[np.float64]:
        return self._prior.apply_precision_operator(parameter_vector)


# ==================================================================================================
class FiberVectorPrior(interfaces.GaussianPrior):
    r"""Prior of the doubled-angle vector field $[u_1; u_2]$: two independent angle priors.

    The parameter vector stacks the two components, $[u_1; u_2]$ with one value per vertex each, and
    so do a sample and the random vector of the covariance factorization (the latter at the
    `random_vector_size` of the first component). The components are
    [`FiberAnglePrior`][bayes_cep.model.prior.FiberAnglePrior]s with the same $\kappa$ and $\tau$
    and different seeds (`compute_component_seeds`), so that $u_1$ and $u_2$ are independent draws.
    The cost is the sum of the two costs and every operator is block diagonal.
    """

    def __init__(
        self, first_component_prior: FiberAnglePrior, second_component_prior: FiberAnglePrior
    ) -> None:
        """Compose the priors of $u_1$ and $u_2$.

        Raises:
            ValueError: If the components do not have the same number of parameters and random
                numbers.
        """
        first_size = first_component_prior.mean_vector.shape[0]
        if (
            second_component_prior.mean_vector.shape[0] != first_size
            or second_component_prior.random_vector_size != first_component_prior.random_vector_size
        ):
            raise ValueError("Both components of the vector prior must be priors on the same mesh.")
        self._first = first_component_prior
        self._second = second_component_prior
        self._component_size = first_size
        self._component_random_size = first_component_prior.random_vector_size

    def _apply_blockwise(
        self,
        operation: Callable[[FiberAnglePrior, NDArray[np.float64]], NDArray[np.float64]],
        vector: NDArray[np.float64],
        half_size: int,
    ) -> NDArray[np.float64]:
        """Apply `operation` to each half of the stacked `vector` with the prior of its component
        and stack the results.

        Raises:
            ValueError: If `vector` does not have shape `(2 * half_size,)`.
        """
        first, second = self._split_in_halves(vector, half_size)
        return np.concatenate([operation(self._first, first), operation(self._second, second)])

    @staticmethod
    def _split_in_halves(
        vector: NDArray[np.float64], half_size: int
    ) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
        """The two halves of a stacked vector of shape `(2 * half_size,)`."""
        if vector.shape != (2 * half_size,):
            raise ValueError(f"Expected a vector of shape ({2 * half_size},), got {vector.shape}.")
        return vector[:half_size], vector[half_size:]

    @property
    @override
    def random_vector_size(self) -> int:
        return 2 * self._component_random_size

    @property
    @override
    def mean_vector(self) -> NDArray[np.float64]:
        return np.concatenate([self._first.mean_vector, self._second.mean_vector])

    @override
    def evaluate_cost(self, parameter_vector: NDArray[np.float64]) -> float:
        first, second = self._split_in_halves(parameter_vector, self._component_size)
        return self._first.evaluate_cost(first) + self._second.evaluate_cost(second)

    @override
    def evaluate_gradient(self, parameter_vector: NDArray[np.float64]) -> NDArray[np.float64]:
        return self._apply_blockwise(
            lambda prior, part: prior.evaluate_gradient(part),
            parameter_vector,
            self._component_size,
        )

    @override
    def evaluate_hessian_vector_product(
        self, direction_vector: NDArray[np.float64]
    ) -> NDArray[np.float64]:
        return self._apply_blockwise(
            lambda prior, part: prior.evaluate_hessian_vector_product(part),
            direction_vector,
            self._component_size,
        )

    @override
    def generate_sample(self) -> NDArray[np.float64]:
        return np.concatenate([self._first.generate_sample(), self._second.generate_sample()])

    @override
    def apply_covariance_operator(
        self, parameter_vector: NDArray[np.float64]
    ) -> NDArray[np.float64]:
        return self._apply_blockwise(
            lambda prior, part: prior.apply_covariance_operator(part),
            parameter_vector,
            self._component_size,
        )

    @override
    def apply_covariance_factorization(
        self, random_vector: NDArray[np.float64]
    ) -> NDArray[np.float64]:
        return self._apply_blockwise(
            lambda prior, part: prior.apply_covariance_factorization(part),
            random_vector,
            self._component_random_size,
        )

    @override
    def apply_precision_operator(
        self, parameter_vector: NDArray[np.float64]
    ) -> NDArray[np.float64]:
        return self._apply_blockwise(
            lambda prior, part: prior.apply_precision_operator(part),
            parameter_vector,
            self._component_size,
        )


def build_fiber_angle_prior(
    dlx_mesh: dlx.mesh.Mesh,
    mean_vector: NDArray[np.float64],
    parameters: PriorParameters,
    logger: BaseLogger | None = None,
) -> FiberAnglePrior:
    """Build a `FiberAnglePrior` (Bilaplacian SPDE) on the given dolfinx mesh.

    Args:
        dlx_mesh (dlx.mesh.Mesh): Dolfinx mesh to build the prior on, e.g. via
            `bayes_cep.mesh.io.create_dolfinx_mesh`.
        mean_vector (np.ndarray): Prior mean angle field, given on mesh vertices.
        parameters (PriorParameters): Bilaplacian SPDE parameters.
        logger (BaseLogger | None, optional): Logger for the prior's evaluation diagnostics
            (`evaluate_cost`/`evaluate_gradient`/`evaluate_hessian_vector_product`). Nothing is
            logged if `None`. Defaults to `None`.

    Returns:
        FiberAnglePrior: The assembled fiber-angle prior.
    """
    prior_settings = builder.SPDEPriorSettings(
        mesh=dlx_mesh,
        mean_vector=mean_vector,
        kappa=parameters.kappa,
        tau=parameters.tau,
        seed=parameters.seed,
    )
    prior_builder = builder.SPDEPriorBuilder(
        prior_settings, strategies.BilaplacianComponentStrategy(), logger=logger
    )
    return FiberAnglePrior(prior_builder.build())


def build_fiber_vector_prior(
    dlx_mesh: dlx.mesh.Mesh,
    mean_vector: NDArray[np.float64],
    parameters: PriorParameters,
    logger: BaseLogger | None = None,
) -> FiberVectorPrior:
    """Build a `FiberVectorPrior`: two angle priors with seeds derived from `parameters.seed`.

    The two seeds come from one `numpy.random.SeedSequence` of `parameters.seed`, so the
    components are independent, and the seeds of two different `parameters.seed` never share a
    component (with `seed` and `seed + 1` they would, and a study over seeds would get
    overlapping replicates).

    Args:
        dlx_mesh (dlx.mesh.Mesh): Dolfinx mesh to build the prior on.
        mean_vector (np.ndarray): Prior mean of the stacked vector $[u_1; u_2]$, shape
            `(2 * num_vertices,)`.
        parameters (PriorParameters): Bilaplacian SPDE parameters, the same for both components.
        logger (BaseLogger | None, optional): Logger for the prior's evaluation diagnostics.
            Defaults to `None`.

    Returns:
        FiberVectorPrior: The assembled prior.

    Raises:
        ValueError: If `mean_vector` has an odd size.
    """
    if mean_vector.ndim != 1 or mean_vector.size % 2 != 0:
        raise ValueError(
            f"Expected a stacked mean of two components, got shape {mean_vector.shape}."
        )
    first_mean, second_mean = mean_vector.reshape(2, -1)
    first_seed, second_seed = compute_component_seeds(parameters.seed)
    return FiberVectorPrior(
        build_fiber_angle_prior(
            dlx_mesh, first_mean, replace(parameters, seed=first_seed), logger=logger
        ),
        build_fiber_angle_prior(
            dlx_mesh, second_mean, replace(parameters, seed=second_seed), logger=logger
        ),
    )


def compute_component_seeds(seed: int) -> tuple[int, int]:
    """The seeds of the two components of a vector prior of the seed `seed`.

    Both are drawn from `numpy.random.SeedSequence(seed)`, whose entropy mixing makes the streams
    of different `seed` values independent of each other, not shifted copies.
    """
    first, second = np.random.SeedSequence(seed).generate_state(2)
    return int(first), int(second)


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

    def __init__(self, prior: interfaces.GaussianPrior) -> None:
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

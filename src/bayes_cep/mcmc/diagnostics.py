r"""Convergence diagnostics of MCMC samples of fiber-angle fields, for the axial (mod-$\pi$) angle.

The fiber angle is only defined modulo $\pi$ (see `bayes_cep.statistics.axial_statistics`), so the
autocorrelation of the raw angle is meaningless: a chain that hops between $\theta$ and
$\theta \pm \pi$ would look uncorrelated although it describes one orientation. Each vertex is
therefore represented by

$$
s_t = \sin\bigl(2(\theta_t - \mu)\bigr), \qquad c_t = \cos\bigl(2(\theta_t - \mu)\bigr),
$$

with $\mu$ the axial mean of the chain(s) at that vertex. Both are invariant under
$\theta \to \theta + \pi$. For a concentrated posterior $s \approx 2(\theta - \mu)$, so that its
effective sample size is that of the angle itself; but $s$ alone is not one-to-one (the deviations
$\delta$ and $\pi/2 - \delta$ agree), so chains in different orientations can look alike in $s$. The
pair $(s, c)$ determines the axial angle, and every diagnostic is computed for both: reported are
the smaller effective sample size, the larger R-hat and the autocorrelation of the component with
the smaller effective sample size.

The effective sample size and the autocorrelation are those of `ls_bayesian.mcmc.diagnostics`
(Vehtari et al., 2021; split chains, Geyer's initial monotone sequence). The vertices are processed
in blocks: for each block the angles of all samples are read (from a Zarr chain on disk only the
chunks of these vertices), transformed and passed on, so memory is $O(M N b)$ for $M$ chains of $N$
samples and a block of $b$ vertices, independent of the number of vertices.

The chains of several runs are pooled from what each of them recorded (`pool_chain_moments`: the
axial mean and variance, a between/within R-hat estimate and the sum of the effective sample sizes)
and, from their samples, with the split R-hat (`compute_axial_r_hat`), the effective sample size of
all chains together and a credible interval (`compute_axial_credible_interval`).

Classes:
    ChainMoments: The axial mean, variance and effective sample size of one chain.
    PooledChains: The pooled axial mean and variance, R-hat estimate and effective sample size.

Functions:
    compute_axial_effective_sample_size: Effective sample size per vertex.
    compute_axial_autocorrelation: Autocorrelation function per vertex, at all lags.
    pool_chain_moments: Pool the axial means and variances of several chains.
    compute_axial_r_hat: Split R-hat per vertex.
    compute_axial_credible_interval: Equal-tailed credible interval of the angle per vertex.
"""

from collections.abc import Callable, Sequence
from dataclasses import dataclass

import numpy as np
from ls_bayesian.mcmc import diagnostics as ls_bayesian_diagnostics
from ls_bayesian.mcmc.storage import SampleArray, read_columns
from numpy.typing import NDArray

from bayes_cep.statistics.axial_statistics import (
    compute_axial_sine_deviation,
    wrap_axial_angles,
)

# Number of vertices whose full time series are read and transformed at once.
DEFAULT_VERTEX_BLOCK_SIZE = 64


def compute_axial_effective_sample_size(
    chains: Sequence[SampleArray],
    burn_in: int = 0,
    vertex_indices: NDArray[np.integer] | None = None,
    split: bool = True,
    vertex_block_size: int = DEFAULT_VERTEX_BLOCK_SIZE,
) -> NDArray[np.float64]:
    r"""Compute the effective sample size of angle samples, per vertex.

    The smaller of the effective sample sizes of $\sin(2(\theta - \mu))$ and
    $\cos(2(\theta - \mu))$, with $\mu$ the axial mean over all chains and samples after the
    burn-in; see `ls_bayesian.mcmc.diagnostics.compute_effective_sample_size` for the estimator. The
    autocorrelation time of a vertex is $M N / \mathrm{ESS}$ for the $M N$ samples of the (half-)
    chains used.

    Args:
        chains (Sequence[SampleArray]): Angle samples in radians of one or more chains of equal
            shape `(num_samples, num_vertices)`, NumPy or Zarr arrays.
        burn_in (int): Number of leading samples to discard per chain. Defaults to `0`.
        vertex_indices (np.ndarray | None): Vertices to evaluate, shape `(num_selected,)`. Defaults
            to `None`, i.e. all vertices.
        split (bool): Whether to split every chain into two halves. Defaults to `True`.
        vertex_block_size (int): Number of vertices processed at once. Defaults to
            `DEFAULT_VERTEX_BLOCK_SIZE`.

    Returns:
        np.ndarray: Effective sample size, shape `(num_selected,)`; the number of samples
            used for a vertex whose angle is constant (no autocorrelation to correct for).

    Raises:
        ValueError: If the chains, `burn_in` or `vertex_block_size` are invalid, see
            `ls_bayesian.mcmc.diagnostics.compute_effective_sample_size`.
    """
    return _map_over_vertex_blocks(
        chains,
        burn_in,
        vertex_indices,
        vertex_block_size,
        lambda sines, cosines: np.minimum(
            *(
                ls_bayesian_diagnostics.compute_effective_sample_size(
                    values, split=split, component_block_size=vertex_block_size
                )
                for values in (sines, cosines)
            )
        ),
        np.concatenate,
    )


def compute_axial_autocorrelation(
    chains: Sequence[SampleArray],
    burn_in: int = 0,
    vertex_indices: NDArray[np.integer] | None = None,
    split: bool = True,
    vertex_block_size: int = DEFAULT_VERTEX_BLOCK_SIZE,
) -> NDArray[np.float64]:
    r"""Compute the autocorrelation function of angle samples, per vertex.

    The pooled autocorrelation (see `ls_bayesian.mcmc.diagnostics.compute_autocorrelation`) of
    $\sin(2(\theta - \mu))$ or $\cos(2(\theta - \mu))$, per vertex that of the two with the smaller
    effective sample size, not of the raw angle, which is meaningless modulo $\pi$. The result has
    one row per lag, so its size is the number of samples times the number of vertices: select
    the vertices of interest with `vertex_indices`.

    Args:
        chains (Sequence[SampleArray]): Angle samples in radians of one or more chains of equal
            shape `(num_samples, num_vertices)`, NumPy or Zarr arrays.
        burn_in (int): Number of leading samples to discard per chain. Defaults to `0`.
        vertex_indices (np.ndarray | None): Vertices to evaluate, shape `(num_selected,)`. Defaults
            to `None`, i.e. all vertices.
        split (bool): Whether to split every chain into two halves. Defaults to `True`.
        vertex_block_size (int): Number of vertices processed at once. Defaults to
            `DEFAULT_VERTEX_BLOCK_SIZE`.

    Returns:
        np.ndarray: Autocorrelation for the lags $0, \dots, N - 1$ of a (half-)chain, shape
            `(num_lags, num_selected)`; `nan` beyond lag 0 for a vertex whose angle is constant.

    Raises:
        ValueError: If the chains, `burn_in` or `vertex_block_size` are invalid, see
            `ls_bayesian.mcmc.diagnostics.compute_autocorrelation`.
    """
    return _map_over_vertex_blocks(
        chains,
        burn_in,
        vertex_indices,
        vertex_block_size,
        lambda sines, cosines: _compute_slower_autocorrelation(
            sines, cosines, split, vertex_block_size
        ),
        lambda results: np.concatenate(results, axis=1),
    )


def _compute_slower_autocorrelation(
    sines: list[np.ndarray], cosines: list[np.ndarray], split: bool, block_size: int
) -> np.ndarray:
    """Per vertex the autocorrelation of the component with the smaller effective sample size."""
    sizes, autocorrelations = [], []
    for values in (sines, cosines):
        sizes.append(
            ls_bayesian_diagnostics.compute_effective_sample_size(
                values, split=split, component_block_size=block_size
            )
        )
        autocorrelations.append(
            ls_bayesian_diagnostics.compute_autocorrelation(
                values, split=split, component_block_size=block_size
            )
        )
    return np.where(sizes[1] < sizes[0], autocorrelations[1], autocorrelations[0])


def _map_over_vertex_blocks(
    chains: Sequence[SampleArray],
    burn_in: int,
    vertex_indices: NDArray[np.integer] | None,
    vertex_block_size: int,
    diagnostic: Callable[[list[np.ndarray], list[np.ndarray]], np.ndarray],
    join: Callable[[list[np.ndarray]], np.ndarray],
) -> np.ndarray:
    r"""Apply `diagnostic` to the sine and cosine of the doubled deviations of blocks of vertices.

    The axial mean of a block is that of all its samples after the burn-in, of all chains; the
    burn-in is already removed from the arrays handed to `diagnostic`.
    """
    if vertex_block_size <= 0:
        raise ValueError(f"vertex_block_size must be positive, got {vertex_block_size}.")
    if len(chains) == 0:
        raise ValueError("At least one chain is needed.")
    num_vertices = chains[0].shape[1]
    if vertex_indices is None:
        vertex_indices = np.arange(num_vertices)
    vertex_indices = np.asarray(vertex_indices, dtype=np.int64)
    if vertex_indices.size and (vertex_indices.min() < 0 or vertex_indices.max() >= num_vertices):
        raise ValueError(
            f"Vertex indices range over [{vertex_indices.min()}, {vertex_indices.max()}], but the "
            f"chains have {num_vertices} vertices."
        )
    results = []
    for first in range(0, vertex_indices.size, vertex_block_size):
        columns = vertex_indices[first : first + vertex_block_size]
        angles = [read_columns(chain, burn_in, columns) for chain in chains]
        resultant = np.mean([np.exp(2j * block).mean(axis=0) for block in angles], axis=0)
        axial_mean = np.angle(resultant) / 2
        results.append(
            diagnostic(
                [compute_axial_sine_deviation(block, axial_mean) for block in angles],
                [np.cos(2.0 * (block - axial_mean)) for block in angles],
            )
        )
    return join(results)


@dataclass(frozen=True)
class ChainMoments:
    r"""What is recorded of one chain after its burn-in, to pool it with others.

    Attributes:
        num_samples (int): Number of samples after the burn-in.
        axial_mean (np.ndarray): Axial mean angle [rad] per vertex, shape `(num_vertices,)`.
        axial_variance (np.ndarray): Axial variance $\sigma^2 = -\tfrac12\ln R$ per vertex, with
            $R$ the length of the mean resultant of the doubled angles, shape `(num_vertices,)`.
        effective_sample_size (np.ndarray): Effective sample size per vertex, shape
            `(num_vertices,)`.
    """

    num_samples: int
    axial_mean: NDArray[np.float64]
    axial_variance: NDArray[np.float64]
    effective_sample_size: NDArray[np.float64]


@dataclass(frozen=True)
class PooledChains:
    r"""The posterior of several chains together.

    Attributes:
        axial_mean (np.ndarray): Pooled axial mean angle [rad] per vertex.
        axial_variance (np.ndarray): Pooled axial variance per vertex.
        rhat_between_within (np.ndarray): The estimate $\sqrt{1 + B/W}$ per vertex, with $B$ the
            variance of the axial means of the chains about the pooled mean and $W$ the mean
            axial variance; `nan` for a single chain.
        effective_sample_size_sum (np.ndarray): Sum of the effective sample sizes of the chains per
            vertex, a pooled effective sample size if the chains agree.
    """

    axial_mean: NDArray[np.float64]
    axial_variance: NDArray[np.float64]
    rhat_between_within: NDArray[np.float64]
    effective_sample_size_sum: NDArray[np.float64]


def pool_chain_moments(chains: Sequence[ChainMoments]) -> PooledChains:
    r"""Pool the axial means and variances of chains.

    The mean resultant of the doubled angles of a chain is $R e^{2i\mu}$ with $R = e^{-2\sigma^2}$
    (the axial variance is $\sigma^2 = -\frac12\ln R$); the pooled one is the mean of these,
    weighted by the number of samples of each chain. Chains may differ in length.

    Args:
        chains (Sequence[ChainMoments]): The chains, at least one.

    Returns:
        PooledChains: The pooled moments, the R-hat estimate and the summed effective sample size.
    """
    weights = np.array([chain.num_samples for chain in chains], dtype=np.float64)
    weights /= weights.sum()
    resultants = np.stack(
        [np.exp(-2.0 * chain.axial_variance) * np.exp(2j * chain.axial_mean) for chain in chains]
    )
    pooled = np.tensordot(weights, resultants, axes=1)
    pooled_mean = 0.5 * np.angle(pooled)
    pooled_variance = -0.5 * np.log(np.maximum(np.abs(pooled), 1e-300))
    if len(chains) > 1:
        deviations = np.stack(
            [wrap_axial_angles(chain.axial_mean - pooled_mean) for chain in chains]
        )
        variances = np.stack([chain.axial_variance for chain in chains])
        between = np.tensordot(weights, deviations**2, axes=1)
        within = np.tensordot(weights, variances, axes=1)
        rhat = np.sqrt(1.0 + between / np.maximum(within, 1e-12))
    else:
        rhat = np.full(pooled_mean.shape, np.nan)
    return PooledChains(
        axial_mean=pooled_mean,
        axial_variance=pooled_variance,
        rhat_between_within=rhat,
        effective_sample_size_sum=np.sum([chain.effective_sample_size for chain in chains], axis=0),
    )


def compute_axial_r_hat(
    chains: Sequence[SampleArray],
    burn_in: int = 0,
    vertex_indices: NDArray[np.integer] | None = None,
    split: bool = True,
    vertex_block_size: int = DEFAULT_VERTEX_BLOCK_SIZE,
) -> NDArray[np.float64]:
    r"""Compute the R-hat of angle samples, per vertex.

    The larger of the R-hats of $\sin(2(\theta - \mu))$ and $\cos(2(\theta - \mu))$, with $\mu$ the
    axial mean over all chains and samples after the burn-in; see
    `ls_bayesian.mcmc.diagnostics.compute_r_hat` for the estimator.

    Args:
        chains (Sequence[SampleArray]): Angle samples in radians of chains of equal shape
            `(num_samples, num_vertices)`, NumPy or Zarr arrays.
        burn_in (int): Number of leading samples to discard per chain. Defaults to `0`.
        vertex_indices (np.ndarray | None): Vertices to evaluate, shape `(num_selected,)`. Defaults
            to `None`, i.e. all vertices.
        split (bool): Whether to split every chain into two halves. Defaults to `True`.
        vertex_block_size (int): Number of vertices processed at once. Defaults to
            `DEFAULT_VERTEX_BLOCK_SIZE`.

    Returns:
        np.ndarray: R-hat, shape `(num_selected,)`.

    Raises:
        ValueError: If the chains, `burn_in` or `vertex_block_size` are invalid, or fewer than two
            chains remain after the split, see `ls_bayesian.mcmc.diagnostics.compute_r_hat`.
    """
    return _map_over_vertex_blocks(
        chains,
        burn_in,
        vertex_indices,
        vertex_block_size,
        lambda sines, cosines: np.maximum(
            *(
                ls_bayesian_diagnostics.compute_r_hat(
                    values, split=split, component_block_size=vertex_block_size
                )
                for values in (sines, cosines)
            )
        ),
        np.concatenate,
    )


def compute_axial_credible_interval(
    chains: Sequence[SampleArray],
    burn_in: int,
    pooled_axial_mean: NDArray[np.float64],
    thinning: int,
    level: float,
    block_size: int,
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    r"""Equal-tailed credible interval of the angle from the samples of the chains.

    The interval is the quantile interval of the axial deviation $\theta - \mu$ of every
    `thinning`-th sample of all chains, added to $\mu$. The samples are read in blocks of rows, so
    the chains need not fit in memory; the thinned deviations (one `float32` per vertex and kept
    sample) do.

    Args:
        chains (Sequence[SampleArray]): Angle samples in radians of chains of shape
            `(num_samples, num_vertices)`, NumPy or Zarr arrays.
        burn_in (int): Number of leading samples to discard per chain.
        pooled_axial_mean (np.ndarray): Pooled axial mean $\mu$, shape `(num_vertices,)`.
        thinning (int): Every `thinning`-th sample enters the interval.
        level (float): Credible level in $(0, 1)$.
        block_size (int): Number of samples read at once.

    Returns:
        tuple[np.ndarray, np.ndarray]: The lower and the upper end of the interval [rad], each of
            shape `(num_vertices,)`.

    Raises:
        ValueError: If `thinning`, `level` or `block_size` is invalid.
    """
    if thinning <= 0 or block_size <= 0:
        raise ValueError(f"thinning and block_size must be positive, got {thinning}, {block_size}.")
    if not 0.0 < level < 1.0:
        raise ValueError(f"level must be in (0, 1), got {level}.")
    thinned = []
    for chain in chains:
        for start in range(burn_in, chain.shape[0], block_size):
            block = np.asarray(chain[start : min(start + block_size, chain.shape[0])])
            rows = np.arange(start, start + block.shape[0]) - burn_in
            deviation = wrap_axial_angles(block - pooled_axial_mean)
            thinned.append(deviation[(rows % thinning) == 0].astype(np.float32))
    tail = 0.5 * (1.0 - level)
    lower, upper = np.quantile(np.concatenate(thinned), [tail, 1.0 - tail], axis=0)
    return pooled_axial_mean + lower, pooled_axial_mean + upper

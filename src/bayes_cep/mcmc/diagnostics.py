r"""Convergence diagnostics of MCMC samples of fiber-angle fields, for the axial (mod-$\pi$) angle.

The fiber angle is only defined modulo $\pi$ (see `bayes_cep.statistics.axial_statistics`), so the
autocorrelation of the raw angle is meaningless: a chain that hops between $\theta$ and
$\theta \pm \pi$ would look uncorrelated although it describes one orientation. As in
`bayes_cep.prior_calibration.correlation_length`, each vertex is therefore represented by

$$
s_t = \sin\bigl(2(\theta_t - \mu)\bigr),
$$

with $\mu$ the axial mean of the chain(s) at that vertex. $s$ is invariant under
$\theta \to \theta + \pi$, and for a concentrated posterior $s \approx 2(\theta - \mu)$, so that its
effective sample size is that of the angle itself.

The effective sample size and the autocorrelation of $s$ are those of `ls_bayesian.mcmc.diagnostics`
(Vehtari et al., 2021; split chains, Geyer's initial monotone sequence). The vertices are processed
in blocks: for each block the angles of all samples are read (from a Zarr chain on disk only the
chunks of these vertices), transformed to $s$ and passed on, so memory is $O(M N b)$ for $M$ chains
of $N$ samples and a block of $b$ vertices, independent of the number of vertices.

Functions:
    compute_axial_effective_sample_size: Effective sample size per vertex.
    compute_axial_autocorrelation: Autocorrelation function per vertex, at all lags.
"""

from collections.abc import Callable, Sequence

import numpy as np
from ls_bayesian.mcmc import diagnostics as ls_bayesian_diagnostics
from ls_bayesian.mcmc.storage import SampleArray, read_columns

from bayes_cep.statistics.axial_statistics import compute_axial_sine_deviation

# Number of vertices whose full time series are read and transformed at once.
DEFAULT_VERTEX_BLOCK_SIZE = 64


# ==================================================================================================
def compute_axial_effective_sample_size(
    chains: Sequence[SampleArray],
    burn_in: int = 0,
    vertex_indices: np.ndarray[tuple[int], np.dtype[np.integer]] | None = None,
    split: bool = True,
    vertex_block_size: int = DEFAULT_VERTEX_BLOCK_SIZE,
) -> np.ndarray[tuple[int], np.dtype[np.float64]]:
    r"""Compute the effective sample size of angle samples, per vertex.

    The effective sample size of $s = \sin(2(\theta - \mu))$ with $\mu$ the axial mean over all
    chains and samples after the burn-in; see
    `ls_bayesian.mcmc.diagnostics.compute_effective_sample_size` for the estimator. The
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
        np.ndarray: Effective sample size, shape `(num_selected,)`; `nan` for a vertex whose angle
            is constant.

    Raises:
        ValueError: If the chains, `burn_in` or `vertex_block_size` are invalid, see
            `ls_bayesian.mcmc.diagnostics.compute_effective_sample_size`.
    """
    return _map_over_vertex_blocks(
        chains,
        burn_in,
        vertex_indices,
        vertex_block_size,
        lambda sines: ls_bayesian_diagnostics.compute_effective_sample_size(
            sines, split=split, component_block_size=vertex_block_size
        ),
        np.concatenate,
    )


# ==================================================================================================
def compute_axial_autocorrelation(
    chains: Sequence[SampleArray],
    burn_in: int = 0,
    vertex_indices: np.ndarray[tuple[int], np.dtype[np.integer]] | None = None,
    split: bool = True,
    vertex_block_size: int = DEFAULT_VERTEX_BLOCK_SIZE,
) -> np.ndarray[tuple[int, int], np.dtype[np.float64]]:
    r"""Compute the autocorrelation function of angle samples, per vertex.

    The pooled autocorrelation (see `ls_bayesian.mcmc.diagnostics.compute_autocorrelation`) of
    $s = \sin(2(\theta - \mu))$, not of the raw angle, which is meaningless modulo $\pi$. The result
    has one row per lag, so its size is the number of samples times the number of vertices: select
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
            `(num_lags, num_selected)`; `nan` for a vertex whose angle is constant.

    Raises:
        ValueError: If the chains, `burn_in` or `vertex_block_size` are invalid, see
            `ls_bayesian.mcmc.diagnostics.compute_autocorrelation`.
    """
    return _map_over_vertex_blocks(
        chains,
        burn_in,
        vertex_indices,
        vertex_block_size,
        lambda sines: ls_bayesian_diagnostics.compute_autocorrelation(
            sines, split=split, component_block_size=vertex_block_size
        ),
        lambda results: np.concatenate(results, axis=1),
    )


# ==================================================================================================
def _map_over_vertex_blocks(
    chains: Sequence[SampleArray],
    burn_in: int,
    vertex_indices: np.ndarray[tuple[int], np.dtype[np.integer]] | None,
    vertex_block_size: int,
    diagnostic: Callable[[list[np.ndarray]], np.ndarray],
    join: Callable[[list[np.ndarray]], np.ndarray],
) -> np.ndarray:
    r"""Apply `diagnostic` to the sine deviations of each block of vertices and join the results.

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
        results.append(diagnostic([compute_axial_sine_deviation(b, axial_mean) for b in angles]))
    return join(results)

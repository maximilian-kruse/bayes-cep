r"""Estimation of the prior parameters $\kappa$ and $\tau$ from one observed fiber-angle field.

The fiber angle is only known modulo $\pi$, and the prior is a Gaussian on real-valued angles whose
branch is unknown, so the likelihood of the field is not available. The parameters are instead
fitted by simulated moments: summary statistics that do not change under $\theta \to \theta + \pi$
are computed for the observed field and for samples of the prior on the same mesh, and the pair
$(\kappa, \tau)$ on a grid is scored by how far the statistics of its samples are from the observed
ones.

The statistics are, for the doubled angle $e^{2i\theta}$ of the simplices,

- the correlation $C_k$ of the angles $(\alpha, \beta)$ of the simplex pairs whose centroid distance
  (Euclidean or geodesic, in mesh units) is in the distance bin $k$, of the kind `CorrelationType`:
  the cosine correlation, the mean of $\cos 2(\alpha - \beta)$ (one for equal fibers, but $R^2$
  rather than zero for independent ones), or the sine correlation, the circular correlation
  coefficient of Jammalamadaka and SenGupta (2001, Section 8.2) of the doubled angles, which is
  zero for independent fibers and independent of a common mean direction; and
- the concentration $R = |\operatorname{mean} e^{2i\theta}|$ over all simplices.

The loss is

$$\sum_{k < K} (C_k^{\text{sim}} - C_k^{\text{obs}})^2 + w\,(R^{\text{sim}} - R^{\text{obs}})^2,$$

with the simulated statistics averaged over the prior samples, over the first $K$ distance bins
(the outer bins are noisy and affected by the mesh boundary). $C_k$ as a function of the distance
mainly tells the correlation length (set by $\kappa$), and $R$ the variance (set by $\kappa\tau$).
The observed field is used as it is given: a field smoothed offline (see
`bayes_cep.preprocessing.axial_smoothing`) is compared with raw prior samples.

A single field has to be treated as many realizations (stationarity). The distance is only a label
of the pairs (observed and simulated statistics are binned alike, so no closed-form correlation
function is assumed): the Euclidean distance mislabels pairs that are close in space but far along
the surface, the geodesic one is meaningful only over short distances. The grid is discrete: the
loss is flat along a valley of nearly constant $\kappa\tau$, so look at the whole loss surface, not
only its minimum.

Classes:
    DistanceMetric: Distance used to bin the simplex pairs.
    CorrelationType: Correlation of the angles of the pairs in a distance bin.
    MomentFitSettings: Parameters of the statistics and the simulation.
    SimplexPairs: Random simplex pairs and their distance bins.
    AxialMoments: Correlation per distance bin and concentration of a field.
    MomentFitResult: Loss and statistics on the parameter grid, with I/O.

Functions:
    sample_simplex_pairs: Random simplex pairs.
    compute_pair_distances: Distance of simplex pairs.
    sample_distance_pairs: Random simplex pairs and their distance bins.
    compute_axial_moments: The statistics of a per-simplex angle field.
    fit_prior_parameters: Score a grid of $(\kappa, \tau)$ against an observed field.
    pool_losses: Sum the losses of several fields, e.g. the other patients of an ensemble.
"""

from dataclasses import dataclass, fields
from enum import StrEnum
from pathlib import Path
from typing import Self

import numpy as np
import pyvista as pv
import scipy.sparse as sp

from bayes_cep.mesh.geodesic import assemble_centroid_edge_length_graph, compute_graph_distances
from bayes_cep.mesh.interpolation import InterpolationStrategy
from bayes_cep.mesh.io import create_dolfinx_mesh
from bayes_cep.mesh.topology import get_triangle_connectivity
from bayes_cep.model.prior import FiberAnglePrior, PriorParameters, build_fiber_angle_prior


# ==================================================================================================
class DistanceMetric(StrEnum):
    """Distance between the centroids of two simplices.

    Attributes:
        EUCLIDEAN: Straight line in space.
        GEODESIC: Shortest path along the surface (mesh graph with centroid nodes, see
            [`assemble_centroid_edge_length_graph`][bayes_cep.mesh.geodesic.assemble_centroid_edge_length_graph]).
    """

    EUCLIDEAN = "euclidean"
    GEODESIC = "geodesic"


# ==================================================================================================
class CorrelationType(StrEnum):
    """Correlation of the angles of the simplex pairs in a distance bin.

    Attributes:
        COSINE: Mean $\\cos 2(\\alpha - \\beta)$; one for equal fibers, but $R^2$ (not zero) for
            independent ones. The statistic of the studies up to 261018.
        SINE: Circular correlation coefficient of Jammalamadaka and SenGupta (2001, Section 8.2)
            of the doubled angles: the correlation of $\\sin 2(\\alpha - \\mu)$ and
            $\\sin 2(\\beta - \\nu)$ with the axial means $\\mu$, $\\nu$ of the first and second
            angles of the pairs in the bin; zero for independent fibers.
    """

    COSINE = "cosine"
    SINE = "sine"

    # ----------------------------------------------------------------------------------------------
    def compute(
        self,
        first_angles: np.ndarray[tuple[int], np.dtype[np.float64]],
        second_angles: np.ndarray[tuple[int], np.dtype[np.float64]],
        bins: np.ndarray[tuple[int], np.dtype[np.int64]],
        num_bins: int,
    ) -> np.ndarray[tuple[int], np.dtype[np.float64]]:
        """Compute the correlation of the angles of the pairs in every distance bin.

        Args:
            first_angles (np.ndarray): Angles of the first members, shape `(num_pairs,)`.
            second_angles (np.ndarray): Angles of the second members, same shape.
            bins (np.ndarray): Distance bin of every pair, in `[0, num_bins)`.
            num_bins (int): Number of distance bins.

        Returns:
            np.ndarray: The correlation per bin, shape `(num_bins,)`; `nan` for a bin without
                pairs, and for the sine correlation also for a bin in which the angles of the
                first or of the second members do not vary.
        """
        if self is CorrelationType.COSINE:
            return _compute_cosine_correlation(first_angles, second_angles, bins, num_bins)
        return _compute_sine_correlation(first_angles, second_angles, bins, num_bins)


# ==================================================================================================
@dataclass(frozen=True)
class MomentFitSettings:
    """Parameters of the statistics and of the simulation.

    There are no defaults for the scientific parameters: the reference values are in
    `single_runs.reference`.

    Attributes:
        distance_bin_edges (tuple[float, ...]): Increasing edges of the distance bins, in mesh
            units; the last one should exceed the extent of the mesh.
        num_fitted_bins (int): Number of leading distance bins in the loss.
        num_pairs (int): Number of random simplex pairs for the correlation.
        distance_metric (DistanceMetric): Distance that bins the pairs.
        num_source_simplices (int): Only for the geodesic distance: the pairs are
            `num_pairs // num_source_simplices` random partners of each of this many random
            simplices, since one shortest-path search per source gives the distance to all partners.
        concentration_weight (float): Weight $w$ of the concentration in the loss.
        num_prior_samples (int): Number of prior samples per parameter pair.
        seed (int): Seed of the pairs and of the prior samples.
        correlation_type (CorrelationType): The correlation of the pairs (see the module
            docstring). The only setting with a default: it was added after the first studies,
            whose stored configurations do not have it, and `COSINE` reproduces them. The reference
            configuration sets it explicitly.
    """

    distance_bin_edges: tuple[float, ...]
    num_fitted_bins: int
    num_pairs: int
    distance_metric: DistanceMetric
    num_source_simplices: int
    concentration_weight: float
    num_prior_samples: int
    seed: int
    correlation_type: CorrelationType = CorrelationType.COSINE

    def __post_init__(self) -> None:
        """Validate the settings."""
        edges = np.asarray(self.distance_bin_edges)
        if edges.size < 2 or np.any(np.diff(edges) <= 0):
            raise ValueError(
                f"distance_bin_edges must be at least two increasing values, got {edges}."
            )
        if not 1 <= self.num_fitted_bins <= edges.size - 1:
            raise ValueError(
                f"num_fitted_bins must be in [1, {edges.size - 1}], got {self.num_fitted_bins}."
            )
        for name in ("num_pairs", "num_source_simplices", "num_prior_samples"):
            if getattr(self, name) <= 0:
                raise ValueError(f"{name} must be positive, got {getattr(self, name)}.")
        if self.concentration_weight < 0:
            raise ValueError(
                f"concentration_weight must be non-negative, got {self.concentration_weight}."
            )

    @property
    def num_bins(self) -> int:
        """Number of distance bins."""
        return len(self.distance_bin_edges) - 1


# ==================================================================================================
@dataclass(frozen=True)
class SimplexPairs:
    """Random simplex pairs with the distance bin of each.

    Attributes:
        first (np.ndarray): First simplex of every pair, shape `(num_pairs,)`.
        second (np.ndarray): Second simplex of every pair, shape `(num_pairs,)`.
        bins (np.ndarray): Index of the distance bin of every pair, shape `(num_pairs,)`; `-1`
            and `num_bins` for a distance below or above the edges.
    """

    first: np.ndarray[tuple[int], np.dtype[np.int64]]
    second: np.ndarray[tuple[int], np.dtype[np.int64]]
    bins: np.ndarray[tuple[int], np.dtype[np.int64]]


# ==================================================================================================
@dataclass(frozen=True)
class AxialMoments:
    """The statistics of a per-simplex angle field.

    Attributes:
        correlation (np.ndarray): The correlation $C_k$ of the pairs per distance bin (of the
            `CorrelationType` it was computed with), shape `(num_bins,)`; `nan` for a bin without
            pairs, and for the sine correlation also for a bin in which the angles of the first or
            of the second pair members do not vary.
        concentration (float): The concentration $R$.
    """

    correlation: np.ndarray
    concentration: float


# ==================================================================================================
@dataclass(frozen=True)
class MomentFitResult:
    """The loss and the statistics on the parameter grid.

    Attributes:
        kappas (np.ndarray): Values of $\\kappa$ (rows), shape `(num_kappas,)`.
        taus (np.ndarray): Values of $\\tau$ (columns), shape `(num_taus,)`.
        loss (np.ndarray): Loss, shape `(num_kappas, num_taus)`.
        correlation (np.ndarray): Mean correlation of the samples, shape
            `(num_kappas, num_taus, num_bins)`.
        concentration (np.ndarray): Mean concentration of the samples, shape
            `(num_kappas, num_taus)`.
        observed_correlation (np.ndarray): Correlation of the observed field, shape `(num_bins,)`.
        observed_concentration (float): Concentration of the observed field.
        distance_bin_edges (np.ndarray): Edges of the distance bins, shape `(num_bins + 1,)`.
    """

    kappas: np.ndarray
    taus: np.ndarray
    loss: np.ndarray
    correlation: np.ndarray
    concentration: np.ndarray
    observed_correlation: np.ndarray
    observed_concentration: float
    distance_bin_edges: np.ndarray

    # ----------------------------------------------------------------------------------------------
    def best_parameters(self) -> tuple[float, float]:
        """The $(\\kappa, \\tau)$ of the smallest loss."""
        row, column = np.unravel_index(np.argmin(self.loss), self.loss.shape)
        return float(self.kappas[row]), float(self.taus[column])

    # ----------------------------------------------------------------------------------------------
    def save(self, path: Path) -> None:
        """Write the result as one `.npz` file."""
        np.savez(path, **{field.name: getattr(self, field.name) for field in fields(self)})

    # ----------------------------------------------------------------------------------------------
    @classmethod
    def load(cls, path: Path) -> Self:
        """Read a result written by `save`."""
        with np.load(path) as data:
            values = {field.name: data[field.name] for field in fields(cls)}
        values["observed_concentration"] = float(values["observed_concentration"])
        return cls(**values)


# ==================================================================================================
def sample_simplex_pairs(
    mesh: pv.UnstructuredGrid, settings: MomentFitSettings
) -> tuple[np.ndarray, np.ndarray]:
    """Draw random simplex pairs.

    Args:
        mesh (pv.UnstructuredGrid): Triangular surface mesh.
        settings (MomentFitSettings): Number of pairs, metric, number of sources and seed.

    Returns:
        tuple[np.ndarray, np.ndarray]: The two simplex indices of every pair, each of shape
            `(num_pairs,)` (`num_pairs` rounded down to a multiple of `num_source_simplices` for the
            geodesic distance).

    Raises:
        ValueError: If the geodesic distance is used with more sources than pairs or simplices.
    """
    num_simplices = get_triangle_connectivity(mesh).shape[0]
    rng = np.random.default_rng(settings.seed)
    if settings.distance_metric is DistanceMetric.EUCLIDEAN:
        return (
            rng.integers(0, num_simplices, settings.num_pairs),
            rng.integers(0, num_simplices, settings.num_pairs),
        )
    num_sources = settings.num_source_simplices
    if not 0 < num_sources <= min(settings.num_pairs, num_simplices):
        raise ValueError(
            f"num_source_simplices must be in (0, min(num_pairs, num_simplices)], got {num_sources}"
        )
    sources = rng.choice(num_simplices, num_sources, replace=False)
    partners_per_source = settings.num_pairs // num_sources
    return (
        np.repeat(sources, partners_per_source),
        rng.integers(0, num_simplices, num_sources * partners_per_source),
    )


# ==================================================================================================
def compute_pair_distances(
    mesh: pv.UnstructuredGrid,
    first: np.ndarray[tuple[int], np.dtype[np.integer]],
    second: np.ndarray[tuple[int], np.dtype[np.integer]],
    metric: DistanceMetric,
    sources_per_search_batch: int = 50,
) -> np.ndarray[tuple[int], np.dtype[np.float64]]:
    """Compute the distance between the centroids of simplex pairs.

    Args:
        mesh (pv.UnstructuredGrid): Triangular surface mesh.
        first (np.ndarray): First simplex of every pair, shape `(num_pairs,)`.
        second (np.ndarray): Second simplex of every pair, shape `(num_pairs,)`.
        metric (DistanceMetric): The distance. The geodesic one runs one shortest-path search per
            distinct simplex in `first`, so `first` should contain few distinct simplices.
        sources_per_search_batch (int): Searches run together, which bounds the memory of the
            distance matrix to `sources_per_search_batch * (num_vertices + num_simplices)`.

    Returns:
        np.ndarray: Distances in mesh units, shape `(num_pairs,)`; `inf` for unconnected pairs.
    """
    connectivity = get_triangle_connectivity(mesh)
    if metric is DistanceMetric.EUCLIDEAN:
        centroids = mesh.points[connectivity].mean(axis=1)
        return np.linalg.norm(centroids[first] - centroids[second], axis=1)
    graph = assemble_centroid_edge_length_graph(mesh.points, connectivity)
    centroid_node_offset = mesh.n_points
    distances = np.empty(first.shape[0])
    unique_sources, inverse = np.unique(first, return_inverse=True)
    for start in range(0, unique_sources.shape[0], sources_per_search_batch):
        batch = slice(start, start + sources_per_search_batch)
        from_batch = compute_graph_distances(graph, centroid_node_offset + unique_sources[batch])
        in_batch = np.flatnonzero((inverse >= batch.start) & (inverse < batch.stop))
        distances[in_batch] = from_batch[
            inverse[in_batch] - batch.start, centroid_node_offset + second[in_batch]
        ]
    return distances


# ==================================================================================================
def sample_distance_pairs(mesh: pv.UnstructuredGrid, settings: MomentFitSettings) -> SimplexPairs:
    """Draw random simplex pairs and assign them to distance bins.

    Args:
        mesh (pv.UnstructuredGrid): Triangular surface mesh.
        settings (MomentFitSettings): Number of pairs, metric, bin edges and seed.

    Returns:
        SimplexPairs: The pairs and the distance bin (centroid distance) of each.
    """
    first, second = sample_simplex_pairs(mesh, settings)
    distances = compute_pair_distances(mesh, first, second, settings.distance_metric)
    bins = np.digitize(distances, settings.distance_bin_edges) - 1
    return SimplexPairs(first, second, bins)


# ==================================================================================================
def compute_axial_moments(
    simplex_angles: np.ndarray[tuple[int], np.dtype[np.float64]],
    pairs: SimplexPairs,
    num_bins: int,
    correlation_type: CorrelationType,
) -> AxialMoments:
    """Compute the statistics of a per-simplex angle field.

    Args:
        simplex_angles (np.ndarray): Angles in radians, shape `(num_simplices,)`.
        pairs (SimplexPairs): Output of `sample_distance_pairs`; pairs outside the bins are
            ignored.
        num_bins (int): Number of distance bins.
        correlation_type (CorrelationType): The correlation of the pairs in a bin.

    Returns:
        AxialMoments: Correlation per bin and concentration.
    """
    in_range = (pairs.bins >= 0) & (pairs.bins < num_bins)
    correlation = correlation_type.compute(
        simplex_angles[pairs.first[in_range]],
        simplex_angles[pairs.second[in_range]],
        pairs.bins[in_range],
        num_bins,
    )
    concentration = float(np.abs(np.mean(np.exp(2j * simplex_angles))))
    return AxialMoments(correlation, concentration)


# ==================================================================================================
def _compute_cosine_correlation(
    first_angles: np.ndarray[tuple[int], np.dtype[np.float64]],
    second_angles: np.ndarray[tuple[int], np.dtype[np.float64]],
    bins: np.ndarray[tuple[int], np.dtype[np.int64]],
    num_bins: int,
) -> np.ndarray[tuple[int], np.dtype[np.float64]]:
    r"""Mean of $\cos 2(\alpha - \beta)$ over the pairs of every bin.

    See `CorrelationType.compute`.
    """
    sums = np.bincount(
        bins, weights=np.cos(2.0 * (first_angles - second_angles)), minlength=num_bins
    )
    counts = np.bincount(bins, minlength=num_bins)
    return np.where(counts > 0, sums / np.maximum(counts, 1), np.nan)


# ==================================================================================================
def _compute_sine_correlation(
    first_angles: np.ndarray[tuple[int], np.dtype[np.float64]],
    second_angles: np.ndarray[tuple[int], np.dtype[np.float64]],
    bins: np.ndarray[tuple[int], np.dtype[np.int64]],
    num_bins: int,
) -> np.ndarray[tuple[int], np.dtype[np.float64]]:
    r"""Circular correlation coefficient of the doubled angles of the pairs in every bin.

    Jammalamadaka and SenGupta (2001, Section 8.2), with $\alpha$, $\beta$ the doubled angles of
    the first and the second pair members: $\sum_m \sin(\alpha_m - \mu)\sin(\beta_m - \nu)$
    over $\sqrt{\sum_m \sin^2(\alpha_m - \mu) \sum_m \sin^2(\beta_m - \nu)}$, with $\mu$,
    $\nu$ the mean directions of the $\alpha_m$ and the $\beta_m$ of the bin. The sample means of
    the sines vanish at the mean direction, so the sums of squares are the variances.

    Args:
        first_angles (np.ndarray): Angles of the first members, shape `(num_pairs,)`.
        second_angles (np.ndarray): Angles of the second members, same shape.
        bins (np.ndarray): Distance bin of every pair, in `[0, num_bins)`.
        num_bins (int): Number of distance bins.

    Returns:
        np.ndarray: The correlation per bin, shape `(num_bins,)`; `nan` for a bin without pairs or
            in which the angles of the first or of the second members do not vary.
    """
    deviations = []
    for angles in (first_angles, second_angles):
        cosine_sums = np.bincount(bins, weights=np.cos(2.0 * angles), minlength=num_bins)
        sine_sums = np.bincount(bins, weights=np.sin(2.0 * angles), minlength=num_bins)
        axial_means = 0.5 * np.arctan2(sine_sums, cosine_sums)
        deviations.append(np.sin(2.0 * (angles - axial_means[bins])))
    first_deviations, second_deviations = deviations
    cross = np.bincount(bins, weights=first_deviations * second_deviations, minlength=num_bins)
    first_square = np.bincount(bins, weights=first_deviations**2, minlength=num_bins)
    second_square = np.bincount(bins, weights=second_deviations**2, minlength=num_bins)
    denominator = np.sqrt(first_square * second_square)
    return np.where(
        denominator > 0.0, cross / np.where(denominator > 0.0, denominator, 1.0), np.nan
    )


# ==================================================================================================
def fit_prior_parameters(
    mesh: pv.UnstructuredGrid,
    observed_simplex_angles: np.ndarray[tuple[int], np.dtype[np.float64]],
    kappas: tuple[float, ...],
    taus: tuple[float, ...],
    settings: MomentFitSettings,
    interpolation: InterpolationStrategy,
) -> MomentFitResult:
    """Score a grid of $(\\kappa, \\tau)$ against an observed per-simplex angle field.

    Args:
        mesh (pv.UnstructuredGrid): Triangular surface mesh of the field.
        observed_simplex_angles (np.ndarray): The observed field in radians, shape
            `(num_simplices,)`.
        kappas (tuple[float, ...]): Values of $\\kappa$ to try.
        taus (tuple[float, ...]): Values of $\\tau$ to try.
        settings (MomentFitSettings): Statistics and simulation parameters.
        interpolation (InterpolationStrategy): Vertex-to-simplex map of the samples; use the one
            of the forward model.

    Returns:
        MomentFitResult: The loss and the statistics of the samples on the grid.
    """
    num_bins = settings.num_bins
    vertex_to_simplex = interpolation.assemble_matrix(mesh.points, get_triangle_connectivity(mesh))
    pairs = sample_distance_pairs(mesh, settings)
    observed = compute_axial_moments(
        observed_simplex_angles, pairs, num_bins, settings.correlation_type
    )
    dolfinx_mesh = create_dolfinx_mesh(mesh)

    loss = np.zeros((len(kappas), len(taus)))
    correlation = np.zeros((len(kappas), len(taus), num_bins))
    concentration = np.zeros((len(kappas), len(taus)))
    for row, kappa in enumerate(kappas):
        for column, tau in enumerate(taus):
            prior = build_fiber_angle_prior(
                dolfinx_mesh,
                np.zeros(mesh.n_points),
                PriorParameters(kappa=kappa, tau=tau, seed=settings.seed),
            )
            simulated = _average_prior_sample_moments(prior, vertex_to_simplex, pairs, settings)
            correlation[row, column] = simulated.correlation
            concentration[row, column] = simulated.concentration
            loss[row, column] = _compute_loss(simulated, observed, settings)
    return MomentFitResult(
        kappas=np.array(kappas),
        taus=np.array(taus),
        loss=loss,
        correlation=correlation,
        concentration=concentration,
        observed_correlation=observed.correlation,
        observed_concentration=observed.concentration,
        distance_bin_edges=np.array(settings.distance_bin_edges),
    )


# ==================================================================================================
def _average_prior_sample_moments(
    prior: FiberAnglePrior,
    vertex_to_simplex: sp.coo_array,
    pairs: SimplexPairs,
    settings: MomentFitSettings,
) -> AxialMoments:
    """Average the statistics of `settings.num_prior_samples` samples of the prior.

    The correlation is averaged over the samples in which its bin is defined (`nan` otherwise).
    """
    sample_moments = [
        compute_axial_moments(
            vertex_to_simplex @ prior.generate_sample(),
            pairs,
            settings.num_bins,
            settings.correlation_type,
        )
        for _ in range(settings.num_prior_samples)
    ]
    return AxialMoments(
        correlation=np.nanmean([moments.correlation for moments in sample_moments], axis=0),
        concentration=float(np.mean([moments.concentration for moments in sample_moments])),
    )


# ==================================================================================================
def _compute_loss(
    simulated: AxialMoments, observed: AxialMoments, settings: MomentFitSettings
) -> float:
    """Squared distance of the statistics over the fitted bins, plus the weighted concentration.

    Bins in which either correlation is undefined do not contribute.
    """
    fitted = slice(0, settings.num_fitted_bins)
    correlation_error = np.nansum(
        (simulated.correlation[fitted] - observed.correlation[fitted]) ** 2
    )
    concentration_error = (simulated.concentration - observed.concentration) ** 2
    return float(correlation_error + settings.concentration_weight * concentration_error)


# ==================================================================================================
def pool_losses(
    results: list[MomentFitResult],
) -> np.ndarray[tuple[int, int], np.dtype[np.float64]]:
    """Sum the loss surfaces of several fields on their common grid.

    The minimum of the sum is the single pair that fits all fields best, e.g. the estimate from
    the other patients of an ensemble for a held-out patient.

    Args:
        results (list[MomentFitResult]): Results on the same $(\\kappa, \\tau)$ grid.

    Returns:
        np.ndarray: The summed loss, shape `(num_kappas, num_taus)`.

    Raises:
        ValueError: If the grids differ.
    """
    for result in results[1:]:
        if not (
            np.array_equal(result.kappas, results[0].kappas)
            and np.array_equal(result.taus, results[0].taus)
        ):
            raise ValueError("The results are on different parameter grids.")
    return np.sum([result.loss for result in results], axis=0)

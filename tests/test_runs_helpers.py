"""The helpers of the runs in `runs/`: the angle chain, the worst components, the violins.

They are pure functions on arrays and records, so they are tested on fabricated data; no run is
executed.
"""

from pathlib import Path

import numpy as np
import pytest
import pyvista as pv
import zarr

from bayes_cep.mesh.interpolation import NearestNeighborInterpolationStrategy
from bayes_cep.mesh.topology import get_triangle_connectivity
from bayes_cep.model.parametrization import FiberParametrization, compute_simplex_fiber_angles
from runs.run_types.mcmc import (
    ChainDiagnostics,
    McmcRun,
    compute_simplex_angle_chain,
    compute_standard_deviation_ratio,
    compute_worst_components,
)
from runs.shared.posterior_summary import PosteriorSummary


def test_the_angle_chain_holds_the_simplex_angles_of_every_sample_over_all_blocks(
    parametrization: FiberParametrization,
    square_mesh: pv.UnstructuredGrid,
    tmp_path: Path,
    rng: np.random.Generator,
) -> None:
    """Over several blocks of samples, the last one shorter."""
    to_simplices = NearestNeighborInterpolationStrategy().assemble_matrix(
        square_mesh.points, get_triangle_connectivity(square_mesh)
    )
    num_samples = 7
    num_parameters = parametrization.num_components * square_mesh.n_points
    samples = rng.normal(size=(num_samples, num_parameters))
    chain = zarr.create_array(
        store=tmp_path / "chain.zarr", shape=samples.shape, chunks=(3, num_parameters), dtype="f8"
    )
    chain[:] = samples

    angle_chain = compute_simplex_angle_chain(
        chain, parametrization, to_simplices, tmp_path / "angles.zarr"
    )

    assert angle_chain.shape == (num_samples, square_mesh.n_cells)
    for sample, angles in zip(samples, angle_chain[:], strict=True):
        np.testing.assert_allclose(
            angles, compute_simplex_fiber_angles(sample, parametrization, to_simplices)
        )


def test_the_worst_components_are_the_simplices_of_the_smallest_effective_sample_size(
    rng: np.random.Generator,
) -> None:
    chain = rng.uniform(-1.0, 1.0, size=(20, 6))
    effective_sample_size = np.array([50.0, 3.0, np.nan, 9.0, 3.5, 100.0])

    worst = compute_worst_components(chain, effective_sample_size, num_components=3)

    # By increasing effective sample size; a simplex without a value comes last
    np.testing.assert_array_equal(worst.indices, [1, 4, 3])
    np.testing.assert_array_equal(worst.traces, chain[:, [1, 4, 3]])
    assert compute_worst_components(chain, effective_sample_size, 6).indices[-1] == 2


def test_the_worst_components_need_a_valid_count_and_one_effective_sample_size_per_simplex(
    rng: np.random.Generator,
) -> None:
    chain = rng.uniform(-1.0, 1.0, size=(20, 4))

    with pytest.raises(ValueError, match="num_components"):
        compute_worst_components(chain, np.ones(4), num_components=5)
    with pytest.raises(ValueError, match="num_components"):
        compute_worst_components(chain, np.ones(4), num_components=0)
    with pytest.raises(ValueError, match="effective sample size"):
        compute_worst_components(chain, np.ones(3), num_components=1)


def test_the_standard_deviation_ratio_is_undefined_where_the_reference_is_zero() -> None:
    ratio = compute_standard_deviation_ratio(np.array([0.2, 0.1, 0.3]), np.array([0.1, 0.0, 0.6]))

    np.testing.assert_allclose(ratio, [2.0, np.nan, 0.5])
    with pytest.raises(ValueError, match="shapes"):
        compute_standard_deviation_ratio(np.ones(3), np.ones(4))


def test_the_violins_of_the_effective_sample_size_and_the_error_are_written(
    tmp_path: Path, rng: np.random.Generator
) -> None:
    num_simplices = 60
    summary = PosteriorSummary(
        axial_mean=rng.uniform(-0.3, 0.3, num_simplices), axial_std=np.full(num_simplices, 0.1)
    )
    diagnostics = ChainDiagnostics(
        effective_sample_size=rng.uniform(5.0, 200.0, num_simplices),
        component_indices=np.empty(0, dtype=np.int64),
        component_traces=np.empty((10, 0)),
        component_autocorrelation=np.empty((0, 0)),
    )
    ground_truth = rng.uniform(-0.3, 0.3, num_simplices)

    McmcRun._plot_violins(summary, diagnostics, ground_truth, tmp_path / "violins.pdf")

    assert (tmp_path / "violins.pdf").stat().st_size > 0

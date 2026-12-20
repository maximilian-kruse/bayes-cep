"""The run configurations and records of `runs/`: they build, serialize and name their files.

The run machinery (hashing, codec, execution) is `pystuds`; what is tested is that the
configurations of this repository fit it: every reference configuration survives the JSON round
trip, and the records name each of their files once.
"""

from collections.abc import Callable
from functools import cache
from pathlib import Path

import numpy as np
import pytest
import pyvista as pv
from pystuds.config import RunConfig

from bayes_cep.mcmc.builder import MalaSettings, PcnSettings
from bayes_cep.statistics.axial_error_metrics import compute_absolute_axial_error_degrees
from runs.run_types.map import MapErrors, MapResults
from runs.run_types.mcmc import (
    ChainDiagnostics,
    McmcRun,
    WorstComponents,
    compute_standard_deviation_ratio,
    compute_worst_components,
)
from runs.shared.inference import InferenceProblemConfig
from runs.shared.posterior_summary import PosteriorSummary, split_at_observed_vertices
from runs.shared.preprocessed_data import PreprocessedData, build_observed_mask
from runs.shared.records import ArrayRecord
from runs.shared.reference import (
    EIKONAL_INITIAL_SITE_INDEX_ON_FINE_MESH,
    find_initial_site_on_coarse_mesh,
    reference_cross_validation_map_config,
    reference_inference_problem,
    reference_laplace_config,
    reference_laplace_mcmc_config,
    reference_map_config,
    reference_mcmc_config,
    reference_moment_fit_config,
    reference_preprocessing_config,
    reference_prior_mean_config,
)

PATIENT = Path("data/preprocessed/patient_01")
MESH = PATIENT / "mesh_coarse.vtu"
FINE_MESH = PATIENT / "mesh_fine.vtu"
BASIS = PATIENT / "basis_coarse.npy"
GROUND_TRUTH = PATIENT / "synthetic_angles_coarse.npy"
DATA_DIR = Path("some/preprocessing/run/results")
ESTIMATE = Path("some/map/results/map_estimate.npy")


@cache
def _problem() -> InferenceProblemConfig:
    return reference_inference_problem(MESH, FINE_MESH, BASIS, DATA_DIR)


REFERENCE_CONFIGS: dict[str, Callable[[], RunConfig]] = {
    "moment_fit": lambda: reference_moment_fit_config(MESH, PATIENT / "smoothed_angles_coarse.npy"),
    "prior_mean": lambda: reference_prior_mean_config(MESH, FINE_MESH, BASIS, GROUND_TRUTH),
    "preprocessing": lambda: reference_preprocessing_config(
        MESH, FINE_MESH, BASIS, GROUND_TRUTH, None
    ),
    "map": lambda: reference_map_config(_problem()),
    "cross_validation_map": lambda: reference_cross_validation_map_config(_problem()),
    "laplace": lambda: reference_laplace_config(_problem(), ESTIMATE),
    "mcmc": lambda: reference_mcmc_config(_problem(), ESTIMATE),
    "laplace_mcmc_computed": lambda: reference_laplace_mcmc_config(
        _problem(), ESTIMATE, MalaSettings, None
    ),
    "laplace_mcmc_stored": lambda: reference_laplace_mcmc_config(
        _problem(), ESTIMATE, PcnSettings, Path("some/laplace/results")
    ),
}


@pytest.mark.parametrize("name", REFERENCE_CONFIGS)
def test_reference_configuration_survives_the_json_round_trip(name: str) -> None:
    config = REFERENCE_CONFIGS[name]()

    restored = type(config).from_json_dict(config.to_json_dict())

    assert restored == config
    assert restored.run_id == config.run_id


def test_a_held_out_fold_changes_the_identity_of_a_map_run() -> None:
    plain = reference_map_config(_problem())
    held_out = reference_cross_validation_map_config(_problem())

    assert plain.run_id != held_out.run_id


# ==================================================================================================
def test_a_record_saves_and_loads_every_field(tmp_path: Path) -> None:
    summary = PosteriorSummary(axial_mean=np.arange(4.0), axial_std=np.ones(4))

    summary.save(tmp_path / "results")
    loaded = PosteriorSummary.load(tmp_path / "results")

    np.testing.assert_array_equal(loaded.axial_mean, summary.axial_mean)
    np.testing.assert_array_equal(loaded.axial_std, summary.axial_std)


@pytest.mark.parametrize(
    "record",
    [PosteriorSummary, PreprocessedData, MapResults, MapErrors, ChainDiagnostics, WorstComponents],
)
def test_a_record_names_each_of_its_files_once(record: type[ArrayRecord]) -> None:
    file_names = list(record.FILE_NAMES.values())

    assert len(file_names) == len(set(file_names))
    assert all(name.endswith(".npy") for name in file_names)


def test_describing_the_files_of_a_record_needs_a_text_for_every_field() -> None:
    descriptions = {field: "text" for field in PosteriorSummary.FILE_NAMES}

    assert set(PosteriorSummary.describe_files(descriptions)) == set(
        PosteriorSummary.FILE_NAMES.values()
    )
    with pytest.raises(ValueError, match="descriptions"):
        PosteriorSummary.describe_files({"axial_mean": "only one"})


def test_the_initial_site_is_looked_up_in_the_units_of_the_coarse_mesh(tmp_path: Path) -> None:
    # The fine mesh is in micrometers, the coarse one in millimeters (a factor of 1000). The site
    # is the vertex EIKONAL_INITIAL_SITE_INDEX_ON_FINE_MESH of the fine mesh, at 5 mm in x.
    num_fine_vertices = EIKONAL_INITIAL_SITE_INDEX_ON_FINE_MESH + 1
    fine_points = np.zeros((num_fine_vertices, 3))
    fine_points[EIKONAL_INITIAL_SITE_INDEX_ON_FINE_MESH] = (5000.0, 0.0, 0.0)
    coarse_points = np.array([[0.0, 0.0, 0.0], [5.1, 0.0, 0.0], [10.0, 0.0, 0.0]])
    fine_path = tmp_path / "fine.vtp"
    coarse_path = tmp_path / "coarse.vtp"
    pv.PolyData(fine_points).save(fine_path)
    pv.PolyData(coarse_points).save(coarse_path)

    assert find_initial_site_on_coarse_mesh(fine_path, coarse_path) == 1


def test_the_worst_components_are_the_vertices_of_the_smallest_effective_sample_size(
    rng: np.random.Generator,
) -> None:
    chain = rng.uniform(-1.0, 1.0, size=(20, 6))
    effective_sample_size = np.array([50.0, 3.0, np.nan, 9.0, 3.5, 100.0])

    worst = compute_worst_components(chain, effective_sample_size, num_components=3)

    # By increasing effective sample size; a vertex without a value comes last
    np.testing.assert_array_equal(worst.indices, [1, 4, 3])
    np.testing.assert_array_equal(worst.traces, chain[:, [1, 4, 3]])
    assert compute_worst_components(chain, effective_sample_size, 6).indices[-1] == 2


def test_the_worst_components_need_a_valid_count_and_one_effective_sample_size_per_vertex(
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


def test_the_values_at_observed_vertices_are_split_from_the_others() -> None:
    values = np.array([10.0, 11.0, 12.0, 13.0, 14.0])

    observed, unobserved = split_at_observed_vertices(values, np.array([3, 0]))

    np.testing.assert_array_equal(observed, [10.0, 13.0])
    np.testing.assert_array_equal(unobserved, [11.0, 12.0, 14.0])


def test_the_observed_mask_is_true_at_the_observed_vertices_only() -> None:
    mask = build_observed_mask(5, np.array([3, 0]))

    np.testing.assert_array_equal(mask, [True, False, False, True, False])


def test_the_absolute_axial_error_is_in_degrees_and_stays_within_its_bounds() -> None:
    # A single-precision difference can exceed pi/2 by rounding: the clip removes only that
    difference = np.array([-np.pi / 2 - 1e-6, -0.5 * np.pi / 2, 0.0, np.pi / 2], dtype=np.float32)

    error = compute_absolute_axial_error_degrees(difference)

    assert error.dtype == np.float64
    np.testing.assert_allclose(error, [90.0, 45.0, 0.0, 90.0], atol=1e-5)


def test_the_violins_of_the_effective_sample_size_and_the_error_are_written(
    tmp_path: Path, rng: np.random.Generator
) -> None:
    num_vertices = 60
    summary = PosteriorSummary(
        axial_mean=rng.uniform(-0.3, 0.3, num_vertices), axial_std=np.full(num_vertices, 0.1)
    )
    diagnostics = ChainDiagnostics(
        effective_sample_size=rng.uniform(5.0, 200.0, num_vertices),
        component_indices=np.empty(0, dtype=np.int64),
        component_traces=np.empty((10, 0)),
        component_autocorrelation=np.empty((0, 0)),
    )
    data = PreprocessedData(
        ground_truth=rng.uniform(-0.3, 0.3, num_vertices),
        prior_mean=np.zeros(num_vertices),
        observed_vertex_indices=np.arange(0, num_vertices, 3),
        observed_activation_times=np.zeros(20),
        noise_variance=1e-3,
    )

    McmcRun._plot_violins(summary, diagnostics, data, tmp_path / "violins.pdf")

    assert (tmp_path / "violins.pdf").stat().st_size > 0

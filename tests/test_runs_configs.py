"""The run configurations and records of `runs/`: they build, serialize and name their files.

The run machinery (hashing, codec, execution) is `pystuds`; what is tested is that the
configurations of this repository fit it: every reference configuration survives the JSON round
trip, and the records name each of their files once.
"""

from collections.abc import Callable
from dataclasses import replace
from functools import cache
from pathlib import Path

import numpy as np
import pytest
import pyvista as pv
from pystuds.config import RunConfig

from bayes_cep.mcmc.builder import MalaSettings, PcnSettings
from bayes_cep.model.parametrization import (
    AngleParametrization,
    DoubledAngleVectorParametrization,
    FiberParametrization,
)
from runs.run_types.map import MapErrors, MapResults
from runs.run_types.mcmc import (
    ChainDiagnostics,
    WorstComponents,
)
from runs.shared.inference import InferenceProblemConfig
from runs.shared.posterior_summary import PosteriorSummary, SimplexGroundTruth
from runs.shared.preprocessed_data import PreprocessedData
from runs.shared.records import ArrayRecord
from runs.shared.reference import (
    EIKONAL_INITIAL_SITE_INDICES_ON_FINE_MESH,
    find_initial_sites_on_coarse_mesh,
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


PARAMETRIZED_CONFIGS: dict[str, Callable[[InferenceProblemConfig], RunConfig]] = {
    "map": reference_map_config,
    "laplace": lambda problem: reference_laplace_config(problem, ESTIMATE),
    "mcmc": lambda problem: reference_mcmc_config(problem, ESTIMATE),
}


@pytest.mark.parametrize("name", PARAMETRIZED_CONFIGS)
def test_the_runs_of_inference_take_every_parametrization_and_serialize_it(
    name: str, parametrization: FiberParametrization
) -> None:
    config = PARAMETRIZED_CONFIGS[name](replace(_problem(), parametrization=parametrization))

    restored = type(config).from_json_dict(config.to_json_dict())

    assert restored == config
    assert restored.problem.parametrization == parametrization


@pytest.mark.parametrize("name", PARAMETRIZED_CONFIGS)
def test_the_parametrization_is_part_of_the_identity_of_a_run(name: str) -> None:
    run_ids = {
        PARAMETRIZED_CONFIGS[name](replace(_problem(), parametrization=strategy)).run_id
        for strategy in (
            AngleParametrization(),
            DoubledAngleVectorParametrization(mean_length=0.0, smoothing_length=0.1),
        )
    }

    assert len(run_ids) == 2


def test_a_held_out_fold_changes_the_identity_of_a_map_run() -> None:
    plain = reference_map_config(_problem())
    held_out = reference_cross_validation_map_config(_problem())

    assert plain.run_id != held_out.run_id


# ==================================================================================================
def test_a_record_saves_and_loads_every_field(tmp_path: Path) -> None:
    summary = PosteriorSummary(axial_mean=np.arange(4.0), axial_std=np.ones(4))

    summary.save(tmp_path / "results")
    loaded = PosteriorSummary.load(tmp_path / "results")

    for name in PosteriorSummary.FILE_NAMES:
        np.testing.assert_array_equal(getattr(loaded, name), getattr(summary, name))


@pytest.mark.parametrize(
    "record",
    [
        PosteriorSummary,
        SimplexGroundTruth,
        PreprocessedData,
        MapResults,
        MapErrors,
        ChainDiagnostics,
        WorstComponents,
    ],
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


def test_initial_sites_are_found_on_the_coarse_mesh(tmp_path: Path) -> None:
    # The fine mesh is in micrometers, the coarse one in millimeters (a factor of 1000). The sites
    # are the vertices EIKONAL_INITIAL_SITE_INDICES_ON_FINE_MESH of the fine mesh, at 5, 10, 0 mm
    num_fine_vertices = max(EIKONAL_INITIAL_SITE_INDICES_ON_FINE_MESH) + 1
    fine_points = np.zeros((num_fine_vertices, 3))
    for index, x in zip(EIKONAL_INITIAL_SITE_INDICES_ON_FINE_MESH, (5e3, 1e4, 0.0), strict=True):
        fine_points[index] = (x, 0.0, 0.0)
    coarse_points = np.array([[0.0, 0.0, 0.0], [5.1, 0.0, 0.0], [10.0, 0.0, 0.0]])
    fine_path = tmp_path / "fine.vtp"
    coarse_path = tmp_path / "coarse.vtp"
    pv.PolyData(fine_points).save(fine_path)
    pv.PolyData(coarse_points).save(coarse_path)

    assert find_initial_sites_on_coarse_mesh(fine_path, coarse_path, 1) == (1,)
    assert find_initial_sites_on_coarse_mesh(fine_path, coarse_path, 3) == (1, 2, 0)
    with pytest.raises(ValueError, match="number of sites"):
        find_initial_sites_on_coarse_mesh(fine_path, coarse_path, 4)

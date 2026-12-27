"""The reference setup: every default parameter of the runs, in one place.

The configuration classes of the runs have no defaults for scientific parameters; studies and
scripts start from the configurations built here and change what they investigate. To know which
value a run uses unless stated otherwise, read this module and nothing else.

The data locations (meshes, basis vectors, the directory of the preprocessed data, the initial
state of a chain) are arguments, set by the study module or script that builds a config. The values
are those of the reference patient: the calibrated prior (kappa 0.15, tau 4), 1000 observations with
noise variance 1e-2 and a pacing site that is a vertex of the fine mesh, mapped to the coarse one.
The fiber is parametrized by the doubled-angle vector (`reference_parametrization`); the MAP
runs start at a draw of the prior, since the direction of the vector is undefined at zero.

Functions:
    reference_prior_parameters: Parameters of the Bilaplacian SPDE prior.
    reference_parametrization: The doubled-angle vector with its prior mean and smoothing lengths.
    find_initial_sites_on_coarse_mesh: The pacing sites on the coarse mesh, from the fine mesh.
    reference_eikonal_settings: Eikonal forward-solver settings of the reference patient.
    reference_optimizer_strategy: Cameron-Martin L-BFGS stopping on a loss plateau.
    reference_laplace_eigenproblem_settings: Eigensolver and rank of the Laplace approximation.
    reference_inference_problem: The posterior of the preprocessed data.
    reference_moment_fit_config: The moment fit run of the prior parameters.
    reference_prior_mean_config: The prior mean run.
    reference_preprocessing_config: The preprocessing run.
    reference_map_config: The MAP run.
    reference_cross_validation_map_config: The MAP run with a held-out fold of the observations.
    reference_mcmc_config: The MCMC run with the prior as reference measure.
    reference_laplace_config: The Laplace run, for a given MAP estimate.
    reference_laplace_mcmc_config: The MCMC run with the Laplace approximation, computed or stored.
"""

from pathlib import Path

import pyvista as pv
from ls_bayesian.lowrank.eigensolvers import RandomizedDoublePassSettings
from ls_bayesian.optimization.algorithms.cm_lbfgs import CMLBFGSSettings
from ls_bayesian.optimization.components.cautious_update import CautiousUpdateSettings
from ls_bayesian.optimization.components.globalization.line_search import (
    ArmijoBacktrackingLineSearchSettings,
)
from ls_bayesian.optimization.components.seed_scaling import BarzilaiBorweinSeedScalingSettings
from scipy.spatial import cKDTree

from bayes_cep.mcmc.builder import MalaSettings, PcnSettings, ZarrStorageSettings
from bayes_cep.mesh.interpolation import NearestNeighborInterpolationStrategy
from bayes_cep.model.eikonal_map import EikonalSolverSettings
from bayes_cep.model.parametrization import DoubledAngleVectorParametrization
from bayes_cep.model.prior import PriorParameters
from bayes_cep.optimization.initial_guess import FileInitialGuess, PriorSampleInitialGuess
from bayes_cep.optimization.strategies import CMLBFGSStrategy
from bayes_cep.preprocessing.synthetic_observations import ObservationSamplingSettings
from bayes_cep.prior_calibration.cross_validation import HeldOutSplitSettings
from bayes_cep.prior_calibration.moment_fit import (
    CorrelationType,
    DistanceMetric,
    MomentFitSettings,
)
from runs.run_types.laplace import LaplaceRunConfig
from runs.run_types.map import MapRunConfig
from runs.run_types.mcmc import ChainDiagnosticsSettings, McmcRunConfig
from runs.run_types.moment_fit import MomentFitRunConfig
from runs.run_types.preprocessing import PreprocessingRunConfig
from runs.run_types.prior_mean import PriorMeanRunConfig
from runs.shared.inference import InferenceProblemConfig
from runs.shared.laplace_eigenpairs import LaplaceEigenproblemSettings
from runs.shared.mcmc_approximation import (
    ComputedLaplaceApproximation,
    StoredLaplaceApproximation,
)
from runs.shared.project import PROJECT

# Data
NUM_OBSERVATIONS = 1000
NOISE_VARIANCE = 1e-2
OBSERVATION_SEED = 0

# Eikonal forward model of the patient mesh: the pacing sites are these vertices of the fine mesh
# (those of patient 1, the only patient the inference runs use so far): Bachmann's bundle, the
# coronary sinus and the low septum. A run uses the first `num_sites` of them.
EIKONAL_INITIAL_SITE_INDICES_ON_FINE_MESH = (37126, 10896, 20774)
# The fine meshes are in micrometers and the coarse meshes in millimeters (the downsampling
# rescales them), so a position of the fine mesh is multiplied by this to be one of the coarse mesh
FINE_TO_COARSE_MESH_DIMENSION_SCALING_FACTOR = 1e-3

# Prior calibration. The moment fit scores a grid of the prior parameters; the distance bins are in
# mesh units (mm), and the loss uses the first `MOMENT_FIT_NUM_FITTED_BINS` of them.
MOMENT_FIT_KAPPAS = (0.05, 0.1, 0.15, 0.2, 0.3, 0.4, 0.6, 0.8)
MOMENT_FIT_TAUS = (0.3, 0.45, 0.6, 0.8, 1.0, 1.4, 2.0, 3.0, 5.0, 7.0, 10.0, 15.0)
MOMENT_FIT_DISTANCE_BIN_EDGES = (0.0, 0.5, 1.0, 2.0, 4.0, 8.0, 16.0, 32.0, 1000.0)
MOMENT_FIT_NUM_FITTED_BINS = 6
MOMENT_FIT_NUM_PAIRS = 400_000
MOMENT_FIT_NUM_SOURCE_SIMPLICES = 400
MOMENT_FIT_CONCENTRATION_WEIGHT = 6.0
MOMENT_FIT_NUM_PRIOR_SAMPLES = 8
MOMENT_FIT_SEED = 0
# The constant prior mean is chosen among this many equispaced angles over one period.
PRIOR_MEAN_NUM_CANDIDATES = 25

# MAP optimizer (L-BFGS in the Cameron-Martin geometry). A run is converged when the loss, the
# negative log posterior, decreases by less than the tolerance over the window. There is no
# gradient-norm tolerance: the gradient of the data term scales with the inverse noise variance, so
# one absolute value does not serve both noise levels.
MAP_MAX_NUM_ITERATIONS = 2000
MAP_LOSS_DECREASE_TOLERANCE = 0.5
MAP_LOSS_DECREASE_WINDOW = 25
MAP_MEMORY_SIZE = 10
# Barzilai-Borwein seed scaling. `ls_bayesian`'s defaults (clamp `[1e-2, 1e2]`, fallback `1.0`)
# assume a Hessian of order one in the Cameron-Martin metric, i.e. a prior-dominated problem. Here
# the data (many observations, tiny noise variance, broad prior) dominate and the scaling wants
# values of about `1e-7`. Clamping it to `1e-2` costs about a dozen backtracking forward solves per
# iteration, and the neutral fallback `1.0` for the very first iteration (no correction pair yet to
# estimate the scale from) costs about 20 more.
MAP_SEED_SCALING_GAMMA_MIN = 1e-10
MAP_SEED_SCALING_FALLBACK_VALUE = 1e-6

# MCMC sampler. The data (many observations, tiny noise variance) make the likelihood potential
# very sharp relative to the broad prior, so large proposal steps are practically never accepted;
# the step width is a conservative starting point, not a tuned value. The acceptance rate falls
# further once the chain leaves the neighborhood of the MAP.
MCMC_STEP_WIDTH = 1e-7
MCMC_NUM_SAMPLES = 1000
MCMC_SEED = 0
MCMC_CHUNK_SIZE = 100
MCMC_LOG_INTERVAL = 1
MCMC_BURN_IN = 100
MCMC_PLOTTED_COMPONENTS = (0, 42, 100, 1000)
# Vertices of the smallest effective sample size whose traces are saved and plotted
MCMC_NUM_WORST_COMPONENTS = 5

# Preconditioned samplers (with a Laplace approximation). With the exact Gaussian posterior as
# approximation they would be rejection-free at a step width near 1, but the posterior is far from
# Gaussian over the 15820 dimensions: measured from the MAP estimate, the pCN log acceptance is
# about -65 at 0.5, -3 at 0.2 and 0 at 0.05. The values are conservative starting points, not tuned
# ones.
MCMC_PRECONDITIONED_STEP_WIDTH = 0.05

# Laplace approximation. The misfit Hessian has at most one nonzero eigenvalue per observation, so
# the rank is at most the number of observations (1000): this is that rank. The log shows the
# smallest kept eigenvalue; directions beyond it are not corrected, so it should be well below 1.
LAPLACE_NUM_EIGENVALUES = 1000
LAPLACE_OVERSAMPLING = 10
LAPLACE_MINIMUM_EIGENVALUE = 1e-6
LAPLACE_NUM_SAMPLES = 1000

# Doubled-angle vector parametrization. The prior mean of a mean fiber angle $\bar\alpha$ is
# `PRIOR_MEAN_LENGTH` $(\cos 2\bar\alpha, \sin 2\bar\alpha)$. The length, kappa and tau are those
# that `notebooks/prior_calibration.ipynb` finds for the synthetic ground truth; the standard
# deviation of the fluctuations is then about 0.41 per component on the coarse mesh of patient 1, so
# the length sets a moderate preference for the mean orientation. The data only bound the length
# from below (the misfit is flat once the contrast has saturated), and tau is fitted relative to it:
# change both together. The orientation is not set here: it is a file (`prior_mean_path`), zero
# without one (the calibration finds -10 degrees for the synthetic ground truth).
# The forward model maps the vector $u$ to $u / \sqrt{|u|^2 + \varepsilon^2}$ with
# `SMOOTHING_LENGTH` $\varepsilon$. Only its ratio to the standard deviation of the prior matters,
# and it sets how wide the posterior of the angle is. The value is a preliminary choice between 0.1
# (too wide) and 0.3 (slightly too narrow) on one synthetic ground truth; it is still to be
# calibrated. The mean length was chosen with $\varepsilon = 0.1$ and stays fixed when $\varepsilon$
# is varied.
PRIOR_MEAN_LENGTH = 0.4
SMOOTHING_LENGTH = 0.25
# Seed of the draw from the prior that a MAP run starts at (it differs from the seed of the prior,
# and of a synthetic ground truth drawn from it)
INITIAL_GUESS_SEED = 1


def reference_parametrization() -> DoubledAngleVectorParametrization:
    """The doubled-angle vector with the reference prior mean length and smoothing length."""
    return DoubledAngleVectorParametrization(
        mean_length=PRIOR_MEAN_LENGTH, smoothing_length=SMOOTHING_LENGTH
    )


def reference_prior_parameters() -> PriorParameters:
    """Parameters of the Bilaplacian SPDE prior."""
    return PriorParameters(kappa=0.15, tau=4.0, seed=0)


def find_initial_sites_on_coarse_mesh(
    fine_mesh_path: Path, coarse_mesh_path: Path, num_sites: int
) -> tuple[int, ...]:
    """The vertices of the coarse mesh closest to the pacing sites, vertices of the fine mesh.

    The fine mesh is in micrometers and the coarse mesh in millimeters: the position of a site is
    scaled by `FINE_TO_COARSE_MESH_DIMENSION_SCALING_FACTOR` before the search.

    Args:
        fine_mesh_path (Path): Fine mesh (`.vtu`), on which the pacing sites are the vertices
            `EIKONAL_INITIAL_SITE_INDICES_ON_FINE_MESH`.
        coarse_mesh_path (Path): Coarse mesh (`.vtu`) of the inference.
        num_sites (int): How many of the sites to use, taken from the front.

    Returns:
        tuple[int, ...]: Vertex indices of the coarse mesh.

    Raises:
        ValueError: If there are fewer reference sites than `num_sites`, or `num_sites` < 1.
    """
    if not 1 <= num_sites <= len(EIKONAL_INITIAL_SITE_INDICES_ON_FINE_MESH):
        raise ValueError(
            f"The number of sites must be between 1 and "
            f"{len(EIKONAL_INITIAL_SITE_INDICES_ON_FINE_MESH)}, got {num_sites}."
        )
    fine_mesh = pv.read(PROJECT.resolve_path(fine_mesh_path))
    coarse_mesh = pv.read(PROJECT.resolve_path(coarse_mesh_path))
    site_positions = (
        fine_mesh.points[list(EIKONAL_INITIAL_SITE_INDICES_ON_FINE_MESH[:num_sites])]
        * FINE_TO_COARSE_MESH_DIMENSION_SCALING_FACTOR
    )
    return tuple(int(index) for index in cKDTree(coarse_mesh.points).query(site_positions)[1])


def reference_eikonal_settings(
    fine_mesh_path: Path, coarse_mesh_path: Path, num_sites: int = 1
) -> EikonalSolverSettings:
    """Eikonal forward-solver settings of the reference patient on its coarse mesh.

    Args:
        fine_mesh_path (Path): Fine mesh (`.vtu`) that defines the pacing site.
        coarse_mesh_path (Path): Coarse mesh (`.vtu`) of the inference; the pacing sites are its
            vertices closest to those of the fine mesh.
        num_sites (int, optional): Number of pacing sites. Defaults to `1`.

    Returns:
        EikonalSolverSettings: The reference settings.
    """
    return EikonalSolverSettings(
        initial_site_inds=find_initial_sites_on_coarse_mesh(
            fine_mesh_path, coarse_mesh_path, num_sites
        ),
        longitudinal_velocity=0.6,
        transversal_velocity=0.4,
        solver_tolerance=1e-6,
        max_num_iterations=1000,
        max_value=1000.0,
        use_soft_update=True,
        softminmax_order=20,
        softminmax_cutoff=0.01,
    )


def reference_optimizer_strategy() -> CMLBFGSStrategy:
    """Cameron-Martin L-BFGS stopping on the reference loss plateau."""
    return CMLBFGSStrategy(
        lbfgs_settings=CMLBFGSSettings(
            memory_size=MAP_MEMORY_SIZE,
            maximum_num_iterations=MAP_MAX_NUM_ITERATIONS,
            gradient_norm_tolerance=None,
            loss_decrease_tolerance=MAP_LOSS_DECREASE_TOLERANCE,
            loss_decrease_window=MAP_LOSS_DECREASE_WINDOW,
        ),
        line_search_settings=ArmijoBacktrackingLineSearchSettings(),
        cautious_update_settings=CautiousUpdateSettings(),
        seed_scaling_settings=BarzilaiBorweinSeedScalingSettings(
            gamma_min=MAP_SEED_SCALING_GAMMA_MIN, fallback_value=MAP_SEED_SCALING_FALLBACK_VALUE
        ),
    )


def reference_laplace_eigenproblem_settings() -> LaplaceEigenproblemSettings:
    """Randomized double-pass eigensolver and rank of the Laplace approximation."""
    return LaplaceEigenproblemSettings(
        eigensolver=RandomizedDoublePassSettings(oversampling=LAPLACE_OVERSAMPLING, seed=0),
        num_eigenvalues=LAPLACE_NUM_EIGENVALUES,
        minimum_eigenvalue=LAPLACE_MINIMUM_EIGENVALUE,
    )


def reference_inference_problem(
    mesh_path: Path,
    fine_mesh_path: Path,
    basis_vectors_path: Path,
    data_dir: Path,
    num_sites: int = 1,
) -> InferenceProblemConfig:
    """The posterior of the preprocessed data.

    Args:
        mesh_path (Path): Triangular surface mesh (`.vtu`); there is deliberately no default.
        fine_mesh_path (Path): Fine mesh (`.vtu`) that defines the pacing site; there is
            deliberately no default.
        basis_vectors_path (Path): Basis vectors per simplex (`.npy`); there is deliberately no
            default.
        data_dir (Path): Directory with the data and the ground truth (the files of
            `PreprocessedData`, e.g. the `results` directory of a preprocessing run); there is
            deliberately no default.
        num_sites (int, optional): Number of pacing sites. Defaults to `1`.

    Returns:
        InferenceProblemConfig: The reference problem for the given data.
    """
    return InferenceProblemConfig(
        mesh_path=mesh_path,
        basis_vectors_path=basis_vectors_path,
        data_dir=data_dir,
        prior=reference_prior_parameters(),
        eikonal=reference_eikonal_settings(fine_mesh_path, mesh_path, num_sites),
        interpolation=NearestNeighborInterpolationStrategy(),
        parametrization=reference_parametrization(),
    )


def reference_moment_fit_config(mesh_path: Path, angle_field_path: Path) -> MomentFitRunConfig:
    """The moment fit run of the prior parameters against an observed fiber-angle field.

    Args:
        mesh_path (Path): Triangular surface mesh (`.vtu`); there is deliberately no default.
        angle_field_path (Path): Observed angle [rad] per vertex (`.npy`), e.g. the smoothed field
            of a patient; there is deliberately no default.

    Returns:
        MomentFitRunConfig: The reference configuration for the given files; studies sweep the
            files over the patients.
    """
    return MomentFitRunConfig(
        mesh_path=mesh_path,
        angle_field_path=angle_field_path,
        kappas=MOMENT_FIT_KAPPAS,
        taus=MOMENT_FIT_TAUS,
        moment_fit=MomentFitSettings(
            distance_bin_edges=MOMENT_FIT_DISTANCE_BIN_EDGES,
            num_fitted_bins=MOMENT_FIT_NUM_FITTED_BINS,
            num_pairs=MOMENT_FIT_NUM_PAIRS,
            distance_metric=DistanceMetric.GEODESIC,
            num_source_simplices=MOMENT_FIT_NUM_SOURCE_SIMPLICES,
            concentration_weight=MOMENT_FIT_CONCENTRATION_WEIGHT,
            num_prior_samples=MOMENT_FIT_NUM_PRIOR_SAMPLES,
            seed=MOMENT_FIT_SEED,
            correlation_type=CorrelationType.SINE,
        ),
        interpolation=NearestNeighborInterpolationStrategy(),
        parametrization=reference_parametrization(),
    )


def reference_prior_mean_config(
    mesh_path: Path,
    fine_mesh_path: Path,
    basis_vectors_path: Path,
    ground_truth_path: Path,
    num_sites: int = 1,
) -> PriorMeanRunConfig:
    """The prior mean run: the constant that fits synthetic observations of a field best.

    It uses the observation and eikonal settings of `reference_preprocessing_config`, so that the
    observations are those of the preprocessing run that reads the result.

    Args:
        mesh_path (Path): Triangular surface mesh (`.vtu`); there is deliberately no default.
        fine_mesh_path (Path): Fine mesh (`.vtu`) that defines the pacing site; there is
            deliberately no default.
        basis_vectors_path (Path): Basis vectors per simplex (`.npy`); there is deliberately no
            default.
        ground_truth_path (Path): Field [rad] per vertex (`.npy`) that the observations are made
            from; there is deliberately no default.
        num_sites (int, optional): Number of pacing sites. Defaults to `1`.

    Returns:
        PriorMeanRunConfig: The reference configuration for the given files.
    """
    return PriorMeanRunConfig(
        mesh_path=mesh_path,
        basis_vectors_path=basis_vectors_path,
        ground_truth_path=ground_truth_path,
        observations=ObservationSamplingSettings(
            num_observations=NUM_OBSERVATIONS,
            noise_variance=NOISE_VARIANCE,
            seed=OBSERVATION_SEED,
        ),
        eikonal=reference_eikonal_settings(fine_mesh_path, mesh_path, num_sites),
        interpolation=NearestNeighborInterpolationStrategy(),
        num_candidates=PRIOR_MEAN_NUM_CANDIDATES,
    )


def reference_preprocessing_config(
    mesh_path: Path,
    fine_mesh_path: Path,
    basis_vectors_path: Path,
    ground_truth_path: Path,
    prior_mean_path: Path | None,
    num_sites: int = 1,
) -> PreprocessingRunConfig:
    """The preprocessing run: synthetic observations of a ground truth.

    Args:
        mesh_path (Path): Triangular surface mesh (`.vtu`); there is deliberately no default.
        fine_mesh_path (Path): Fine mesh (`.vtu`) that defines the pacing site; there is
            deliberately no default.
        basis_vectors_path (Path): Basis vectors per simplex (`.npy`); there is deliberately no
            default.
        ground_truth_path (Path): Ground-truth angle [rad] per vertex (`.npy`); there is
            deliberately no default.
        prior_mean_path (Path | None): Prior mean [rad] per vertex (`.npy`), e.g. the result of
            a prior mean run, or `None` for zero; there is deliberately no
            default.
        num_sites (int, optional): Number of pacing sites. Defaults to `1`.

    Returns:
        PreprocessingRunConfig: The reference configuration for the given files.
    """
    return PreprocessingRunConfig(
        mesh_path=mesh_path,
        basis_vectors_path=basis_vectors_path,
        ground_truth_path=ground_truth_path,
        prior_mean_path=prior_mean_path,
        observations=ObservationSamplingSettings(
            num_observations=NUM_OBSERVATIONS,
            noise_variance=NOISE_VARIANCE,
            seed=OBSERVATION_SEED,
        ),
        eikonal=reference_eikonal_settings(fine_mesh_path, mesh_path, num_sites),
        interpolation=NearestNeighborInterpolationStrategy(),
    )


def reference_map_config(problem: InferenceProblemConfig) -> MapRunConfig:
    """The MAP run of the reference patient, started at a draw of the prior.

    Args:
        problem (InferenceProblemConfig): The posterior, e.g. `reference_inference_problem(...)`.

    Returns:
        MapRunConfig: The reference configuration for the given problem.
    """
    return MapRunConfig(
        problem=problem,
        optimizer=reference_optimizer_strategy(),
        initial_guess=PriorSampleInitialGuess(seed=INITIAL_GUESS_SEED),
        split=None,
    )


def reference_cross_validation_map_config(
    problem: InferenceProblemConfig,
) -> MapRunConfig:
    """The MAP run of the reference patient with the first fold of a cross-validation held out.

    Args:
        problem (InferenceProblemConfig): The posterior, e.g. `reference_inference_problem(...)`.

    Returns:
        MapRunConfig: The reference configuration; studies sweep
            `split.fold_index` over all folds.
    """
    return MapRunConfig(
        problem=problem,
        optimizer=reference_optimizer_strategy(),
        initial_guess=PriorSampleInitialGuess(seed=INITIAL_GUESS_SEED),
        split=HeldOutSplitSettings(
            num_folds=4,
            fold_index=0,
            seed=0,
        ),
    )


def reference_mcmc_config(
    problem: InferenceProblemConfig, initial_state_path: Path
) -> McmcRunConfig:
    """The MCMC run of the reference patient, with the prior as reference measure.

    Args:
        problem (InferenceProblemConfig): The posterior, e.g. `reference_inference_problem(...)`.
        initial_state_path (Path): `.npy` file with the state the chain starts at; there is
            deliberately no default. The reference chain starts at the MAP estimate.

    Returns:
        McmcRunConfig: The reference configuration for the given problem.
    """
    return McmcRunConfig(
        problem=problem,
        initial_state=FileInitialGuess(path=initial_state_path),
        sampler=MalaSettings(
            step_width=MCMC_STEP_WIDTH,
            storage=ZarrStorageSettings(chunk_size=MCMC_CHUNK_SIZE),
        ),
        approximation=None,
        diagnostics=ChainDiagnosticsSettings(
            burn_in=MCMC_BURN_IN,
            plotted_components=MCMC_PLOTTED_COMPONENTS,
            num_worst_components=MCMC_NUM_WORST_COMPONENTS,
        ),
        num_samples=MCMC_NUM_SAMPLES,
        seed=MCMC_SEED,
        log_interval=MCMC_LOG_INTERVAL,
    )


def reference_laplace_config(
    problem: InferenceProblemConfig, map_estimate_path: Path
) -> LaplaceRunConfig:
    """The Laplace run of the reference patient.

    Args:
        problem (InferenceProblemConfig): The posterior, e.g. `reference_inference_problem(...)`.
        map_estimate_path (Path): `.npy` file with the MAP estimate the approximation is centered
            at; there is deliberately no default.

    Returns:
        LaplaceRunConfig: The reference configuration for the given problem.
    """
    return LaplaceRunConfig(
        problem=problem,
        map_estimate_path=map_estimate_path,
        laplace=reference_laplace_eigenproblem_settings(),
        num_samples=LAPLACE_NUM_SAMPLES,
        sample_seed=0,
    )


def reference_laplace_mcmc_config(
    problem: InferenceProblemConfig,
    map_estimate_path: Path,
    sampler_type: type[PcnSettings] | type[MalaSettings],
    laplace_path: Path | None,
) -> McmcRunConfig:
    """The MCMC run of the reference patient with a Laplace approximation of the posterior.

    The chain starts at the MAP estimate, which is also the center of the approximation. The step
    width is the reference value of preconditioned samplers.

    Args:
        problem (InferenceProblemConfig): The posterior, e.g. `reference_inference_problem(...)`.
        map_estimate_path (Path): `.npy` file with the MAP estimate the approximation is centered
            at and the chain starts at; there is deliberately no default.
        sampler_type (type[PcnSettings] | type[MalaSettings]): The sampler, `PcnSettings` or
            `MalaSettings`; there is deliberately no default.
        laplace_path (Path | None): The `results` directory of a finished Laplace run, from which
            the approximation is read (shared by many chains); `None` computes it in the run.
            There is deliberately no default.

    Returns:
        McmcRunConfig: The reference configuration for the given problem.
    """
    plain = reference_mcmc_config(problem, map_estimate_path)
    approximation: ComputedLaplaceApproximation | StoredLaplaceApproximation
    if laplace_path is None:
        approximation = ComputedLaplaceApproximation(
            laplace=reference_laplace_eigenproblem_settings(), map_estimate_path=map_estimate_path
        )
    else:
        approximation = StoredLaplaceApproximation(
            laplace_path=laplace_path, map_estimate_path=map_estimate_path
        )
    return McmcRunConfig(
        problem=problem,
        initial_state=plain.initial_state,
        sampler=sampler_type(
            step_width=MCMC_PRECONDITIONED_STEP_WIDTH,
            storage=plain.sampler.storage,
        ),
        approximation=approximation,
        diagnostics=plain.diagnostics,
        num_samples=plain.num_samples,
        seed=plain.seed,
        log_interval=plain.log_interval,
    )

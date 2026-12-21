# CLAUDE.md

Guidance for Claude Code (claude.ai/code) in this repository.

# bayes-cep
Non-parametric Bayesian inference of myocardial fiber orientations from electrical activation-time
data (Python ≥3.14). Assembles a fiber-orientation posterior from sibling packages consumed as
local editable path deps: `ls_bayesian` (`../ls-bayesian`, Bayesian inverse-problem toolbox + SPDE
priors) and `eikonax` (`../eikonax`, differentiable eikonal solver); runs and studies use
`pystuds` (`../pystuds`). Check their source directly when debugging across the package boundary.

**Status:** the library in `src/` was rebuilt against the current `ls_bayesian`, `eikonax` and
`pystuds`: `mesh/`, `model/`, `optimization/`, `laplace/`, `mcmc/`, `statistics/`,
`prior_calibration/`, `preprocessing/` and `visualization/`. The runs in `runs/` (preprocessing,
MAP with optional held-out split, Laplace, MCMC, moment fit, prior mean) and the post-processing
`scripts/` are ported. There are no study modules yet (`studies/` does not exist): they
are written when a study is needed.

**Procedure (non-trivial tasks):** inspect code/conventions → short plan → smallest appropriate
change → run checks → review diff.

## Environment (pixi)
- NEVER bare `python`/`pip`/`conda`/`uv`; always `pixi run ...`. Ask before adding deps. Never
  hand-edit `pixi.lock`; commit it with `pyproject.toml` (all pixi config; no `pixi.toml`).
- Envs: `default`, `dev` (+ruff, pre-commit, jupyter), `test` (+pytest). Tools need `-e`:
  `pixi run -e dev ruff check src` / `ruff format src`.
- Tests: `pixi run -e test pytest` (about 15 s). See "Tests" below for what the suite covers and
  what it deliberately does not.
- Pre-commit (`.pre-commit-config.yaml`, copied from `ls-bayesian`): file hygiene, ruff on `src/`,
  `runs/`, `scripts/`, `tests/`, `notebooks/` and `docs/`, `validate-pyproject`. No
  `nbstripout`: tracked notebooks keep their outputs. The hooks are not installed by default
  (`pixi run -e dev pre-commit install`).
- CLI: `bcep-study` (`runs.shared.study_cli`; task `study`) with the commands `show`,
  `create`, `run`, `status`, `collect` and `report` on a study module (`STUDY`). `runs` and
  `studies` are imported from the repository root via `PYTHONPATH` (set by pixi); from another
  directory use `pixi run --manifest-path <repo> bcep-study ...`.
- Data (`data/`, git-tracked): `raw/` and `preprocessed/patient_0N/` (coarse and fine meshes,
  basis vectors, synthetic ground truth, the inputs of the runs).
- The notebooks only demonstrate and save nothing; results live in the run directories of the
  studies.

## Architecture
Builds one `ls_bayesian` `LogPosterior` by supplying its three interfaces (`Likelihood`,
`ParameterToSolutionMap`, `GaussianPrior`) with domain implementations. The parameter $m$ is a
fiber-orientation angle per mesh vertex.

- `mesh/`: `io.py` (pyvista → dolfinx in matching vertex order, triangle-only validation),
  `topology.py` (the one place that reads triangles), `geodesic.py`, `interpolation.py` (vertex→
  simplex matrix; the strategy is always passed explicitly).
- `model/`: `PriorParameters`, `FiberAnglePrior` (adapter of an `ls_bayesian` `SPDEPrior`),
  `FiberTensor` (per-simplex conductivity from the angle), `EikonalParameterToSolutionMap`
  (eikonax forward, discrete adjoint and the forward triangular solve for Jacobian-vector products;
  Hessian-vector products not implemented), `GaussianLogLikelihood`, `build_log_posterior`. The
  prior is `LogPosterior.prior`.
  `_DerivativeCache` is a 3-entry LRU keyed on exactly equal parameter vectors (no tolerance: nearby
  MCMC proposals must not reuse another state's adjoint). `FiberTensor` and eikonax run in single
  precision, the posterior in double.
- `laplace/`: `LaplaceBuilder(settings, log_posterior).build(map_estimate)` gives a low-rank Laplace
  approximation (`ls_bayesian.lowrank`) from the Gauss-Newton products of the `LogPosterior` and
  `model/prior_view.PriorGaussianView` (the prior as reference covariance and MCMC reference
  measure); the eigensolver is any `GeneralizedEigensolver`.
- `mcmc/`: `diagnostics.py` (ESS and autocorrelation of the axial angle, on the sine deviation;
  pooling of several chains: pooled axial mean, R-hat estimates, credible interval),
  `MCMCBuilder` for pCN, MALA and HMC (`PcnSettings`, `MalaSettings`,
  `HmcSettings`: the type of the settings selects the algorithm; HMC adds the leapfrog steps and
  jitter; `build` returns the sampler with its outputs).
  An optional Gaussian `approximation` (e.g. the Laplace approximation as `LowRankGaussianMeasure`)
  is the proposal of pCN and the preconditioner (covariance, mass matrix) of MALA and HMC; the
  `ls_bayesian` algorithms centre on the prior mean themselves. The posterior is far from
  Gaussian: step widths of the preconditioned samplers must be small (0.05 in the old reference),
  the rank must reach the number of observations.
- `optimization/`: `InitialGuessStrategy` (prior mean, scaled prior draw, `.npy`;
  `ChainStateInitialGuess` for MCMC, since the MAP and the chain mean are not in the typical set).
  `CMLBFGSStrategy.build(log_posterior, logger)` returns `CameronMartinPosteriorModel` and
  `CMLBFGSOptimizer` as one pair (L-BFGS in the prior's Cameron-Martin geometry, cautious updates,
  Armijo or strong-Wolfe line search). The Euclidean model, scipy L-BFGS-B, Newton-CG and
  multi-stage MAP are gone.
- `prior_calibration/`: choice of the prior parameters $\kappa$, $\tau$: `moment_fit.py` (simulated
  moments against an observed field), `selection.py` (Laplace evidence over a grid),
  `cross_validation.py` (held-out score, no ground truth). The prior mean (zero, or a constant from
  the prior mean run) is a file read by the preprocessing run.
- `preprocessing/` (angle field of raw fibers, synthetic observations, offline axial smoothing,
  `mesh_downsampling.py`: decimation, smoothing, tag transfer by majority vote, fiber transfer by
  the structure tensor;
  `tag_repair.py`: defects of the tags of a tagged mesh),
  `statistics/` (axial, mod $\pi$: mean and standard deviation via the doubled-angle resultant,
  streamed over a chain with `ls_bayesian.mcmc.storage.iterate_sample_blocks`; error metrics;
  `correlation_length.py`: correlation length estimated from samples),
  `posterior_calibration.py`: coverage of the truth by a posterior standard deviation and the
  calibration curve,
  with the diagnostics of a chain on `sin(2(theta - mean))` in `mcmc/diagnostics.py`.
- `visualization/`: plotting on arrays and paths, never configs, used only by the report step and
  the notebooks; no `pyplot`. Modules are named after the plot type. `panel_plots.plot_panels`
  lays out any panels (`LinePanel`, `ScatterPanel`, `HistogramPanel`, `HeatmapPanel`, `TablePanel`,
  `ViolinPanel`, `StripPanel` from `distribution_plots`;
  each draws itself on an axes) and writes the figure (`path=None` returns it for a notebook).
  `plot_style.PlotStyle` holds the colors and sizes (a seaborn-like look in pure matplotlib; seaborn
  is not a dependency of the package): panels have no colors or font sizes of their own.
  `plot_labels` defines the labels once, in the notation of the documentation: a quantity with a
  symbol ($\kappa$, $\tau$, $\sigma^2$, $\alpha_\text{MAP}$, ...) is labeled by it, not by a name.
  `mesh_plots` (`FieldPanel`, `plot_fields`) renders fields on the mesh with `pyvista`.
- Settings in `src/` carry no defaults for scientific parameters; the reference values are in
  `runs/shared/reference.py`.

## Runs and studies
Runs and studies come from the library `pystuds` (`../pystuds`, editable path dependency; read its
source, `CLAUDE.md` and `examples/`). A **run** is a pure function of one frozen config
(`pystuds.config.RunConfig`), identified by an 8-hex content hash of its canonical JSON (class
names are part of the identity; input file contents and code state go to `metadata.json`, not into
the id). A **study** is a fixed list of runs from a base config plus sweeps (`Axis`, `Zip`,
`Product` over dotted config paths), executed in-process or as a SLURM job array.

- Run API: `Run[ConfigT](config, project, write_to_console=True)`. A subclass sets `config_type`
  and `outputs` (file or directory name relative to `results/` → description; `optional_outputs`
  is a frozenset of keys that are also in `outputs`) and implements `input_files()`,
  `report(directory)` (plots; a separate local step so cluster runs stay headless) and
  `_execute(directory, logger) -> Metrics`. `RunDirectory` gives `path`, `results_path`,
  `plots_path`, `log_path`, `read_metrics()`, `read_state()` and `read_config()`.
- Configs are serialized by `ConfigCodec`: dataclasses, paths, enums, numbers, strings, `None` and
  tuples/lists/dicts of these; no arbitrary objects (so `LaplaceEigenproblemSettings` of `shared/laplace_eigenpairs.py` holds the
  settings of the eigensolver, not the solver). Union fields are resolved through the `__type__`
  tag, `numbers.Real` fields keep their number as it was. A bare relative path in a config is
  relative to the repository root (`PROJECT.resolve_path`), so run ids do not depend on the
  checkout location.
- `runs/` (imported from the repository root) has `shared/`, the code shared by the run types, and
  `run_types/`, the concrete runs, each module with its own config.
  - `shared/`: `reference.py` (the reference values and the `reference_*_config` factories; the
    data locations are arguments), `project.py` (`PROJECT`, the repository as a `pystuds`
    project), `records.py` (`ArrayRecord` with `describe_files` for the `outputs` of a run,
    `describe_array`), `posterior_summary.py` (`PosteriorSummary`, the axial mean and standard
    deviation of the Laplace and MCMC runs, and its plots), `laplace_eigenpairs.py`
    (`LaplaceEigenproblemSettings` and the eigenpair files, shared by the Laplace and MCMC runs),
    `field_plots.py` (a quantity per vertex as map and histogram), `preprocessed_data.py`
    (`PreprocessedData`, the contract between the preprocessing run and the inference runs),
    `inference.py`
    (`InferenceProblemConfig`, embedded as `problem` in the other configs; `assemble_posterior`),
    `study_cli.py` (`bcep-study`).
  - `run_types/preprocessing.py` is the only place where data is generated (synthetic observations
    of a ground truth file, prior mean file or zero).
  - `map.py` only optimizes (`CMLBFGSStrategy`; the initial guess is the prior mean, a prior draw
    or a file); its histories start at the initial guess; it saves the errors per vertex
    (`MapErrors`) for the plots of the studies; with a `split` it holds out one fold of the
    observations and scores the prediction (cross-validation,
    `prior_calibration/cross_validation.py`). `laplace.py` builds
    the Laplace approximation at a stored MAP estimate. They read the preprocessed data and
    nothing else of the data side; the ground truth in it is used for error metrics only.
  - There is one MCMC run, `mcmc.py`. Its `approximation` is `None` (prior as reference),
    `ComputedLaplaceApproximation` (computed in the run from a MAP estimate) or
    `StoredLaplaceApproximation` (the eigenpairs of a finished `laplace.py` run, shared by a sweep
    of chains), both in `shared/mcmc_approximation.py`; `initial_state` may be a draw from the
    approximation. The algorithm (pCN, MALA, HMC) is the type of `sampler`. The run streams the
    chain diagnostics and keeps the chains of the vertices of the smallest effective sample size
    (`WorstComponents`) and plots violins of the effective sample size and of the error against the prior
    mean; with a stored approximation its report compares the posterior standard
    deviation of the chain with that of the Laplace run. `compute_posterior_summary` and
    `compute_chain_diagnostics` are module functions.
  - The prior is calibrated by two runs: `moment_fit.py` scores a grid of kappa/tau against the
    fiber field of one patient (a study sweeps the patients), and `prior_mean.py` chooses the
    constant prior mean that fits synthetic observations best (the file a preprocessing run reads
    as `prior_mean_path`).
- Result, plot and log file names are defined once per run (an `ArrayRecord` or module constants)
  and used by `outputs`, `_execute` and `report`; never repeat a file name as a string literal.
- A study module defines `STUDY` (a `StudySetup`) and is executed from its file, not imported; its
  `root` is the study directory. A study of inference runs sweeps `problem.data_dir` over the
  `results` directories of the preprocessing runs. After `bcep-study collect` (which writes
  `<study>/summary/run_table.csv`: the swept parameters and the metrics), the scripts in
  `scripts/` post-process it: `map_study.py` (heatmaps over kappa/tau, run
  comparisons, and the best prior of each noise model by error and by held-out score: violins,
  seed spread, error CDFs and MAP fields; the best priors need the error arrays of the MAP runs),
  `mcmc_study.py` (step-width comparison, and the pooled posterior of the chains
  that differ by their seed),
  `laplace_study.py` (calibration of the Laplace approximations over the grid: coverage of the
  truth by the posterior standard deviation, as heatmaps, calibration curves, violins of the
  standard deviation and fields; the
  Laplace run reports the coverage as metrics),
  `prior_selection_study.py` (prior selection by skill, Laplace evidence or held-out
  score; the studies must sweep `problem.data_dir`, `problem.prior.kappa` and `problem.prior.tau`),
  `moment_fit_study.py` (pools the moment fits of the patients: best pairs,
  out-of-sample table, pooled estimate). They share `runs/shared/study_summary.py` (reading the
  done runs of a study, the data directory of a run, the kappa/tau heatmap); the selection script
  writes all its files into the summary directory of the MAP study. Run them with
  `pixi run python scripts/<name>.py`.
- Notebooks (`notebooks/`) are for demonstration. What they save (the MAP estimate, the Laplace
  eigenpairs, the MCMC chain, the moment fits, the synthetic ground truth, the preprocessed meshes and fields, the UACs and the
  transferred fibers) gets a record of its settings, input hashes and code
  state next to it (`bayes_cep.provenance`: `write_provenance`, `find_differences_to_provenance`),
  which is compared on loading; they save no other data: `map`, `laplace`,
  `mcmc`, `prior_calibration`, `prior_exploration`, `forward_map`, `data_preprocessing`,
  `uac_transfer` (`synthetic_ground_truth` writes the synthetic ground truth that the runs read).
  The `map` notebook can save its MAP estimate (`SAVE_MAP`) and load it again (`LOAD_SAVED_MAP`);
  the `laplace` notebook loads that estimate, and can save the eigenpairs of its Laplace
  approximation (`SAVE_LAPLACE`) and reuse them (`LOAD_SAVED_LAPLACE`); the `mcmc` notebook reads
  the MAP estimate of a finished run and can save its chain (`SAVE_CHAIN`) and load it again
  (`LOAD_SAVED_CHAIN`); the `prior_calibration` notebook can save the moment fits of the
  patients (`SAVE_FITS`) and load them again (`LOAD_SAVED_FITS`); `data_preprocessing` and
  `uac_transfer` load their saved
  results with `LOAD_SAVED_RESULT`. They import only
  from `bayes_cep`, never from `runs` (their parameters are spelled out). Do not execute them
  unasked. Build panels first and pass them to `plot_panels`; no long nested plot calls.

## Tests
The suite in `tests/` is deliberately slim and fast (the whole run takes well under half a minute).
This is a liquid application layer, so the tests pin down what is stable: our own mathematics and
the wiring between the parts, not the libraries underneath.
- **Test our logic only.** `ls_bayesian`, `eikonax` and `pystuds` have their own suites: no
  convergence, accuracy or algorithm tests of optimizers, samplers, eigensolvers, the eikonal solver
  or the run machinery. Test that our wrappers call them correctly and that our adapters agree with
  each other (e.g. the adjoint and the forward product of the map are transposes of each other, the
  assembled posterior gradient matches finite differences, the vertex order survives the mesh
  conversion).
- **No full runs.** Never execute a MAP, Laplace or MCMC run, a study or a notebook in a test. Runs
  are covered by their configurations (JSON round trip, identity) and records, and by the helper
  functions of the scripts on fabricated tables or run directories.
- **Invariants and analytical cases over snapshots.** Axial angles do not see the branch (θ and
  θ + π), pooled halves of a chain equal the whole chain, interpolation reproduces a linear field.
  No golden values of whole results; seed every generator (`np.random.default_rng(seed)`, the
  `rng` fixture).
- **Tolerances are justified once and never loosened to pass.** If a numerical result changes,
  find out why. The forward map is single precision: finite-difference checks use a step of `1e-2`
  and a relative tolerance of `1e-3` (the truncation error of the central difference), stated in
  the test module.
- **Tiny synthetic meshes.** `tests/helpers.py` builds a triangulated unit square; the real
  patient meshes are used only to build reference configurations. The tests need no data that is
  not tracked in `data/`.
- **Layout.** One flat file per area of the code (`test_<area>.py`), plain functions with full
  type hints, `parametrize` for variants, fixtures only in `conftest.py`, importable helpers and
  constants in `helpers.py`. A setup that two tests share is a fixture or a helper, never copied. No markers, no
  slow tier: a test that needs one does not belong here.
- **A change of behavior needs a test only where it touches our logic or wiring.** A docstring
  that a test contradicts is a bug in the docstring (fix it), not a reason to drop the test.
- The `test` env has only `pytest`; do not add test dependencies unasked.

## Documentation
Sphinx with the stack of `ls-bayesian` (pydata theme, MyST, autosummary, napoleon): `pixi run -e docs
docs` builds `docs/_build/html`, `pixi run -e docs docs-serve` serves it.
- `docs/api/`: one page per subpackage of `src/bayes_cep/`, generated from the docstrings (module
  lists only; the generated pages are not tracked). The application layer (`runs/`, `scripts/`)
  is deliberately not in the API reference: it changes too often.
- `docs/guide/` (runs and studies, data) and `docs/method/` (model, prior calibration,
  conventions) are prose. A change of a run type, a post-processing script, the data layout or a
  convention must update the page that describes it.
- `docs/conf.py` converts `$...$` / `$$...$$` math and the `[`Name`][path]` links of the
  docstrings; new docstring syntax needs a conversion there.
- The notebooks are copied into the build and rendered with their stored outputs; the build never
  executes them (`nb_execution_mode = "off"`). Warnings are not errors yet: keep the build free of
  them, and turn on `-W` in the task when it has been clean for a while.

## Design & style
- Priorities: numerical correctness > reproducibility > clear APIs > performance > convenience.
- Explicit over clever; composition over inheritance; frozen dataclasses for settings; adapters for
  independently developed interfaces. Vectorise, no element loops. Validate once at the public API
  (`ValueError` with the offending value). Long, self-explanatory names. Prefer methods over free
  functions for behavior private to a class.
- Google docstrings, full type hints, `@override`, ruff (`E,W,F,I,UP,B,SIM,TID252`, line-length
  100, no relative imports); no `# noqa` without a documented reason.
- Docstring math/shapes/dtypes; LaTeX via raw docstrings (`r"""..."""`); full-path
  links, e.g. `` [`FiberAnglePrior`][bayes_cep.model.prior.FiberAnglePrior] `` (`docs/conf.py`
  turns them into Sphinx cross-references).

## Numerical code
Before changing an algorithm: understand the math, preserve semantics, check shapes, vertex-vs-
simplex indexing, and conditioning; don't "fix" unusual math without knowing why it's there.
`mesh/io.py`, `model/eikonal_map.py` and `model/prior.py` assume one fixed vertex ordering
across the pyvista→dolfinx conversion and the vertex→simplex interpolation matrix.

# CLAUDE.md

Guidance for Claude Code (claude.ai/code) in this repository.

# bayes-cep
Non-parametric Bayesian inference of myocardial fiber orientations from electrical activation-time
data (Python ≥3.14). Assembles a fiber-orientation posterior from sibling packages consumed as
local editable path deps: `ls_bayesian` (`../ls-bayesian`, Bayesian inverse-problem toolbox + SPDE
priors) and `eikonax` (`../eikonax`, differentiable eikonal solver); runs and studies use
`pystuds` (`../pystuds`). Check their source directly when debugging across the package boundary.

**Status:** the library in `src/` was rebuilt against the current `ls_bayesian`, `eikonax` and
`pystuds` (branch `rewrite-core`): `mesh/`, `model/`, `optimization/`, `laplace/`, `mcmc/`,
`statistics/`, `prior_calibration/`, `preprocessing/` and `visualization/`. The runs in
`runs/` (preprocessing, MAP, cross-validation MAP, Laplace, MCMC, `reference.py`) and the
post-processing `scripts/` are ported. There are no study modules yet (`studies/` does not exist):
they are written when a study is needed.

**Procedure (non-trivial tasks):** inspect code/conventions → short plan → smallest appropriate
change → run checks → review diff.

## Environment (pixi)
- NEVER bare `python`/`pip`/`conda`/`uv`; always `pixi run ...`. Ask before adding deps. Never
  hand-edit `pixi.lock`; commit it with `pyproject.toml` (all pixi config; no `pixi.toml`).
- Envs: `default`, `dev` (+ruff, pre-commit, jupyter), `test` (+pytest). Tools need `-e`:
  `pixi run -e dev ruff check src` / `ruff format src`.
- There is no test suite (removed on purpose, commit `92fb8f1`); the `test` env stays for a future
  one. Do not recreate tests unasked.
- Pre-commit (`.pre-commit-config.yaml`, copied from `ls-bayesian`): file hygiene, ruff on `src/`,
  `runs/`, `scripts/` and `notebooks/`, `validate-pyproject`. No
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
- `mcmc/`: `diagnostics.py` (ESS and autocorrelation of the axial angle, on the sine deviation),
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
  with the diagnostics of a chain on `sin(2(theta - mean))` in `mcmc/diagnostics.py`.
- `visualization/`: plotting on arrays and paths, never configs, used only by the report step and
  the notebooks; no `pyplot`. Modules are named after the plot type. `panel_plots.plot_panels`
  lays out any panels (`LinePanel`, `ScatterPanel`, `HistogramPanel`, `HeatmapPanel`, `TablePanel`;
  each draws itself on an axes) and writes the figure (`path=None` returns it for a notebook).
  `plot_style.PlotStyle` holds the colors and sizes (a seaborn-like look in pure matplotlib; seaborn
  is not a dependency of the package): panels have no colors or font sizes of their own.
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
  tuples/lists/dicts of these; no arbitrary objects (so `LaplaceEigenproblemSettings` holds the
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
    deviation of the Laplace and MCMC runs, and its plots), `preprocessed_data.py`
    (`PreprocessedData`, the contract between the preprocessing run and the inference runs),
    `inference.py`
    (`InferenceProblemConfig`, embedded as `problem` in the other configs; `assemble_posterior`),
    `study_cli.py` (`bcep-study`).
  - `run_types/preprocessing.py` is the only place where data is generated (synthetic observations
    of a ground truth file, prior mean file or zero).
  - `map.py` only optimizes (`CMLBFGSStrategy`; the initial guess is the prior mean, a prior draw
    or a file); with a `split` it holds out one fold of the observations and scores the
    prediction (cross-validation, `prior_calibration/cross_validation.py`). `laplace.py` builds
    the Laplace approximation at a stored MAP estimate. They read the preprocessed data and
    nothing else of the data side; the ground truth in it is used for error metrics only.
  - There is one MCMC run, `mcmc.py`. Its `approximation` is `None` (prior as reference),
    `ComputedLaplaceApproximation` (computed in the run from a MAP estimate) or
    `StoredLaplaceApproximation` (the eigenpairs of a finished `laplace.py` run, shared by a sweep
    of chains), both in `shared/mcmc_approximation.py`; `initial_state` may be a draw from the
    approximation. The algorithm (pCN, MALA, HMC) is the type of `sampler`. The run streams the chain
    diagnostics; `compute_posterior_summary` and `compute_chain_diagnostics` are module functions (reused for
    chains that did not finish).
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
  `scripts/` post-process it: `postprocess_map_study.py` (heatmaps over kappa/tau, run
  comparisons), `postprocess_mcmc_study.py` (step-width comparison, and the pooled posterior of the chains that differ by their seed),
  `postprocess_prior_selection_study.py` (prior selection by skill, Laplace evidence or held-out
  score; the studies must sweep `problem.data_dir`, `problem.prior.kappa` and `problem.prior.tau`),
  `postprocess_prior_calibration_study.py` (pools the moment fits of the patients: best pairs,
  out-of-sample table, pooled estimate) and `postprocess_truncated_chains.py` (diagnostics of chains that did not finish). Run
  them with `pixi run python scripts/<name>.py`.
- Notebooks (`notebooks/`) are for demonstration and save no data or provenance: `map`, `laplace`,
  `mcmc`, `prior_calibration`, `prior_exploration`, `forward_map`, `data_preprocessing`,
  `uac_transfer` (`synthetic_ground_truth` writes the synthetic ground truth that the runs read).
  The `laplace` and `mcmc` notebooks read the MAP estimate of a finished run. They import only
  from `bayes_cep`, never from `runs` (their parameters are spelled out). Do not execute them
  unasked. Build panels first and pass them to `plot_panels`; no long nested plot calls.

## Design & style
- Priorities: numerical correctness > reproducibility > clear APIs > performance > convenience.
- Explicit over clever; composition over inheritance; frozen dataclasses for settings; adapters for
  independently developed interfaces. Vectorise, no element loops. Validate once at the public API
  (`ValueError` with the offending value). Long, self-explanatory names. Prefer methods over free
  functions for behavior private to a class.
- Google docstrings, full type hints, `@override`, ruff (`E,W,F,I,UP,B,SIM,TID252`, line-length
  100, no relative imports); no `# noqa` without a documented reason.
- Docstring math/shapes/dtypes; LaTeX via raw docstrings (`r"""..."""`); mkdocstrings full-path
  links, e.g. `` [`FiberAnglePrior`][bayes_cep.model.prior.FiberAnglePrior] ``.

## Numerical code
Before changing an algorithm: understand the math, preserve semantics, check shapes, vertex-vs-
simplex indexing, and conditioning; don't "fix" unusual math without knowing why it's there.
`mesh/io.py`, `model/eikonal_map.py` and `model/prior.py` assume one fixed vertex ordering
across the pyvista→dolfinx conversion and the vertex→simplex interpolation matrix.

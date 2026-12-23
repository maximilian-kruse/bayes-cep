# CLAUDE.md

Guidance for Claude Code (claude.ai/code) in this repository.

# bayes-cep
Non-parametric Bayesian inference of myocardial fiber orientations from electrical activation-time
data (Python ≥3.14). Assembles a fiber-orientation posterior from sibling packages consumed as
local editable path deps: `ls_bayesian` (`../ls-bayesian`, inverse-problem toolbox + SPDE priors),
`eikonax` (`../eikonax`, differentiable eikonal solver) and, for runs and studies, `pystuds`
(`../pystuds`). Check their source directly when debugging across the package boundary.

**Status:** `src/`, the runs in `runs/` and the post-processing `scripts/` are ported to the
current sibling packages. There are no study modules yet (`studies/` does not exist): they are
written when a study is needed.

**Procedure (non-trivial tasks):** inspect code/conventions → short plan → smallest appropriate
change → run checks → review diff.

## Environment (pixi)
- NEVER bare `python`/`pip`/`conda`/`uv`; always `pixi run ...`. Ask before adding deps. Never
  hand-edit `pixi.lock`; commit it with `pyproject.toml` (all pixi config; no `pixi.toml`).
- Envs: `default`, `dev` (+ruff, pre-commit, jupyter), `test` (+pytest). Tools need `-e`:
  `pixi run -e dev ruff check src`; tests: `pixi run -e test pytest` (about 15 s).
- Pre-commit (`.pre-commit-config.yaml`): file hygiene (Zarr stores excluded), ruff on `src/`,
  `runs/`, `scripts/`, `tests/`, `notebooks/`, `docs/`, `validate-pyproject`. No `nbstripout`:
  tracked notebooks keep their outputs. Hooks are not installed by default
  (`pixi run -e dev pre-commit install`).
- CLI: `bcep-study` (`runs.shared.study_cli`; task `study`) with `show`, `create`, `run`,
  `status`, `collect`, `report` on a study module (`STUDY`). `runs` and `studies` are imported from
  the repository root via `PYTHONPATH` (set by pixi); from another directory use
  `pixi run --manifest-path <repo> bcep-study ...`.
- Data (`data/`, git-tracked): `raw/` and `preprocessed/patient_0N/` (meshes, bases, smoothed and
  synthetic fields: the inputs of the runs); `results/` holds what the notebooks save.

## Architecture
One `ls_bayesian` `LogPosterior` is built by supplying its three interfaces (`Likelihood`,
`ParameterToSolutionMap`, `GaussianPrior`). The parameter $m$ holds per mesh vertex a fiber angle
or the doubled-angle vector, as set by the `FiberParametrization`.

- `mesh/`: `io.py` (pyvista → dolfinx, same vertex order, triangles only), `topology.py` (the one
  place that reads triangles), `geodesic.py`, `interpolation.py` (vertex→simplex matrix; the
  strategy is always passed explicitly).
- `model/`: `PriorParameters`, `FiberAnglePrior` (adapter of an `ls_bayesian` `SPDEPrior`),
  `FiberVectorPrior` (two independent angle priors), `FiberTensor` (metric tensor from a
  `FiberProjectorRule`: the angle, or the doubled-angle vector, smoothly normalized to length one, `smoothing_length` ε),
  `FiberParametrization` (strategy: `AngleParametrization`, `DoubledAngleVectorParametrization`;
  tensor field, prior and angle readout of one parameter vector, required by `PosteriorSettings`
  and the forward map), `EikonalParameterToSolutionMap` (forward, discrete adjoint, forward
  triangular solve for Jacobian-vector products; no Hessian-vector products),
  `GaussianLogLikelihood`, `build_log_posterior`. `_DerivativeCache` is a 3-entry LRU on exactly
  equal parameter vectors (no tolerance). `FiberTensor` and eikonax run in single precision, the
  posterior in double.
- `laplace/`: `LaplaceBuilder(settings, log_posterior).build(map_estimate)` gives a low-rank
  Laplace approximation from Gauss-Newton products and `model.prior.PriorGaussianView`.
- `mcmc/`: `diagnostics.py` (ESS, autocorrelation, pooling of chains on the sine deviation of the
  axial angle) and `MCMCBuilder` for pCN, MALA, HMC (the type of the settings selects the
  algorithm). An optional Gaussian `approximation` (e.g. Laplace) is the pCN proposal and the
  preconditioner of MALA/HMC. The posterior is far from Gaussian: step widths must be small
  (0.05 in the old reference) and the rank must reach the number of observations.
- `optimization/`: `InitialGuessStrategy`, `CMLBFGSStrategy.build(log_posterior, logger)` (L-BFGS
  in the prior's Cameron-Martin geometry, cautious updates, Armijo or strong-Wolfe line search).
- `prior_calibration/`: `moment_fit.py` (simulated moments of kappa/tau against an observed
  field), `selection.py` (Laplace evidence), `cross_validation.py` (held-out score). The prior
  mean (zero or a constant from the prior mean run) is a file read by the preprocessing run.
- `preprocessing/` (angle field of raw fibers, synthetic observations, offline axial smoothing,
  mesh downsampling, tag repair), `statistics/` (axial, mod $\pi$: doubled-angle resultant mean
  and std, error metrics, correlation length; `posterior_calibration.py`: coverage and
  calibration curve), `provenance.py`.
- `visualization/`: plotting on arrays and paths, never configs; no `pyplot`. Modules are named
  after the plot type; `panel_plots.plot_panels` lays out panels (`LinePanel`, `ScatterPanel`,
  `HistogramPanel`, `HeatmapPanel`, `TablePanel`, `ViolinPanel`, `StripPanel`) and returns the
  figure for `path=None`. `plot_style.PlotStyle` holds colors and sizes (panels have none of their
  own). `plot_labels` defines the labels once, in the notation of the documentation (a quantity
  with a symbol is labeled by it). `mesh_plots` renders fields on the mesh with `pyvista`.
- Resolution: the parameter lives on vertices, everything compared with the ground truth on the
  simplices. `model.parametrization.compute_simplex_fiber_angles` interpolates the parameter and
  reads the angles there; error metrics, posterior summaries (axial mean/std), calibration and chain
  diagnostics are per simplex (`SimplexGroundTruth` stores the truth in the results), with no
  observed/unobserved split. Only activation-time errors are per vertex.
- Settings in `src/` carry no defaults for scientific parameters; the reference values are in
  `runs/shared/reference.py`.

## Runs and studies
From `pystuds` (read its source, `CLAUDE.md`, `examples/`). A **run** is a pure function of one
frozen config (`pystuds.config.RunConfig`), identified by an 8-hex hash of its canonical JSON
(class names count; input file contents and code state go to `metadata.json`). A **study** is a
fixed list of runs from a base config plus sweeps (`Axis`, `Zip`, `Product`), in-process or as a
SLURM job array.

- Run API: `Run[ConfigT](config, project, write_to_console=True)`; a subclass sets `config_type`
  and `outputs` (name → description; `optional_outputs`) and implements `input_files()`,
  `report(directory)` (plots, a separate local step) and `_execute(directory, logger) -> Metrics`.
- Configs are serialized by `ConfigCodec`: dataclasses, paths, enums, numbers, strings, `None`,
  tuples/lists/dicts of these; no arbitrary objects. Union fields use the `__type__` tag. A bare
  relative path is relative to the repository root (`PROJECT.resolve_path`).
- `runs/shared/` holds the shared code (`reference.py`, `project.py`, `records.py`,
  `posterior_summary.py`, `laplace_eigenpairs.py`, `field_plots.py`, `preprocessed_data.py`,
  `inference.py` with `InferenceProblemConfig` embedded as `problem`, `study_cli.py`,
  `study_summary.py`); `runs/run_types/` the concrete runs, each module with its own config:
  - `preprocessing.py` is the only place where data is generated (synthetic observations of a
    ground truth file, prior mean file or zero).
  - `map.py` only optimizes (optional `split` holds out a fold and scores the prediction);
    `laplace.py` builds the Laplace approximation at a stored MAP estimate. They read the
    preprocessed data only; the ground truth is used for error metrics only.
  - `mcmc.py` is the one MCMC run: `approximation` is `None`, `ComputedLaplaceApproximation` or
    `StoredLaplaceApproximation` (`shared/mcmc_approximation.py`); the algorithm is the type of
    `sampler`. It streams the chain diagnostics and keeps the chains of the worst components.
  - `moment_fit.py` scores a kappa/tau grid against one patient's field (a study sweeps the
    patients); `prior_mean.py` chooses the constant prior mean that fits synthetic observations
    (angle parametrization only; the `prior_calibration` notebook calibrates the vector prior to the
    synthetic ground truth: constant mean by the arrival-time misfit, then the moment fit with it).
- Result, plot and log file names are defined once per run (an `ArrayRecord` or module constants)
  and used by `outputs`, `_execute` and `report`; never repeat one as a string literal.
- A study module defines `STUDY` (a `StudySetup`) and is executed from its file, not imported;
  studies of inference runs sweep `problem.data_dir` over the preprocessing results. After
  `bcep-study collect` (writes `<study>/summary/run_table.csv`), post-process with
  `pixi run python scripts/<name>.py`: `map_study.py`, `laplace_study.py`, `mcmc_study.py`,
  `prior_selection_study.py` (needs `problem.data_dir`, `problem.prior.kappa`/`tau` swept),
  `moment_fit_study.py`. Details: `docs/guide/runs-and-studies.md`.
- Notebooks (`notebooks/`) are for demonstration: `map`, `laplace`, `mcmc`, `prior_calibration`,
  `prior_exploration`, `forward_map`, `data_preprocessing`, `uac_transfer`,
  `synthetic_ground_truth`. The inference notebooks work on the synthetic ground truth, a sample of
  the angle prior (the inference uses the vector prior); like a patient field it is the angle alone,
  observed through the exact angle map. What they save (MAP estimate, Laplace eigenpairs, MCMC
  chain, moment fits, ground truth, preprocessed fields, UACs, transferred fibers) gets a provenance
  record next to it (`bayes_cep.provenance`: `write_provenance`, `find_differences_to_provenance`),
  compared on loading; they save no other data. Flags: `SAVE_MAP`/`LOAD_SAVED_MAP`,
  `SAVE_LAPLACE`/`LOAD_SAVED_LAPLACE`, `SAVE_CHAIN`/`LOAD_SAVED_CHAIN`,
  `SAVE_FITS`/`LOAD_SAVED_FITS`, `LOAD_SAVED_RESULT`. They import only from `bayes_cep`, never from
  `runs`. Do not execute them unasked. Build panels first and pass them to `plot_panels`.

## Tests
The suite in `tests/` is slim and fast (well under half a minute) and pins down our own
mathematics and wiring, not the libraries underneath.
- **Test our logic only.** No convergence or accuracy tests of `ls_bayesian`, `eikonax`,
  `pystuds`. Test that wrappers call them correctly and adapters agree (adjoint vs forward
  product, posterior gradient vs finite differences, vertex order across the mesh conversion).
- **No full runs.** Never execute a MAP, Laplace or MCMC run, a study or a notebook in a test;
  runs are covered by configs (JSON round trip, identity), records and the script helpers on
  fabricated data.
- **Invariants and analytical cases over snapshots**; no golden values; seed every generator
  (`np.random.default_rng(seed)`, the `rng` fixture).
- **Tolerances are justified once and never loosened to pass.** The forward map is single
  precision: finite-difference checks use step `1e-2` and relative tolerance `1e-3`.
- **Tiny synthetic meshes** from `tests/helpers.py` (unit square); no data beyond `data/`.
- **Layout.** One flat `test_<area>.py` per area, plain functions with type hints, `parametrize`,
  fixtures only in `conftest.py`, helpers in `helpers.py`, shared setups never copied. No markers,
  no slow tier. A docstring that a test contradicts is a bug in the docstring.
- The `test` env has only `pytest`; no test dependencies unasked.

## Documentation
Sphinx (pydata theme, MyST, autosummary, napoleon): `pixi run -e docs docs` builds
`docs/_build/html`, `docs-serve` serves it.
- `docs/api/`: one page per subpackage of `src/bayes_cep/` (module lists, generated from
  docstrings). `runs/` and `scripts/` are deliberately not in the API reference.
- `docs/guide/` (runs and studies, data) and `docs/method/` (model, prior calibration,
  conventions) are prose: a change of a run type, script, data layout or convention must update
  the page that describes it.
- `docs/conf.py` converts `$...$` math and `[`Name`][path]` links; new docstring syntax needs a
  conversion there. Notebooks are rendered with stored outputs, never executed. Keep the build
  free of warnings.

## Design & style
- Priorities: numerical correctness > reproducibility > clear APIs > performance > convenience.
- Explicit over clever; composition over inheritance; frozen dataclasses for settings; adapters
  for independently developed interfaces. Vectorise, no element loops. Validate once at the
  public API (`ValueError` with the offending value). Long, self-explanatory names. Prefer methods
  over free functions for behavior private to a class.
- Google docstrings, full type hints, `@override`, ruff (`E,W,F,I,UP,B,SIM,TID252`, line length
  100, no relative imports); no `# noqa` without a documented reason.
- Docstrings: math, shapes, dtypes; LaTeX in raw docstrings (`r"""..."""`); full-path links, e.g.
  `` [`FiberAnglePrior`][bayes_cep.model.prior.FiberAnglePrior] ``.

## Numerical code
Before changing an algorithm: understand the math, preserve semantics, check shapes,
vertex-vs-simplex indexing and conditioning; don't "fix" unusual math without knowing why it is
there. `mesh/io.py`, `model/eikonal_map.py` and `model/prior.py` assume one fixed vertex ordering
across the pyvista→dolfinx conversion and the vertex→simplex interpolation matrix.

# CLAUDE.md

Guidance for Claude Code (claude.ai/code) in this repository. It holds rules and traps only, not a
description of the code: add a line only if reading the nearby code would not prevent the mistake.

# bayes-cep
Non-parametric Bayesian inference of myocardial fiber orientations from electrical activation-time
data. One `ls_bayesian` `LogPosterior` is assembled from a likelihood, an eikonal
parameter-to-solution map (`eikonax`) and a Gaussian SPDE prior; runs and studies build on
`pystuds`. All three are local editable path deps (`../ls-bayesian`, `../eikonax`, `../pystuds`):
read their source when debugging across the package boundary.

**Procedure (non-trivial tasks):** inspect code/conventions → short plan → smallest appropriate
change → run checks → review diff.

**Where to look:** `docs/method/` (model, prior calibration, conventions), `docs/guide/` (runs and
studies, data), `runs/shared/reference.py` (reference values).

## Environment (pixi)
- NEVER bare `python`/`pip`/`conda`/`uv`; always `pixi run ...`. Ask before adding deps. Never
  hand-edit `pixi.lock`; commit it with `pyproject.toml` (all pixi config; no `pixi.toml`).
- Tools need their env: `pixi run -e dev ruff check src`, `pixi run -e test pytest`,
  `pixi run -e docs docs`.
- Tracked notebooks keep their outputs (no `nbstripout`).

## Traps
- **One vertex order everywhere**, that of the pyvista mesh, across the dolfinx conversion and the
  vertex→simplex interpolation matrix.
- **Vertices vs. simplices.** The parameter lives on vertices; everything compared with the ground
  truth lives on simplices (interpolate first, then read angles). Only activation-time errors are
  per vertex. Mixing them often passes every shape check.
- **Precision.** `FiberTensor` and eikonax run in single precision, the posterior in double.
- **Fibers are axial** (mod $\pi$): never average or difference raw angles.

## Rules
- Settings in `src/` carry no defaults for scientific parameters; the reference values are in
  `runs/shared/reference.py`.
- Only the preprocessing run generates data. Inference uses the ground truth for error metrics only.
- Triangles are read in `mesh/topology.py` only; the interpolation strategy is always passed
  explicitly.
- Result, plot and log file names are defined once per run; never repeat one as a string literal.
- `visualization/` takes arrays and paths, never configs; no `pyplot`; colors and sizes come from
  `PlotStyle`, labels from `plot_labels`.
- Notebooks are demonstrations. They import from `bayes_cep`, never from `runs`, and everything
  they save gets a provenance record. Do not execute them unasked.

## Tests
Slim and fast (well under half a minute): they pin down our own mathematics and wiring.
- No convergence or accuracy tests of `ls_bayesian`, `eikonax` or `pystuds`.
- No full runs: never execute a MAP, Laplace or MCMC run, a study or a notebook in a test.
- Invariants and analytical cases over snapshots; no golden values; seed every generator.
- Tolerances are justified once and never loosened to pass. Finite-difference checks of the forward
  map use step `1e-2` and relative tolerance `1e-3`.
- Tiny synthetic meshes from `tests/helpers.py`; no data beyond `data/`.
- One flat `test_<area>.py` per area, plain typed functions, fixtures in `conftest.py`, helpers in
  `helpers.py`; no markers, no slow tier, no new test dependencies unasked.
- A docstring that a test contradicts is a bug in the docstring.

## Documentation
- A change of a run type, script, data layout or convention must update the page in `docs/guide/`
  or `docs/method/` that describes it. `docs/api/` covers `src/` only.
- `docs/conf.py` converts `$...$` math and `[`Name`][path]` links; new docstring syntax needs a
  conversion there. Keep the build free of warnings.

## Design & style
- Priorities: numerical correctness > reproducibility > clear APIs > performance > convenience.
- Explicit over clever; composition over inheritance; frozen dataclasses for settings; adapters
  for independently developed interfaces. Vectorize, no element loops. Validate once at the
  public API (`ValueError` with the offending value). Long, self-explanatory names. Prefer methods
  over free functions for behavior private to a class.
- Google docstrings, full type hints, `@override`, ruff (line length 100, no relative imports); no
  `# noqa` without a documented reason.
- Docstrings: math, shapes, dtypes; LaTeX in raw docstrings (`r"""..."""`); full-path links, e.g.
  `` [`FiberAnglePrior`][bayes_cep.model.prior.FiberAnglePrior] ``.
- Before changing an algorithm: understand the math, preserve semantics, check shapes, indexing and
  conditioning; don't "fix" unusual math without knowing why it is there.

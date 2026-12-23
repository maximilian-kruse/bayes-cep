# Runs and studies

The library in `src/` provides the building blocks. The application layer (`runs/`, the
`bcep-study` command and `scripts/`) is what lets you **run studies** with them: you
describe an experiment, for example a sweep of the prior parameters or a comparison of samplers,
as a base configuration and a sweep, and the application executes it run by run, locally or as a
SLURM job array, stores every result with its configuration and provenance, and summarizes the
finished study. You write the study; the run types, the reference settings and the post-processing
are provided.

Every computation of the application is a **run**: a pure function of one frozen configuration. A
**study** is a fixed list of runs, built from a base configuration and sweeps over some of its
fields. Both come from [pystuds](https://github.com/maximilian-kruse/pystuds), which also writes
the configuration, the provenance (code state, environment) and the logs of every run.

A run is identified by the 8-hex hash of its canonical configuration. Two runs with the same
configuration are the same run. The content of the input files and the state of the code are
recorded in the run directory, but are not part of the identity.

## Run types

The run types are in `runs/run_types/`. They form a pipeline in which each step reads the results
of an earlier one:

```text
preprocessing ──► MAP ──► Laplace ──► MCMC
      ▲             └──► (held-out MAP: cross-validation)
      │
prior mean       moment fit (prior parameters from a fiber field, independent of the pipeline)
```

| Run | Reads | Writes |
| --- | --- | --- |
| `PreprocessingRun` | mesh, basis vectors, a ground truth field, optionally a prior mean | the ground truth, the prior mean, the observed vertices and activation times, the noise variance (`PreprocessedData`) |
| `MapRun` | the preprocessed data | the MAP estimate, the loss and gradient-norm histories (from the initial guess on), the errors against the ground truth (`axial_error.npy` on the simplices, `activation_time_error.npy` per vertex); with a `split`, one fold of the observations is held out and the prediction is scored (`heldout_*` metrics) |
| `LaplaceRun` | a MAP estimate | the dominant eigenpairs of the Gauss-Newton Hessian, the axial posterior mean and standard deviation per simplex and the ground truth on the simplices; the report adds the error of the mean against the standard deviation in 25 bins of equal size |
| `McmcRun` | the preprocessed data, a start (prior mean, MAP estimate, a draw from the approximation) and optionally a Laplace approximation | the chain (a Zarr store) and the chain of the fiber angles on the simplices, the axial posterior mean and standard deviation per simplex, the effective sample size and autocorrelation time per simplex, the chains of the five simplices of the smallest effective sample size (plotted next to those of the configured simplices), violins of the effective sample size and of the error of the posterior mean, the error against the standard deviation in 25 bins of equal size and, with a stored Laplace approximation, the ratio of the posterior standard deviations of the chain and the approximation (map and histogram) |
| `MomentFitRun` | a mesh and an observed fiber field | the loss of a grid of $(\kappa, \tau)$ against the field ({doc}`../method/prior_calibration`) |
| `PriorMeanRun` | the preprocessed inputs | the constant prior mean that fits synthetic observations best (for the angle parametrization only: the doubled-angle vector has no branch seam to place) |

The inference runs share one description of the posterior, `InferenceProblemConfig` (the mesh, the
basis vectors, the preprocessed data, the prior parameters, the eikonal settings, the
interpolation and the parametrization of the fiber field), embedded as `problem` in their configurations. The ground truth in the
preprocessed data is only used for error metrics, never by the inference.

The MCMC run takes the algorithm from the type of its `sampler` settings (`PcnSettings`,
`MalaSettings`, `HmcSettings`) and an optional Gaussian `approximation` of the posterior: `None`
(the prior is the reference), `ComputedLaplaceApproximation` (computed in the run from a MAP
estimate) or `StoredLaplaceApproximation` (the eigenpairs of a finished Laplace run, shared by a
sweep of chains).

The reference values for all of these are the factories in `runs/shared/reference.py`
(`reference_map_config`, `reference_mcmc_config`, ...). The library in `src/` has no defaults for
scientific parameters, so the reference values are in one place only.
The reference parametrization is the doubled-angle vector (`reference_parametrization`: prior mean
length 0.4, smoothing length 0.25), for the inference problem and the moment fit alike; the MAP runs
start at a draw of the prior (`PriorSampleInitialGuess`), because the direction of the vector is
undefined at zero. Only the prior mean run (`PriorMeanRun`) stays with the angle.

## Writing a study

:::{note}
The repository contains **no study modules** yet (there is no `studies/` directory). A study is
written when one is needed. The sketch below is a template, not a file of the repository; the paths
are placeholders.
:::

A study is a Python module that defines `STUDY`, a `pystuds.StudySetup`. It is executed from its
file, not imported. This sketch sweeps $\kappa$ and $\tau$ of MAP runs on the results of one
preprocessing run:

```python
from pathlib import Path

from pystuds import Axis, Product, StudySetup

from runs.run_types.map import MapRun
from runs.shared.project import PROJECT
from runs.shared.reference import reference_inference_problem, reference_map_config

problem = reference_inference_problem(
    mesh_path=Path("data/preprocessed/patient_01/mesh_coarse.vtu"),
    fine_mesh_path=Path("data/preprocessed/patient_01/mesh_fine.vtu"),
    basis_vectors_path=Path("data/preprocessed/patient_01/basis_coarse.npy"),
    data_dir=Path("<study directory of the preprocessing run>/<run id>/results"),
)
STUDY = StudySetup(
    name="map_prior_grid",
    description="MAP estimates over a grid of the prior parameters.",
    run_type=MapRun,
    base=reference_map_config(problem),
    sweep=Product(
        Axis("problem.prior.kappa", [0.1, 0.2, 0.5]),
        Axis("problem.prior.tau", [1.0, 5.0, 10.0]),
    ),
    root=PROJECT.path_relative_to_module(__file__, "results/map_prior_grid"),
)
```

`Axis`, `Zip` and `Product` sweep dotted paths of the configuration. A relative path in a
configuration is relative to the repository root, so run ids do not depend on where the repository
is checked out.

## The command line

`bcep-study` works on a study module:

| Command | Does |
| --- | --- |
| `show` | print an overview of a study module or of a `config.json` |
| `create` | resolve the module and write the study directory |
| `run` | execute the unfinished runs, in this process or as a SLURM job array |
| `status` | print the state of every run |
| `collect` | write `<study>/summary/run_table.csv`: the swept parameters and the metrics of every run |
| `report` | render the plots of finished runs |

```bash
pixi run bcep-study create <study_module.py>
pixi run bcep-study run <study_module.py>
pixi run bcep-study collect <study_module.py>
```

The plots of a run are a separate local step (`report`), so that a cluster run stays headless. From
another directory, use `pixi run --manifest-path <repository> bcep-study ...`.

## Post-processing a study

After `collect`, the scripts in `scripts/` summarize the run table. Run them with
`pixi run python scripts/<name>.py`. They use only the runs in the state `done`.

| Script | Study | Result |
| --- | --- | --- |
| `map_study.py` | MAP runs over $\kappa$, $\tau$ (and initial-guess seeds), optionally a cross-validation study over the whole grid | heatmaps of every metric over the prior parameters (the loss as its reduction from the initial guess; with `--cv-study-dir`, also of the held-out score and RMSE), lines of the median error with its 90th to 99th percentile band over $\tau$, and comparisons of the error distribution and the optimization history; and, for the best prior of each data set (noise model) by the error and by the held-out score (the cross-validation study must cover the whole grid),  |
| `laplace_study.py` | Laplace runs over $\kappa$, $\tau$ (one per prior and data set) | the calibration of the posterior standard deviation against the ground truth: heatmaps of the coverage by one and two standard deviations, of the median standardized error and of the mean standard deviation; calibration curves of the center and corner priors; violins of the standard deviation, for those priors and for the center prior across the noise models; the standardized error on the mesh for the center prior ({doc}`../method/prior_calibration` for the priors, `bayes_cep.statistics.posterior_calibration` for the definitions) |
| `prior_selection_study.py` | MAP runs over a grid of $(\kappa, \tau)$ for one ground truth, optionally with a Laplace study and a cross-validation study | the best pair by the skill of the MAP estimate (needs the truth), by the Laplace evidence and by the held-out score, and how well the last two agree with the first |
| `mcmc_study.py` | MCMC runs over step widths and seeds | a step-width comparison; and, for chains that differ by seed only, the pooled posterior with R-hat and, with `--samples`, a credible interval |
| `moment_fit_study.py` | moment fits of several patients | the best pairs, an out-of-sample table and the pooled estimate |

The studies they read must sweep `problem.data_dir` (over the results directories of the
preprocessing runs), `problem.prior.kappa` and `problem.prior.tau`. The selection script writes all
its files into the summary directory of the MAP study. The scripts of a study that ran on a
cluster accept `--data-root` to find the preprocessing runs on this machine.

## Planned workflows

None of these exists as a study module yet; they describe how the run types and scripts are meant
to be combined.

**Choose the prior parameters without the ground truth.** A preprocessing run, then a MAP study
over a grid of $(\kappa, \tau)$, a Laplace study of its MAP estimates (for the evidence) and a
cross-validation study (held-out MAP runs over the folds); finally `prior_selection_study.py`.
See {doc}`../method/prior_calibration`.

**Compare MCMC samplers.** A Laplace run at a MAP estimate, then an MCMC study over the algorithm
and step width, with a stored approximation and several seeds; `mcmc_study.py` compares the
effective sample size per second and pools the chains of equal settings.

**Estimate the prior from patient fibers.** One `MomentFitRun` per patient in a study, then
`moment_fit_study.py` to pool the loss surfaces.

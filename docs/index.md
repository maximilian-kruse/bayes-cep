# bayes-cep

**Non-parametric Bayesian inference of myocardial fiber orientations from electrical activation data**

bayes-cep infers the fiber orientation of the heart, one angle per vertex of a surface mesh, from
sparse and noisy activation times. The forward model is the eikonal equation, solved and
differentiated by [eikonax](https://github.com/maximilian-kruse/eikonax); the prior is a Gaussian
random field defined by a stochastic PDE and the inference toolbox is
[ls-bayesian](https://github.com/maximilian-kruse/ls-bayesian). The result is a posterior over the
fiber field, approximated by a MAP estimate, a low-rank Laplace approximation or MCMC samples. The
experiments are run as reproducible *runs* and *studies* with
[pystuds](https://github.com/maximilian-kruse/pystuds).

Fields are transferred between patients through universal atrial coordinates
([uac-py](https://github.com/maximilian-kruse/uac-py)), which the data preprocessing and UAC transfer
notebooks use.

:::{note}
**Requirements.** Python 3.14 or newer. The environments are managed by [pixi](https://pixi.sh)
because dolfinx is only available from conda-forge. The sibling packages `ls-bayesian`, `eikonax`,
`pystuds` and `uac-py` are expected next to this repository and are installed as editable path
dependencies.
:::

## Running studies

The application layer (`runs/`, the `bcep-study` command, `scripts/postprocess/`) lets you run
studies: you describe an experiment, for example a sweep of the prior parameters or a comparison of
samplers, as a base configuration plus a sweep. The application executes it run by run, locally or
as a SLURM job array, stores every result with its configuration and provenance, and summarizes the
finished study. The run types, the reference settings and the post-processing are provided; the
study modules are written per experiment ({doc}`guide/runs-and-studies`).

## What is in the repository

| Part | Contents | Documented in |
| --- | --- | --- |
| `src/bayes_cep/` | The library: mesh handling, the model, MAP, Laplace and MCMC builders, statistics, prior calibration, preprocessing, plotting | {doc}`API reference <api/index>`, {doc}`method <method/model>` |
| `runs/` | The application: one run type per step of the pipeline, the reference settings and the study command line | {doc}`guide/runs-and-studies` |
| `scripts/postprocess/` | Summaries and plots of finished studies | {doc}`guide/runs-and-studies` |
| `notebooks/` | Demonstrations of the pieces; they save nothing | {doc}`notebooks` |
| `data/` | Raw and preprocessed patient meshes and fiber fields | {doc}`guide/data` |
| `tests/` | A slim suite of the own mathematics and the wiring | `CLAUDE.md` |

## Pages

::::{grid} 1 1 2 2
:gutter: 3

:::{grid-item-card} {octicon}`rocket;1.4em;card-icon` Runs and studies
:link: guide/runs-and-studies
:link-type: doc
:class-card: bayescep-card

The run types, the study command line and the post-processing of a study.
:::

:::{grid-item-card} {octicon}`database;1.4em;card-icon` Data
:link: guide/data
:link-type: doc
:class-card: bayescep-card

The patient meshes, fiber fields and the files a preprocessing run writes.
:::

:::{grid-item-card} {octicon}`graph;1.4em;card-icon` The model
:link: method/model
:link-type: doc
:class-card: bayescep-card

Forward map, prior, likelihood and the three ways to approximate the posterior.
:::

:::{grid-item-card} {octicon}`versions;1.4em;card-icon` Choosing the prior
:link: method/prior_calibration
:link-type: doc
:class-card: bayescep-card

Moment fit, Laplace evidence and cross-validation for the prior parameters.
:::

:::{grid-item-card} {octicon}`alert;1.4em;card-icon` Conventions
:link: method/conventions
:link-type: doc
:class-card: bayescep-card

Axial angles, vertex and simplex fields, precision and the pacing site.
:::

:::{grid-item-card} {octicon}`book;1.4em;card-icon` API reference
:link: api/index
:link-type: doc
:class-card: bayescep-card

One page per subpackage of the library.
:::

::::

## Installation

```bash
git clone git@github.com:maximilian-kruse/bayes-cep.git
cd bayes-cep
pixi install
```

| Environment | Contents |
| --- | --- |
| `default` | The runtime: NumPy, SciPy, JAX, dolfinx, pyvista and the sibling packages |
| `dev` | `default` + Ruff, pre-commit and Jupyter |
| `test` | `dev` + pytest |
| `docs` | `default` + Sphinx and its extensions |
| `gpu` | `default` with the CUDA build of jaxlib, for the GPU nodes of a cluster |

## Development

| Task | Command |
| --- | --- |
| Tests | `pixi run -e test pytest` |
| Lint | `pixi run -e dev ruff check src runs scripts tests notebooks` |
| Format | `pixi run -e dev ruff format src runs scripts tests notebooks` |
| Build the documentation | `pixi run -e docs docs` |
| Serve the documentation locally | `pixi run -e docs docs-serve` |

```{toctree}
:hidden:
:caption: Guide

guide/runs-and-studies
guide/data
```

```{toctree}
:hidden:
:caption: Method

method/model
method/prior_calibration
method/conventions
```

```{toctree}
:hidden:
:caption: Reference

notebooks
api/index
```

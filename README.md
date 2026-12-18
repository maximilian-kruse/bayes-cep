![CI](https://img.shields.io/github/actions/workflow/status/maximilian-kruse/bayes-cep/ci.yaml?label=CI)
![Docs](https://img.shields.io/github/actions/workflow/status/maximilian-kruse/bayes-cep/docs.yaml?label=Docs)
![Python Version](https://img.shields.io/python/required-version-toml?tomlFilePath=https%3A%2F%2Fraw.githubusercontent.com%2Fmaximilian-kruse%2Fbayes-cep%2Fmain%2Fpyproject.toml)
![License](https://img.shields.io/github/license/maximilian-kruse/bayes-cep)
![Ruff](https://img.shields.io/endpoint?url=https://raw.githubusercontent.com/astral-sh/ruff/main/assets/badge/v2.json)

# Bayes-CEP

Non-parametric Bayesian inference of myocardial fiber orientations from electrical activation data.

The fiber angle at every vertex of a triangular surface mesh is inferred from sparse, noisy
activation times. The forward model is the eikonal equation ([eikonax](https://github.com/maximilian-kruse/eikonax)),
the prior is a Gaussian random field defined by a stochastic PDE and the inference toolbox is
[ls-bayesian](https://github.com/maximilian-kruse/ls-bayesian). The posterior is approximated by a MAP
estimate, a low-rank Laplace approximation or MCMC (pCN, MALA, HMC). Experiments are reproducible
runs and studies built on [pystuds](https://github.com/maximilian-kruse/pystuds).

Patient fields are transferred between atria through universal atrial coordinates
([uac-py](https://github.com/maximilian-kruse/uac-py)): the `data_preprocessing` and `uac_transfer`
notebooks use it to build the preprocessed patient data and to map fiber fields between patients.

## Studies

Besides the library, the repository is an application layer that lets you run studies: you describe
an experiment (a sweep of the prior parameters, a comparison of samplers, a cross-validation) as a
base configuration plus a sweep, execute it locally or as a SLURM job array, and summarize the
finished runs with the post-processing scripts. The run types, the reference settings and the
scripts are provided; the study modules themselves are written per experiment.

## Installation

Python 3.14 or newer. The environments are managed by [pixi](https://pixi.sh) (dolfinx is only on
conda-forge). The sibling packages `ls-bayesian`, `eikonax`, `pystuds` and `uac-py` must be checked
out next to this repository; they are installed as editable path dependencies.

```bash
git clone git@github.com:maximilian-kruse/bayes-cep.git
cd bayes-cep
pixi install
```

## Usage

Runs and studies are driven by the `bcep-study` command on a study module. The repository has no
study modules yet; they are written when a study is needed (see the guide in the documentation):

```bash
pixi run bcep-study create <study_module.py>
pixi run bcep-study run <study_module.py>
pixi run bcep-study collect <study_module.py>
```

Post-processing scripts for finished studies are in `scripts/postprocess/`, demonstrations of the
library in `notebooks/`.

## Repository layout

| Path | Contents |
| --- | --- |
| `src/bayes_cep/` | The library |
| `runs/` | Run types, reference settings and the study command line |
| `scripts/postprocess/` | Summaries and plots of finished studies |
| `notebooks/` | Demonstrations; they save nothing |
| `data/` | Raw and preprocessed patient data |
| `tests/` | Slim test suite of our own logic and wiring |
| `docs/` | Sphinx documentation |

## Development

```bash
pixi run -e test pytest          # tests
pixi run -e dev ruff check src   # lint (also: ruff format)
pixi run -e docs docs            # build the documentation in docs/_build/html
pixi run -e docs docs-serve      # serve it locally
```

See `CLAUDE.md` for the conventions of the code base.

## License

Released under the [MIT License](LICENSE).

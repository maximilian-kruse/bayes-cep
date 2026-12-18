# Notebooks

The notebooks in `notebooks/` demonstrate the pieces of the library on a small example. They save
nothing; results live in the run directories of the studies. They import only from `bayes_cep`,
never from `runs`, so their parameters are spelled out. This documentation shows the outputs stored
in the notebooks and does not execute them.

```{toctree}
:maxdepth: 1
:caption: Model

notebooks/forward_map
notebooks/prior_exploration
```

```{toctree}
:maxdepth: 1
:caption: Inference

notebooks/map
notebooks/laplace
notebooks/mcmc
notebooks/prior_calibration
```

```{toctree}
:maxdepth: 1
:caption: Data

notebooks/data_preprocessing
notebooks/uac_transfer
notebooks/synthetic_ground_truth
```

# Conventions

These are the places where the code assumes something that is easy to get wrong.

## Axial angles

A fiber has no direction: an angle $\theta$ and $\theta + \pi$ are the same fiber. All statistics
of angles are therefore *axial*: they work on the doubled angle $z = e^{2i\theta}$, which is the same
for both.

- The mean is half the angle of the mean of $z$, in $(-\pi/2, \pi/2]$, and the standard deviation is
  $\tfrac{1}{2}\sqrt{-2\ln R}$ with $R$ the length of the mean of $z$
  ({mod}`bayes_cep.statistics.axial_statistics`).
- Differences are wrapped onto $(-\pi/2, \pi/2]$, so an axial error never exceeds $90^\circ$.
- The autocorrelation and effective sample size of a chain are computed on
  $s = \sin(2(\theta - \mu))$ with $\mu$ the axial mean. $s$ is invariant under $\theta \to \theta +
  \pi$ and close to $2(\theta - \mu)$ for a concentrated posterior
  ({mod}`bayes_cep.mcmc.diagnostics`).
- Smoothing averages $z$, not the angle ({mod}`bayes_cep.preprocessing.axial_smoothing`).

The *prior* and the *posterior* are Gaussians on real-valued angles; only the summaries are axial.

## Vertices and simplices

The parameter is a field on the vertices, the forward model works on the triangles. The
interpolation matrix has shape `(num_simplices, num_vertices)`. Error metrics of an estimate are
computed per simplex; the posterior summaries of the Laplace and MCMC runs are per vertex. Mixing
the two silently is a bug that no shape check catches when the counts are close.

One vertex order is assumed everywhere: that of the pyvista mesh. The conversion to dolfinx
reorders the geometry, but keeps the input index of every vertex
(`geometry.input_global_indices`), and the prior returns its mean and its samples in the pyvista
order ({mod}`bayes_cep.mesh.io`).

## Precision

The eikonal solver and the fiber tensor run in single precision; the posterior, the optimizers and
the samplers run in double. A finite-difference check of a gradient therefore needs a step well above
the single-precision resolution (the tests use $10^{-2}$), and a cost or gradient is accurate only to
about seven digits.

## The pacing site

The pacing vertex is defined on the *fine* mesh (a physiological choice) and mapped to the nearest
vertex of the *coarse* mesh the inference runs on
(`runs.shared.reference.find_initial_site_on_coarse_mesh`). The fine meshes are in micrometers and
the coarse meshes in millimeters, so the position of the site is scaled by $10^{-3}$ before the
search. The preprocessing run and the inference
runs must use the same site, which the shared reference settings guarantee.

## Noise

The noise variance is written by the preprocessing run together with the observations, and the
inference reads it from there, so that the data and the likelihood cannot disagree.

## Conventions of the code

Settings in `src/` have no defaults for scientific parameters; the reference values are in
`runs/shared/reference.py`. Result, plot and log file names are defined once per run and reused.
The plotting layer takes arrays and paths, never configurations.

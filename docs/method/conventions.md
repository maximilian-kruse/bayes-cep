# Conventions

These are the places where the code assumes something that is easy to get wrong.

## Axial angles

A fiber has no direction: an angle $\alpha$ and $\alpha + \pi$ are the same fiber. All statistics
of angles are therefore *axial*: they work on the doubled angle $z = e^{2i\alpha}$, which is the same
for both.

- The mean is half the angle of the mean of $z$, in $(-\pi/2, \pi/2]$, and the standard deviation is
  $\tfrac{1}{2}\sqrt{-2\ln R}$ with $R$ the length of the mean of $z$
  ({mod}`bayes_cep.statistics.axial_statistics`).
- Differences are wrapped onto $(-\pi/2, \pi/2]$, so an axial error never exceeds $90^\circ$.
- The effective sample size, autocorrelation and R-hat of a chain are computed on
  $s = \sin(2(\alpha - \mu))$ and $c = \cos(2(\alpha - \mu))$ with $\mu$ the axial mean. Both are
  invariant under $\alpha \to \alpha + \pi$; $s$ is close to $2(\alpha - \mu)$ for a concentrated
  posterior but not one-to-one, which the pair is. Reported is the worse of the two
  ({mod}`bayes_cep.mcmc.diagnostics`).
- Smoothing of a fiber field averages the tensor $f \otimes f$ of the fiber vectors, not the angle,
  and needs no basis ({mod}`bayes_cep.preprocessing.axial_smoothing`).

The *prior* is a Gaussian on the parameter of the fiber field (the real-valued angle, or the
components of the doubled-angle vector, see {doc}`model`); only the summaries are axial, computed on
the fiber angles read from the parameter.

## Vertices and simplices

The parameter is a field on the vertices, the forward model works on the triangles. The
interpolation matrix has shape `(num_simplices, num_vertices)`. Everything that
is compared with the ground truth lives on the simplices: the error metrics of an estimate, the
posterior summaries (axial mean and standard deviation), the calibration and the diagnostics of
the chain. A parameter is interpolated to the simplices first and read as angles there
(`compute_simplex_fiber_angles`), so for the doubled-angle vector the angle of a simplex is that of
the interpolated vector; the ground truth is read the same way. There is no distinction between
observed and unobserved vertices in any metric. Only the activation-time errors are per vertex,
because the arrival times are. Mixing the two resolutions silently is a bug that no shape check
catches when the counts are close.

One vertex order is assumed everywhere: that of the pyvista mesh. The conversion to dolfinx
reorders the geometry, but keeps the input index of every vertex
(`geometry.input_global_indices`), and the prior returns its mean and its samples in the pyvista
order ({mod}`bayes_cep.mesh.io`).

## Precision

The eikonal solver and the fiber tensor run in single precision; the posterior, the optimizers and
the samplers run in double. A finite-difference check of a gradient therefore needs a step well above
the single-precision resolution (the tests use $10^{-2}$), and a cost or gradient is accurate only to
about seven digits.

## The pacing sites

The pacing vertices are defined on the *fine* mesh (a physiological choice) and mapped to the
nearest vertices of the *coarse* mesh the inference runs on
(`runs.shared.reference.find_initial_sites_on_coarse_mesh`). There are three reference sites
(Bachmann's bundle, coronary sinus, low septum); a run uses the first `num_sites` of them, one by
default. The fine meshes are in micrometers and
the coarse meshes in millimeters, so the position of a site is scaled by $10^{-3}$ before the
search. The preprocessing run and the inference
runs must use the same sites: the preprocessed data records them, and building the posterior fails
if they differ. A study that sweeps the data over different sites has to sweep
`problem.eikonal.initial_site_inds` with it.

## Noise

The noise variance is written by the preprocessing run together with the observations, and the
inference reads it from there, so that the data and the likelihood cannot disagree.

## Conventions of the code

Settings in `src/` have no defaults for scientific parameters; the reference values are in
`runs/shared/reference.py`. Result, plot and log file names are defined once per run and reused.
The plotting layer takes arrays and paths, never configurations.

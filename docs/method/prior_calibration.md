# Choosing the prior parameters

The prior has two parameters, $\kappa$ and $\tau$, that the data constrain weakly, and the result
depends on them. Three ways to choose them are implemented in
[`bayes_cep.prior_calibration`](../api/prior_calibration); they answer different questions.

## From a fiber field: the moment fit

When a fiber field of a patient is available, $(\kappa, \tau)$ can be fitted to it without any
activation data ({mod}`bayes_cep.prior_calibration.moment_fit`). The angle is only known modulo
$\pi$ and the branch of the prior samples is not fixed, so the likelihood of the field cannot be
formed. Instead, statistics that do not change under $\alpha \to \alpha + \pi$ are compared:

- the correlation of the doubled angle $e^{2i\alpha}$ between pairs of triangles whose centroid
  distance falls in a bin, and
- the concentration $R = |\operatorname{mean} e^{2i\alpha}|$.

For every pair on a grid, samples of the prior on the same mesh give simulated statistics, and the
loss is the squared distance to the observed ones. A `MomentFitRun` does this for one patient; a
study over the patients and `moment_fit_study.py` pool the loss surfaces into one estimate.

The *prior mean* is a separate choice: zero, or a constant angle that fits synthetic observations
best (`PriorMeanRun`; this calibration is for the angle parametrization only, because only a
real-valued angle has a branch seam to place; for the doubled-angle vector the prior mean is set by
its `mean_length`), written to a file that the preprocessing run reads. It is never derived from
the ground truth.

## From the activation data: Laplace evidence

Without a fiber field, the data rank the pairs by their evidence. The Laplace approximation at the
MAP estimate gives, up to a constant that does not depend on the prior parameters,

$$
\log p(y \mid \kappa, \tau) \approx -J(\alpha_{\text{MAP}}) + \tfrac{1}{2}\left(\log\det\Gamma - \log\det\Gamma_0\right),
$$

with $J$ the final loss of the MAP run and the second term the log-determinant ratio of the Laplace
run ({mod}`bayes_cep.prior_calibration.selection`). It is only as good as the Gauss-Newton
curvature, only if the Laplace rank reaches the number of observations, and only at a stationary
point. The runs of a grid of $(\kappa, \tau)$ with their Laplace runs give the evidence per pair.

## From the activation data: cross-validation

A held-out score needs no approximation of the posterior. The observations are partitioned into
folds ({mod}`bayes_cep.prior_calibration.cross_validation`); a MAP run on all folds but one
predicts the held-out activation times, and the score is the mean negative log predictive density
of the residuals under the observation noise. The posterior uncertainty of the prediction is not
included, so the score is a lower bound of a fully Bayesian one. All runs with the same seed split
the data the same way, and a study sweeps the fold index.

## Checking a choice

With a synthetic ground truth, the truth gives an independent judge: the *skill score* of a MAP
estimate (how much of the error of a random orientation it removes: one minus its mean axial error
over the 45 degrees of a uniformly random fiber, a baseline that does not depend on the prior mean
or the parametrization). `prior_selection_study.py` compares,
for one ground truth, the pair of highest skill with the pair of highest evidence and the pair of
highest cross-validation score, and reports the skill lost by following each score (the *regret*)
and the rank correlation over the grid. A score that picks well on synthetic data is the argument
for using it on real data, where there is no truth.

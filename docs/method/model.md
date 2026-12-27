# The model

## Parameter and forward map

The unknown is a fiber parameter $m$: $K$ real values at each of the $N$ vertices of a triangular
surface mesh, stacked by component, so $m \in \mathbb{R}^{KN}$. What the parameter is, an angle
($K = 1$) or a vector ($K = 2$), is the choice of a *parametrization* of the fiber field (next
section). The fiber direction in a triangle is given relative to a local tangent basis
$(e_1, e_2)$ of the triangle, e.g. $f = \cos\alpha\, e_1 + \sin\alpha\, e_2$ for the angle
$\alpha$. Every component of the vertex field is moved to the triangles by an interpolation matrix
({mod}`bayes_cep.mesh.interpolation`; the strategy is always passed explicitly, the runs use the
nearest-neighbor strategy).

From the fiber the conductivity of each triangle follows
({py:obj}`FiberTensor <bayes_cep.model.fiber_tensor.FiberTensor>`): conduction is fast along the fiber
(velocity $v_\parallel$) and slow across it ($v_\perp$). The arrival (activation) time $t = F(m)$ is the
solution of the anisotropic eikonal equation with this field, started at a pacing vertex. It is
computed by eikonax with a soft minimum/maximum, so that $F$ is differentiable; the gradient of a
loss uses the discrete adjoint of the solver and Jacobian-vector products use the matching forward
solve ({py:obj}`EikonalParameterToSolutionMap <bayes_cep.model.eikonal_map.EikonalParameterToSolutionMap>`).
Hessian-vector products of $F$ are not implemented, because neither the MAP estimate nor the
Gauss-Newton Hessian needs them.

With several pacing sites, the same fiber field is activated once from each, independently: one
eikonal solve per site, the activation-time fields stacked site by site. Every observation is a pair
of site and vertex, and the gradient is the sum of the adjoint gradients of the sites.

## The parametrization of the fiber field

A fiber is a line: the angles $\alpha$ and $\alpha + \pi$ are the same fiber. The unknown can be posed
on the angle itself, or on the doubled-angle vector $\mathbf{u} = (u_1, u_2)$ at every vertex,
$(\cos 2\alpha, \sin 2\alpha)$ for a unit fiber. A
{py:obj}`FiberParametrization <bayes_cep.model.parametrization.FiberParametrization>` is the strategy
that fixes what the parameter vector is. It supplies the tensor field of the forward map, the Gaussian
prior and the readout of an estimate as an angle, and the forward map and the prior of one posterior
are built from the same object, so they cannot belong to different parametrizations. The parameter
vector stacks the components, $[\alpha]$ or $[u_1; u_2]$, with one value per vertex each. The data
(ground truth, prior mean) are fiber angles for every parametrization; the parametrization turns a
prior mean angle field into the mean of its prior.

- {py:obj}`AngleParametrization <bayes_cep.model.parametrization.AngleParametrization>`: one real-valued
  Gaussian field, which selects one branch of the angle.
- {py:obj}`DoubledAngleVectorParametrization <bayes_cep.model.parametrization.DoubledAngleVectorParametrization>`:
  two independent Gaussian fields with the same $\kappa$, $\tau$ (and two seeds derived from the
  seed $s$, so that no two priors share a component), so that no branch is chosen. The forward
  model maps the vector to $\mathbf{c} = \mathbf{u} / \sqrt{|\mathbf{u}|^2 + \varepsilon^2}$
  (the smoothing length $\varepsilon$ is `smoothing_length`), and the fiber projector is affine in
  $\mathbf{c}$,
  $f f^T = \tfrac12 (P + c_1 (e_1 e_1^T - e_2 e_2^T) + c_2 (e_1 e_2^T + e_2 e_1^T))$
  ({py:obj}`DoubledAngleProjectorRule <bayes_cep.model.fiber_tensor.DoubledAngleProjectorRule>`).
  The direction of $\mathbf{u}$ is the fiber angle and its radius $r$ enters only through the
  contrast $|\mathbf{c}| = r / \sqrt{r^2 + \varepsilon^2}$ (0.99 at $r = 7\varepsilon$), so for $\varepsilon$
  small against the standard deviation of the prior there is a fiber of full anisotropy almost
  everywhere (a smoothed projected Gaussian). The sharp normalization $\mathbf{u} / |\mathbf{u}|$
  has the derivative $(I - \hat u \hat u^T) / |\mathbf{u}|$, which is unbounded at the zeros of the
  field, where the angle is undefined; zeros of a smooth two-component field are generic and the
  optimizer stalls at them. The smoothing bounds the derivative by $1 / \varepsilon$. Near a zero the
  medium is isotropic and the data cannot tell the direction; the prior stays Gaussian. A mean fiber angle $\bar\alpha$ becomes the prior mean
  $\ell\,(\cos 2\bar\alpha, \sin 2\bar\alpha)$ with the explicit `mean_length` $\ell \geq 0$; $\ell = 0$ is
  a prior without a preferred orientation. An estimate is read as the angle
  $\tfrac12 \operatorname{atan2}(u_2, u_1)$. The prior is a
  {py:obj}`FiberVectorPrior <bayes_cep.model.prior.FiberVectorPrior>` of the two components.

The inference runs select the parametrization in their `problem` (`InferenceProblemConfig`). The
MAP, Laplace and MCMC runs store the parameter vector (the estimate, the eigenvectors, the chain)
and read it as fiber angles for every summary and error: the axial mean and standard deviation,
the calibration and the diagnostics of the chain are those of the angles, so they are comparable
between parametrizations. The summaries and errors are fields on the simplices: the parameter is
interpolated to the simplices and read as angles there. The MCMC run writes this angle chain next to
the chain of the parameter (`angle_samples.zarr`).

## Likelihood and prior

The data are the arrival times $y_i$ at $n$ observed vertices, with independent Gaussian noise
of variance $\sigma^2$:

$$
y_i = t_{k_i}(m) + \varepsilon_i, \qquad \varepsilon_i \sim \mathcal{N}(0, \sigma^2).
$$

The prior is a Gaussian random field with the covariance of a Bilaplacian stochastic PDE on the
mesh, assembled with finite elements
({py:obj}`FiberAnglePrior <bayes_cep.model.prior.FiberAnglePrior>`, an adapter of the `SPDEPrior` of
ls-bayesian). It has the parameters $\kappa > 0$, which controls the correlation length, and
$\tau > 0$, which controls the marginal variance, and a mean field. The parametrization decides how
many such fields the prior has: one for the angle, two independent ones with the same $\kappa$ and
$\tau$ for the doubled-angle vector. The choice of $\kappa$ and $\tau$ is the subject of
{doc}`prior_calibration`.

The negative log posterior combines the two,
$J(m) = \tfrac{1}{2\sigma^2}\|t_{\text{obs}}(m) - y\|^2 + \tfrac{1}{2}\|m - \bar m\|^2_{\Gamma_0^{-1}}$,
and is assembled by
{py:obj}`build_log_posterior <bayes_cep.model.builder.build_log_posterior>` from the three parts of an
ls-bayesian `LogPosterior`.

## Approximating the posterior

**MAP estimate.** The minimizer of $J$, found by L-BFGS in the Cameron-Martin geometry of the prior
(the inner product $\langle a, b\rangle = a^T \Gamma_0^{-1} b$; the two-loop recursion, the
line search and the cautious-update test are all evaluated in it;
{mod}`bayes_cep.optimization.strategies`). The line search is Armijo backtracking or
strong Wolfe, and the update is cautious. The initial guess is the prior mean, a scaled prior
draw or a stored field. The reference settings
stop on a loss plateau (the loss decreases by less than 0.5 over 25 iterations) or at the iteration
cap, without a tolerance on the gradient norm.

**Laplace approximation.** At the MAP estimate the posterior is approximated by a Gaussian
$\mathcal{N}(m_{\text{MAP}}, \Gamma)$ with $\Gamma^{-1} = \Gamma_0^{-1} + H$, with $H$ the
Gauss-Newton Hessian of the data misfit. The dominant eigenpairs of $H v = \lambda \Gamma_0^{-1} v$
give a low-rank form of $\Gamma$
({mod}`bayes_cep.laplace.builder`). The misfit Hessian has at most one nonzero eigenvalue per
observation, so the rank must reach the number of observations; otherwise the log-determinant
ratio of the approximation is truncated.

**MCMC.** pCN, MALA and HMC on the function space
({mod}`bayes_cep.mcmc.builder`; the algorithm is the type of the settings). The posterior is far
from Gaussian, so the Laplace approximation is a proposal (pCN) or a preconditioner (MALA, HMC),
not a replacement, and the step widths of the preconditioned samplers must be small. The
diagnostics (effective sample size, autocorrelation, R-hat) are computed on the sine and the cosine of
the doubled deviation of the axial angle from its mean, and the worse of the two is reported ({doc}`conventions`).

## Data generation

For synthetic experiments the observations come from the same model: the ground truth is solved
forward on the mesh, $n$ vertices are drawn uniformly without replacement and noise is added
({mod}`bayes_cep.preprocessing.synthetic_observations`). If the inference uses the same mesh and
solver settings, the data contain no model error (an "inverse crime"), so the errors of the
estimate come from the noise and the sparsity only.

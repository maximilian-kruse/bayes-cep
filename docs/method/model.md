# The model

## Parameter and forward map

The unknown is a fiber angle $\alpha_i \in \mathbb{R}$ at each of the $N$ vertices of a triangular
surface mesh. The angle is measured against a local tangent basis $(e_1, e_2)$ of every triangle,
so that the fiber direction in a triangle is $f = \cos\alpha\, e_1 + \sin\alpha\, e_2$. The vertex
field is moved to the triangles by an interpolation matrix
({mod}`bayes_cep.mesh.interpolation`; the strategy is always passed explicitly, the runs use the
nearest-neighbor strategy).

From the fiber the conductivity of each triangle follows
({py:obj}`FiberTensor <bayes_cep.model.fiber_tensor.FiberTensor>`): conduction is fast along the fiber
(velocity $v_\parallel$) and slow across it ($v_\perp$). The arrival (activation) time $t = F(\alpha)$ is the
solution of the anisotropic eikonal equation with this field, started at one pacing vertex. It is
computed by eikonax with a soft minimum/maximum, so that $F$ is differentiable; the gradient of a
loss uses the discrete adjoint of the solver and Jacobian-vector products use the matching forward
solve ({py:obj}`EikonalParameterToSolutionMap <bayes_cep.model.eikonal_map.EikonalParameterToSolutionMap>`).
Hessian-vector products of $F$ are not implemented, because neither the MAP estimate nor the
Gauss-Newton Hessian needs them.

## Likelihood and prior

The data are the arrival times $y_i$ at $n$ observed vertices, with independent Gaussian noise
of variance $\sigma^2$:

$$
y_i = t_{k_i}(\alpha) + \varepsilon_i, \qquad \varepsilon_i \sim \mathcal{N}(0, \sigma^2).
$$

The prior is a Gaussian random field with the covariance of a Bilaplacian stochastic PDE on the
mesh, assembled with finite elements
({py:obj}`FiberAnglePrior <bayes_cep.model.prior.FiberAnglePrior>`, an adapter of the `SPDEPrior` of
ls-bayesian). It has the parameters $\kappa > 0$, which controls the correlation length, and
$\tau > 0$, which controls the marginal variance, and a mean field. The choice of $\kappa$ and
$\tau$ is the subject of {doc}`prior_calibration`.

The negative log posterior combines the two,
$J(\alpha) = \tfrac{1}{2\sigma^2}\|t_{\text{obs}}(\alpha) - y\|^2 + \tfrac{1}{2}\|\alpha - \bar\alpha\|^2_{\Gamma_0^{-1}}$,
and is assembled by
{py:obj}`build_log_posterior <bayes_cep.model.builder.build_log_posterior>` from the three parts of an
ls-bayesian `LogPosterior`.

## Approximating the posterior

**MAP estimate.** The minimizer of $J$, found by L-BFGS in the Cameron-Martin geometry of the prior
(the inner product $\langle a, b\rangle = a^T \Gamma_0^{-1} b$; the two-loop recursion, the
line search and the cautious-update test are all evaluated in it;
{mod}`bayes_cep.optimization.strategies`). The line search is Armijo backtracking or
strong Wolfe, and the update is cautious. The initial guess is the prior mean, a scaled prior
draw or a stored field.

**Laplace approximation.** At the MAP estimate the posterior is approximated by a Gaussian
$\mathcal{N}(\alpha_{\text{MAP}}, \Gamma)$ with $\Gamma^{-1} = \Gamma_0^{-1} + H$, with $H$ the
Gauss-Newton Hessian of the data misfit. The dominant eigenpairs of $H v = \lambda \Gamma_0^{-1} v$
give a low-rank form of $\Gamma$
({mod}`bayes_cep.laplace.builder`). The misfit Hessian has at most one nonzero eigenvalue per
observation, so the rank must reach the number of observations; otherwise the log-determinant
ratio of the approximation is truncated.

**MCMC.** pCN, MALA and HMC on the function space
({mod}`bayes_cep.mcmc.builder`; the algorithm is the type of the settings). The posterior is far
from Gaussian, so the Laplace approximation is a proposal (pCN) or a preconditioner (MALA, HMC),
not a replacement, and the step widths of the preconditioned samplers must be small. The
diagnostics (effective sample size, autocorrelation, R-hat) are computed on the sine deviation of
the axial angle ({doc}`conventions`).

## Data generation

For synthetic experiments the observations come from the same model: the ground truth is solved
forward on the mesh, $n$ vertices are drawn uniformly without replacement and noise is added
({mod}`bayes_cep.preprocessing.synthetic_observations`). If the inference uses the same mesh and
solver settings, the data contain no model error (an "inverse crime"), so the errors of the
estimate come from the noise and the sparsity only.

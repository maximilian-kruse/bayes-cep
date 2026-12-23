r"""Axis labels, legend entries and titles in the notation of the documentation.

A quantity that has a symbol is labeled by that symbol, in matplotlib's math text, and not by a
name: the prior parameters $\kappa$ and $\tau$, the noise variance $\sigma^2$, the number of
observations $n$, the fiber angle $\alpha$ (with its MAP estimate $\alpha_\text{MAP}$ and the prior
mean $\bar\alpha$), the arrival (activation) time $t$ and the negative log posterior $J$. A quantity
without a symbol keeps its name. All symbols are defined here and nowhere else, so that a change of
the notation is a change in this module.

Constants:
    KAPPA, TAU: The prior parameters.
    ITERATION: The iteration counter of an optimizer.
    LOSS: The loss (negative log posterior) of a parameter.
    LOSS_AT_ITERATE, GRADIENT_NORM_AT_ITERATE: The loss and the Cameron-Martin norm of its gradient
        at the iterate of the optimizer.
    LOSS_REDUCTION: The reduction of the loss from the initial guess to the end of an optimization.
    MAP_ESTIMATE: The MAP estimate.
    ABSOLUTE_AXIAL_ERROR: The absolute axial error in degrees.
    STANDARDIZED_ABSOLUTE_ERROR, AXIAL_STANDARD_DEVIATION: The absolute axial error in units of the
        posterior standard deviation $s$, and that standard deviation in degrees.
    STANDARD_DEVIATION_RATIO: The standard deviation of a chain over that of the Laplace
        approximation.
    ACTIVATION_TIME_ERROR: The activation time of a parameter minus that of the ground truth.
    EIGENVALUE, INDEX: An eigenvalue and the index of it.
    CONSTANT_PRIOR_MEAN: A prior mean that is the same angle at every vertex, in degrees.
    MEAN_LENGTH: The length of a constant prior mean of the doubled-angle vector.
    SQUARED_MISFIT: The squared misfit of the observations.

Functions:
    format_prior: The pair of prior parameters, e.g. $\kappa = 0.1, \tau = 5$.
    format_observations: The observations of a noise model, e.g. $n = 1000, \sigma^2 = 10^{-3}$.
"""

import math

KAPPA = r"$\kappa$"
TAU = r"$\tau$"
ITERATION = r"Iteration $k$"
LOSS = r"$J$"
LOSS_AT_ITERATE = r"$J(\alpha_k)$"
GRADIENT_NORM_AT_ITERATE = r"$\|g(\alpha_k)\|_{\mathrm{CM}}$"
LOSS_REDUCTION = r"$1 - J_{\mathrm{final}} / J_{\mathrm{initial}}$"
MAP_ESTIMATE = r"$\alpha_{\mathrm{MAP}}$"
ABSOLUTE_AXIAL_ERROR = r"$|\Delta\alpha|$ [deg]"
ACTIVATION_TIME_ERROR = r"$t - t_{\mathrm{true}}$"
EIGENVALUE = r"$\lambda$"
INDEX = r"$i$"
CONSTANT_PRIOR_MEAN = r"$\bar{\alpha}$ [deg]"
MEAN_LENGTH = r"$\ell$"
# `\vert`, not `|`: the text of a mesh panel is rendered by VTK, which fails on a bare bar
STANDARDIZED_ABSOLUTE_ERROR = r"$\vert\Delta\alpha\vert / s$"
AXIAL_STANDARD_DEVIATION = r"$s$ [deg]"
STANDARD_DEVIATION_RATIO = r"$s_\mathrm{MCMC} / s_\mathrm{Laplace}$"
SQUARED_MISFIT = r"$\|t_{\mathrm{obs}}(\alpha) - y\|^2$"


def _format_scientific(value: float) -> str:
    r"""A number in math text: `10^{-3}` for a power of ten, else `2.5 \times 10^{-3}`."""
    if value == 0.0:
        return "0"
    exponent = math.floor(math.log10(abs(value)))
    mantissa = value / 10.0**exponent
    if math.isclose(mantissa, 1.0, rel_tol=1e-9):
        return f"10^{{{exponent}}}"
    return rf"{mantissa:g} \times 10^{{{exponent}}}"


def format_prior(kappa: float, tau: float) -> str:
    r"""The pair of prior parameters as math text, e.g. `$\kappa = 0.1,\ \tau = 5$`.

    Args:
        kappa (float): The parameter $\kappa$.
        tau (float): The parameter $\tau$.

    Returns:
        str: The text.
    """
    return rf"$\kappa = {kappa:g},\ \tau = {tau:g}$"


def format_observations(num_observations: int, noise_variance: float) -> str:
    r"""The observations of a noise model as math text, e.g. `$n = 1000,\ \sigma^2 = 10^{-3}$`.

    Args:
        num_observations (int): The number of observations $n$.
        noise_variance (float): The variance $\sigma^2$ of the noise.

    Returns:
        str: The text.
    """
    return rf"$n = {num_observations},\ \sigma^2 = {_format_scientific(noise_variance)}$"

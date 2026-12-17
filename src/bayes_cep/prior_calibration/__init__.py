r"""Calibration of the prior: the parameters $\kappa$, $\tau$ and the mean.

Modules:
    moment_fit: Fit of the parameters to an observed fiber-angle field by simulated moments.
    selection: Selection of the parameters from the MAP and Laplace runs of a grid, by the Laplace
        evidence.
    cross_validation: Held-out observations and their score, a selection without the ground truth.
    prior_mean: Choice of the prior mean from the observations alone.
    correlation_length: Correlation length of a fiber-angle field estimated from samples, to be
        compared with the one the parameters imply.
"""

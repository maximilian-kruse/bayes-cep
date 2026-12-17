r"""MAP estimation by L-BFGS in the prior's Cameron-Martin space.

`CMLBFGSStrategy` builds the optimizer together with the `OptimizationModel` it requires as one
pair: the two-loop recursion, line search and cautious-update condition are all evaluated in the
Cameron-Martin inner product, which is the geometry of the gradient the model provides. The line
search is selectable between `ArmijoBacktrackingLineSearch` (sufficient decrease only) and
`StrongWolfeLineSearch` (bracketing and zoom, additionally enforcing a curvature condition).

Classes:
    CMLBFGSStrategy: L-BFGS in the prior's Cameron-Martin space, with cautious updating.
"""

from dataclasses import dataclass, field

from ls_bayesian.common.logging import BaseLogger
from ls_bayesian.optimization.algorithms.cm_lbfgs import CMLBFGSOptimizer, CMLBFGSSettings
from ls_bayesian.optimization.components.cautious_update import (
    CautiousUpdateSettings,
    CautiousUpdateStrategy,
)
from ls_bayesian.optimization.components.globalization.line_search import (
    ArmijoBacktrackingLineSearch,
    ArmijoBacktrackingLineSearchSettings,
    LineSearchGlobalization,
    StrongWolfeLineSearch,
    StrongWolfeLineSearchSettings,
)
from ls_bayesian.optimization.components.seed_scaling import (
    BarzilaiBorweinSeedScaling,
    BarzilaiBorweinSeedScalingSettings,
)
from ls_bayesian.posterior.posterior import LogPosterior

from bayes_cep.optimization.model import CameronMartinPosteriorModel

# Barzilai-Borwein seed-scaling defaults. `ls_bayesian`'s defaults (clamp `[1e-2, 1e2]`, fallback
# `1.0`) assume a Hessian of order one in the Cameron-Martin metric, i.e. a prior-dominated problem.
# Here the data (many observations, tiny noise variance, broad prior) dominate and the scaling
# wants values of about `1e-7`. Clamping it to `1e-2` costs about a dozen backtracking forward
# solves per iteration, and the neutral fallback `1.0` for the very first iteration (no correction
# pair yet to estimate the scale from) costs about 20 more.
SEED_SCALING_GAMMA_MIN = 1e-10
SEED_SCALING_FALLBACK_VALUE = 1e-6


# ==================================================================================================
@dataclass(frozen=True)
class CMLBFGSStrategy:
    """L-BFGS in the prior's Cameron-Martin space, with a line search and cautious updating
    (Li & Fukushima, 2001).

    Pairs `CMLBFGSOptimizer` with `CameronMartinPosteriorModel`.

    Attributes:
        lbfgs_settings (CMLBFGSSettings): Memory size, iteration cap, gradient-norm tolerance.
        line_search_settings (ArmijoBacktrackingLineSearchSettings |
            StrongWolfeLineSearchSettings): Line-search settings; Armijo backtracking (default,
            sufficient decrease only) or strong-Wolfe (bracketing and zoom, also enforces a
            curvature condition).
        cautious_update_settings (CautiousUpdateSettings): Cautious correction-pair acceptance
            settings.
        seed_scaling_settings (BarzilaiBorweinSeedScalingSettings): Barzilai-Borwein-style
            seed-scaling clamp bounds (`gamma_min`/`gamma_max`) and first-iteration
            `fallback_value`. Defaults to `gamma_min=1e-10` and `fallback_value=1e-6` (see
            `SEED_SCALING_GAMMA_MIN`/`SEED_SCALING_FALLBACK_VALUE`) and the library's
            `gamma_max`.
    """

    lbfgs_settings: CMLBFGSSettings = field(default_factory=CMLBFGSSettings)
    line_search_settings: ArmijoBacktrackingLineSearchSettings | StrongWolfeLineSearchSettings = (
        field(default_factory=ArmijoBacktrackingLineSearchSettings)
    )
    cautious_update_settings: CautiousUpdateSettings = field(default_factory=CautiousUpdateSettings)
    seed_scaling_settings: BarzilaiBorweinSeedScalingSettings = field(
        default_factory=lambda: BarzilaiBorweinSeedScalingSettings(
            gamma_min=SEED_SCALING_GAMMA_MIN, fallback_value=SEED_SCALING_FALLBACK_VALUE
        )
    )

    # ----------------------------------------------------------------------------------------------
    def build(
        self,
        log_posterior: LogPosterior,
        logger: BaseLogger | None = None,
    ) -> tuple[CameronMartinPosteriorModel, CMLBFGSOptimizer]:
        """Build the Cameron-Martin model, the line search, the cautious-update strategy, the
        seed-scaling strategy and the optimizer, sharing the same logger across all of them.

        Args:
            log_posterior (LogPosterior): Negative log-posterior to minimize.
            logger (BaseLogger | None, optional): Logger for iteration-by-iteration progress
                reports. Defaults to `None`.

        Returns:
            tuple[CameronMartinPosteriorModel, CMLBFGSOptimizer]: The model and optimizer, in the
                same geometry.
        """
        model = CameronMartinPosteriorModel(log_posterior)
        line_search: ArmijoBacktrackingLineSearch | StrongWolfeLineSearch
        match self.line_search_settings:
            case StrongWolfeLineSearchSettings():
                line_search = StrongWolfeLineSearch(self.line_search_settings, logger=logger)
            case ArmijoBacktrackingLineSearchSettings():
                line_search = ArmijoBacktrackingLineSearch(self.line_search_settings, logger=logger)
        optimizer = CMLBFGSOptimizer(
            self.lbfgs_settings,
            LineSearchGlobalization(line_search),
            CautiousUpdateStrategy(self.cautious_update_settings, logger=logger),
            BarzilaiBorweinSeedScaling(self.seed_scaling_settings, logger=logger),
            logger=logger,
        )
        return model, optimizer

r"""PHMC with a fixed mass that is the Laplace approximation with its metric replaced.

The run is the [`StoredLaplaceMcmcRun`][single_runs.mcmc_stored_laplace.StoredLaplaceMcmcRun] with
`MHMC` and `block_size` 0 (PHMC for a preconditioner that does not depend on the state) whose
preconditioner is a given metric $G$ of the coefficients $c = V^T\Gamma_0^{-1}u$ of the stored
Laplace eigenvectors, e.g. one of the `metrics` of a
[`StiffMassRun`][single_runs.stiff_mass.StiffMassRun], instead of the Laplace metric.

Classes:
    FixedMetricMcmcRunConfig: The stored-Laplace configuration and the metric.
    FixedMetricMcmcRun: The run.
"""

from dataclasses import dataclass, replace
from pathlib import Path
from typing import cast, override

import numpy as np
from ls_bayesian.common.logging import BaseLogger

from bayes_cep.mcmc.builder import MhmcSettings
from bayes_cep.mcmc.local_preconditioner import FixedMetricPreconditioner
from bayes_cep.run.directories import resolve_repository_path
from bayes_cep.run.progress import StepReporter
from single_runs.laplace import LaplaceResults
from single_runs.mcmc import SamplingProblem
from single_runs.mcmc_stored_laplace import StoredLaplaceMcmcRun, StoredLaplaceMcmcRunConfig


# ==================================================================================================
@dataclass(frozen=True)
class FixedMetricMcmcRunConfig(StoredLaplaceMcmcRunConfig):
    """The stored-Laplace configuration, with the metric of the mass.

    Attributes:
        metric_path (Path): `.npy` file with the stacked metrics $G$, shape `(R, K, K)`, of the
            coefficients of the stored eigenvectors (`metrics` of a `StiffMassRun`); a relative
            path is relative to the repository.
        metric_index (int): Which of the stacked metrics.
    """

    metric_path: Path
    metric_index: int

    def __post_init__(self) -> None:
        super().__post_init__()
        if not (isinstance(self.sampler, MhmcSettings) and self.sampler.block_size == 0):
            raise ValueError("A fixed metric needs MhmcSettings with block_size 0 (PHMC).")
        if self.metric_index < 0:
            raise ValueError(f"metric_index must be non-negative, got {self.metric_index}.")


# ==================================================================================================
class FixedMetricMcmcRun(StoredLaplaceMcmcRun):
    """PHMC with the mass of a given metric of the stored Laplace coefficients."""

    config_type = FixedMetricMcmcRunConfig
    name = "mcmc-fixed-metric"

    # ----------------------------------------------------------------------------------------------
    @override
    def input_files(self) -> list[Path]:
        config = cast(FixedMetricMcmcRunConfig, self.config)
        return [*super().input_files(), resolve_repository_path(config.metric_path)]

    # ----------------------------------------------------------------------------------------------
    @override
    def _assemble_sampling_problem(
        self, steps: StepReporter, logger: BaseLogger
    ) -> SamplingProblem:
        config = cast(FixedMetricMcmcRunConfig, self.config)
        problem = super()._assemble_sampling_problem(steps, logger)
        laplace_dir = resolve_repository_path(config.laplace_path)
        eigenvectors = np.load(laplace_dir / LaplaceResults.FILE_NAMES["eigenvectors"])
        with steps.step(f"Fixed metric {config.metric_index} of {config.metric_path}"):
            metrics = np.load(resolve_repository_path(config.metric_path))
            preconditioner = FixedMetricPreconditioner(
                problem.log_posterior.prior, eigenvectors, metrics[config.metric_index]
            )
        return replace(problem, preconditioner=preconditioner)

r"""Builds an MCMC `Sampler` for the fiber-angle posterior.

The algorithm is chosen by `MCMCSettings.algorithm`; samples are always stored in a Zarr store.
Every algorithm optionally takes a Gaussian `approximation` of the posterior, e.g. the Laplace
approximation at the MAP estimate: pCN proposes from it, MALA and HMC use its covariance as
preconditioner (mass matrix). Without it they use the prior.

Constants:
    SAMPLE_STORE_NAME: Name of the Zarr store of the chain in the output directory.

Classes:
    MCMCAlgorithmName: Selectable MCMC algorithms.
    ZarrStorageSettings: Settings for the Zarr sample storage.
    MCMCSettings: Settings for `MCMCBuilder`.
    HmcSettings: `MCMCSettings` of the Hamiltonian algorithm, with its trajectory.
    MCMCBuilder: Builds a `Sampler` from a posterior and `MCMCSettings`.
"""

from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path

from ls_bayesian.common.logging import BaseLogger
from ls_bayesian.mcmc import output
from ls_bayesian.mcmc.algorithm import MCMCAlgorithm
from ls_bayesian.mcmc.algorithms.hmc import HMCAlgorithm
from ls_bayesian.mcmc.algorithms.mala import MALAAlgorithm
from ls_bayesian.mcmc.algorithms.pcn import PCNAlgorithm
from ls_bayesian.mcmc.measures import GaussianMeasure, MCMCModel
from ls_bayesian.mcmc.output import MCMCOutput
from ls_bayesian.mcmc.sampler import Sampler
from ls_bayesian.mcmc.storage import ZarrStorage
from ls_bayesian.posterior.posterior import LogPosterior

from bayes_cep.mcmc.measures import LikelihoodTargetMeasure, PriorGaussianMeasure

# Directory name of the Zarr store within the output directory; fixed, so that the files of a run
# do not depend on its settings.
SAMPLE_STORE_NAME = "samples.zarr"


# ==================================================================================================
class MCMCAlgorithmName(Enum):
    """Selectable MCMC algorithms.

    Attributes:
        PCN: Preconditioned Crank-Nicolson sampler (Cotter et al., 2013). Needs only the likelihood
            potential, no gradient. With an approximation (Pinski et al., 2015) it proposes from
            the approximation instead of the prior.
        MALA: Function-space MALA (pCNL, Cotter et al., 2013). One adjoint solve per proposal on
            top of the forward solve. With an approximation it is preconditioned by the covariance
            of the approximation (Beskos et al., 2017).
        HMC: Infinite-dimensional Hamiltonian Monte Carlo (Beskos et al., 2017). The step width is
            the angle of one leapfrog step; the number of steps and the jitter of the angle are in
            `HmcSettings`. One trajectory costs as many gradient evaluations as it has steps. With
            an approximation its covariance is the mass matrix.
    """

    PCN = "pcn"
    MALA = "mala"
    HMC = "hmc"


# ==================================================================================================
@dataclass(frozen=True)
class ZarrStorageSettings:
    """Disk-backed Zarr storage at `<output_dir>/<SAMPLE_STORE_NAME>`, so long chains need not fit
    in memory and survive interruption (up to the last flushed buffer).

    Attributes:
        chunk_size (int): Length of the on-disk chunk along the sample axis.
        buffer_size (int): Number of samples buffered in memory before writing. The default `1`
            writes every sample immediately; larger values trade durability for fewer writes.
        overwrite (bool): Whether to overwrite an existing store. Defaults to `True`, since
            appending to the store of an earlier run would silently mix two chains.
    """

    chunk_size: int = 100
    buffer_size: int = 1
    overwrite: bool = True


# ==================================================================================================
@dataclass(frozen=True)
class MCMCSettings:
    r"""Settings for `MCMCBuilder`.

    There are no defaults for the algorithm and the step width: the reference values are in
    `single_runs.reference`.

    Attributes:
        algorithm (MCMCAlgorithmName): Sampling algorithm.
        step_width (float): Proposal step width $\delta$. Smaller values give higher acceptance
            but slower exploration. Must lie in $(0, 1)$ for pCN, and be positive for MALA
            and HMC, where it is the angle of one leapfrog step.
        tracked_components (tuple[int, ...]): Indices of state components (mesh vertices) whose
            value and running mean are logged next to the running acceptance rate in every logged
            row. Defaults to `()`, i.e. no single component. Each index must be non-negative, and
            `MCMCBuilder.build` additionally requires it to be smaller than the parameter
            dimension.
        storage (ZarrStorageSettings): Sample storage settings.
    """

    algorithm: MCMCAlgorithmName
    step_width: float
    tracked_components: tuple[int, ...] = ()
    storage: ZarrStorageSettings = field(default_factory=ZarrStorageSettings)

    def __post_init__(self) -> None:
        if any(index < 0 for index in self.tracked_components):
            raise ValueError(
                f"tracked_components must be non-negative, got {self.tracked_components}."
            )
        if self.algorithm is MCMCAlgorithmName.PCN:
            if not 0 < self.step_width < 1:
                raise ValueError(f"PCN step_width must be in (0, 1), got {self.step_width}.")
        elif self.step_width <= 0:
            raise ValueError(
                f"{self.algorithm.name} step_width must be positive, got {self.step_width}."
            )


# ==================================================================================================
@dataclass(frozen=True, kw_only=True)
class HmcSettings(MCMCSettings):
    r"""`MCMCSettings` of the Hamiltonian algorithm.

    `step_width` is the angle $\varepsilon$ of one leapfrog step; in the coordinates of the
    preconditioner every direction rotates with the period $2\pi$, so a trajectory of the total
    angle $\varepsilon I \approx \pi/2$ to $\pi$ moves a Gaussian target to an almost independent
    state.

    Attributes:
        num_steps (int): Number of leapfrog steps $I$ of a trajectory, one evaluation of the
            gradient each.
        jitter (float): Relative half width of the uniform distribution of the step angle per
            proposal, in $[0, 1)$, against resonances of the trajectory length with the rotation.
    """

    num_steps: int
    jitter: float

    def __post_init__(self) -> None:
        super().__post_init__()
        if self.algorithm is not MCMCAlgorithmName.HMC:
            raise ValueError(f"HmcSettings are for the algorithm HMC, got {self.algorithm.name}.")


# ==================================================================================================
class MCMCBuilder:
    """Builds a `Sampler` from a posterior and `MCMCSettings`; the prior is `LogPosterior.prior`.

    Attributes:
        outputs (tuple[MCMCOutput, ...]): The standard outputs updated by the sampler: the running
            mean acceptance rate, the mean over all state components and its running mean, and,
            for each tracked component, its value and running mean. Set by `build`, so that the
            final values can be read after the run.

    Methods:
        build: Build the algorithm, storage and outputs, then compose a `Sampler`.
    """

    # ----------------------------------------------------------------------------------------------
    def __init__(
        self,
        settings: MCMCSettings,
        log_posterior: LogPosterior,
        output_dir: Path,
        approximation: GaussianMeasure | None = None,
    ) -> None:
        """Store the settings and the posterior to sample.

        Args:
            settings (MCMCSettings): Algorithm and storage settings; `HmcSettings` for HMC.
            log_posterior (LogPosterior): Posterior to sample, e.g. from `PosteriorBuilder.build`;
                its `prior` is the reference measure.
            output_dir (Path): Directory the sample store is created in.
            approximation (GaussianMeasure | None, optional): Gaussian approximation of the
                posterior, e.g. a `LowRankGaussianMeasure` of the Laplace approximation: the
                proposal of pCN, the preconditioner of MALA and HMC. Defaults to `None`, i.e. the
                prior.

        Raises:
            ValueError: If the algorithm is HMC and `settings` are not `HmcSettings`, or the
                other way round.
        """
        if (settings.algorithm is MCMCAlgorithmName.HMC) != isinstance(settings, HmcSettings):
            raise ValueError(
                f"HMC needs HmcSettings and no other algorithm takes them, got "
                f"{settings.algorithm.name} with {type(settings).__name__}."
            )
        self._settings = settings
        self._log_posterior = log_posterior
        self._output_dir = output_dir
        self._approximation = approximation

    # ----------------------------------------------------------------------------------------------
    def build(self, logger: BaseLogger | None = None) -> Sampler:
        """Build the algorithm, storage and outputs, then compose a `Sampler`.

        Args:
            logger (BaseLogger | None, optional): Logger for the sampler's progress table. Defaults
                to `None`.

        Returns:
            Sampler: The sampler, writing to a `ZarrStorage` below the output directory.

        Raises:
            ValueError: If a tracked component index is not smaller than the parameter dimension.
        """
        parameter_dimension = self._log_posterior.prior.mean_vector.shape[0]
        for index in self._settings.tracked_components:
            if index >= parameter_dimension:
                raise ValueError(
                    f"Tracked component {index} is out of range for a parameter of dimension "
                    f"{parameter_dimension}."
                )
        model = MCMCModel(
            target=LikelihoodTargetMeasure(self._log_posterior),
            reference=PriorGaussianMeasure(self._log_posterior.prior),
        )
        settings = self._settings
        algorithm: MCMCAlgorithm
        if isinstance(settings, HmcSettings):
            algorithm = HMCAlgorithm(
                model,
                settings.step_width,
                settings.num_steps,
                preconditioner=self._approximation,
                jitter=settings.jitter,
            )
        elif settings.algorithm is MCMCAlgorithmName.MALA:
            algorithm = MALAAlgorithm(
                model, settings.step_width, preconditioner=self._approximation
            )
        else:
            algorithm = PCNAlgorithm(model, settings.step_width, proposal=self._approximation)
        storage_settings = settings.storage
        storage = ZarrStorage(
            save_directory=self._output_dir / SAMPLE_STORE_NAME,
            chunk_size=storage_settings.chunk_size,
            buffer_size=storage_settings.buffer_size,
            overwrite=storage_settings.overwrite,
        )
        self.outputs = self._build_outputs()
        return Sampler(algorithm, storage=storage, outputs=self.outputs, logger=logger)

    # ----------------------------------------------------------------------------------------------
    def _build_outputs(self) -> tuple[MCMCOutput, ...]:
        """Build the running acceptance rate, the mean over all state components and its running
        mean, and, per tracked component, its value and running mean."""
        outputs = [
            output.build(output.AcceptanceQoI(), output.RunningMeanStatistic()),
            output.build(output.MeanQoI(), output.IdentityStatistic()),
            output.build(output.MeanQoI(), output.RunningMeanStatistic()),
        ]
        for index in self._settings.tracked_components:
            qoi = output.ComponentQoI(index)
            outputs.append(output.build(qoi, output.IdentityStatistic()))
            outputs.append(output.build(qoi, output.RunningMeanStatistic()))
        return tuple(outputs)

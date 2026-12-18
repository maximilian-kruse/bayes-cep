"""Initial state of a chain taken from a stored chain.

Classes:
    ChainStateInitialGuess: Start at a state of a stored MCMC chain, e.g. the last one.
"""

from dataclasses import dataclass
from pathlib import Path
from typing import override

import numpy as np
from ls_bayesian.mcmc.storage import ZarrStorage
from ls_bayesian.posterior.interfaces import GaussianPrior
from numpy.typing import NDArray

from bayes_cep.optimization.initial_guess import InitialGuessStrategy, check_state_shape


# ==================================================================================================
@dataclass(frozen=True)
class ChainStateInitialGuess(InitialGuessStrategy):
    """Start at a state of a stored MCMC chain, e.g. the last state of a finished run.

    A state of a chain of the same posterior is in its typical set, unlike the MAP estimate or the
    mean of the chain (in the many dimensions of the posterior the potential of a typical state is
    far above those of both), so a chain started there needs little burn-in.

    Attributes:
        chain_path (Path): The Zarr store (`samples.zarr`) of a finished MCMC run.
        index (int): Index of the sample; a negative index counts from the end of the chain, so
            `-1` is the last state.
    """

    chain_path: Path
    index: int

    @override
    def build(self, prior: GaussianPrior) -> NDArray[np.float64]:
        chain = ZarrStorage.open_samples(self.chain_path)
        num_samples = chain.shape[0]
        if not -num_samples <= self.index < num_samples:
            raise ValueError(
                f"The chain in {self.chain_path} has {num_samples} samples, no sample {self.index}."
            )
        state = np.asarray(chain[self.index % num_samples], dtype=np.float64)
        return check_state_shape(state, prior, self.chain_path)

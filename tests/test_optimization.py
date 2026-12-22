"""The optimization wiring: the Cameron-Martin model of a posterior and the initial guesses.

The optimizer is tested in `ls_bayesian`. What is tested here is the geometry `bayes_cep` gives it:
the gradient is the Riesz representer of the posterior gradient in the Cameron-Martin inner
product, and the initial guesses are reproducible states of the shape of the prior. They run once
for each parametrization. The Gauss-Newton products come from the single-precision forward map, so
their symmetry is checked to a relative tolerance of `1e-3`.
"""

from pathlib import Path

import numpy as np
import pytest
import pyvista as pv
from ls_bayesian.mcmc.storage import ZarrStorage
from ls_bayesian.posterior.posterior import LogPosterior

from bayes_cep.mcmc.initial_state import ChainStateInitialGuess
from bayes_cep.model.parametrization import FiberParametrization
from bayes_cep.optimization.initial_guess import (
    FileInitialGuess,
    PriorMeanInitialGuess,
    PriorSampleInitialGuess,
)
from bayes_cep.optimization.model import CameronMartinPosteriorModel
from tests.helpers import draw_smooth_parameter

SINGLE_PRECISION_RELATIVE_TOLERANCE = 1e-3


# ==================================================================================================
def test_the_gradient_of_the_model_represents_the_posterior_gradient_in_the_inner_product(
    log_posterior: LogPosterior,
    parametrization: FiberParametrization,
    square_mesh: pv.UnstructuredGrid,
    rng: np.random.Generator,
) -> None:
    """`(g, v)_CM = dJ(m) v` for every direction `v`: this is what makes it the gradient."""
    parameter = draw_smooth_parameter(parametrization, square_mesh.n_points, rng)
    direction = rng.normal(size=parameter.size)
    model = CameronMartinPosteriorModel(log_posterior)

    representer = model.evaluate_gradient(parameter)

    np.testing.assert_allclose(
        model.evaluate_inner_product(representer, direction),
        direction @ log_posterior.evaluate_gradient(parameter),
        rtol=1e-8,
    )


def test_the_hessian_product_is_symmetric_and_at_least_the_identity(
    log_posterior: LogPosterior,
    parametrization: FiberParametrization,
    square_mesh: pv.UnstructuredGrid,
    rng: np.random.Generator,
) -> None:
    """`C H_GN + I` with a positive semidefinite misfit part: symmetric, and `(v, Hv) >= (v, v)`."""
    parameter = draw_smooth_parameter(parametrization, square_mesh.n_points, rng)
    first, second = rng.normal(size=(2, parameter.size))
    model = CameronMartinPosteriorModel(log_posterior)

    np.testing.assert_allclose(
        model.evaluate_inner_product(
            first, model.evaluate_hessian_vector_product(parameter, second)
        ),
        model.evaluate_inner_product(
            second, model.evaluate_hessian_vector_product(parameter, first)
        ),
        rtol=SINGLE_PRECISION_RELATIVE_TOLERANCE,
    )
    assert model.evaluate_inner_product(
        first, model.evaluate_hessian_vector_product(parameter, first)
    ) >= model.evaluate_inner_product(first, first) * (1 - SINGLE_PRECISION_RELATIVE_TOLERANCE)


# ==================================================================================================
def test_the_prior_mean_guess_is_a_copy_of_the_prior_mean(log_posterior: LogPosterior) -> None:
    guess = PriorMeanInitialGuess().build(log_posterior.prior)

    np.testing.assert_array_equal(guess, log_posterior.prior.mean_vector)
    guess[0] += 1.0
    assert guess[0] != log_posterior.prior.mean_vector[0]


def test_the_prior_sample_guess_is_seeded_and_scaled(log_posterior: LogPosterior) -> None:
    prior = log_posterior.prior

    full = PriorSampleInitialGuess(seed=4).build(prior)
    half = PriorSampleInitialGuess(seed=4, scale=0.5).build(prior)

    np.testing.assert_array_equal(full, PriorSampleInitialGuess(seed=4).build(prior))
    assert not np.allclose(full, PriorSampleInitialGuess(seed=5).build(prior))
    np.testing.assert_allclose(half - prior.mean_vector, 0.5 * (full - prior.mean_vector))


@pytest.mark.parametrize("scale", [0.0, -0.5, 1.5])
def test_the_scale_of_the_prior_sample_guess_is_in_zero_to_one(scale: float) -> None:
    with pytest.raises(ValueError, match="scale"):
        PriorSampleInitialGuess(seed=0, scale=scale)


def test_the_file_guess_reads_a_state_of_the_shape_of_the_prior_mean(
    log_posterior: LogPosterior, tmp_path: Path, rng: np.random.Generator
) -> None:
    state = rng.normal(size=log_posterior.prior.mean_vector.shape)
    np.save(tmp_path / "state.npy", state)
    np.save(tmp_path / "wrong.npy", np.zeros(3))

    np.testing.assert_array_equal(
        FileInitialGuess(tmp_path / "state.npy").build(log_posterior.prior), state
    )
    with pytest.raises(ValueError, match="shape"):
        FileInitialGuess(tmp_path / "wrong.npy").build(log_posterior.prior)


@pytest.mark.parametrize(("index", "row"), [(0, 0), (-1, 2), (1, 1)])
def test_the_chain_guess_takes_the_sample_of_the_index_counted_from_the_end_if_negative(
    log_posterior: LogPosterior, tmp_path: Path, rng: np.random.Generator, index: int, row: int
) -> None:
    samples = rng.normal(size=(3, log_posterior.prior.mean_vector.size))
    storage = ZarrStorage(tmp_path / "samples.zarr", chunk_size=2)
    for sample in samples:
        storage.store(sample)
    storage.flush()

    guess = ChainStateInitialGuess(tmp_path / "samples.zarr", index).build(log_posterior.prior)

    np.testing.assert_array_equal(guess, samples[row])


@pytest.mark.parametrize("index", [3, -4])
def test_the_chain_guess_rejects_an_index_outside_the_chain(
    log_posterior: LogPosterior, tmp_path: Path, index: int
) -> None:
    storage = ZarrStorage(tmp_path / "samples.zarr", chunk_size=2)
    for _ in range(3):
        storage.store(np.zeros(log_posterior.prior.mean_vector.size))
    storage.flush()

    with pytest.raises(ValueError, match="no sample"):
        ChainStateInitialGuess(tmp_path / "samples.zarr", index).build(log_posterior.prior)

from dataclasses import replace

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from buoyestimation.inference import (
    adam,
    build_problem,
    estimate_current,
    lbfgs,
    log_marginal,
    newton,
    reconstruct,
    sample,
    state_space,
)
from buoyestimation.model import (
    Sponge,
    band_modes,
    build_dynamics,
    elevation_rows,
    fourier_current,
    sponge_profile,
    stochastic_sponge,
)
from buoyestimation.prior import Band, WaveSpectrum
from buoyestimation.wacuba import Grid

SPECTRUM = WaveSpectrum(hs=1.5, tp=8.0, theta0=0.0, spread=10.0, depth=30.0)
GRID = Grid(500.0, 500.0, 80, 80)
BAND = Band(0.6, 2.5, np.deg2rad(75.0))
SPONGE = Sponge(width=100.0, attenuation=5.0)
DT, N_STEPS, N_BUOYS = 1.0, 60, 8
BETA = jnp.array([0.3, -0.2])
DRIFT = jnp.array([0.05, 0.0])
NOISE = jnp.asarray(0.05**2)


@pytest.fixture(scope="module")
def synthetic():
    modes = band_modes(GRID, SPECTRUM, BAND)
    current = fourier_current(GRID, 0, 0.5, 0.2, 100.0)
    sponge = stochastic_sponge(modes, sponge_profile(GRID, SPONGE, SPECTRUM))
    dynamics = build_dynamics(modes, current, sponge, SPECTRUM.depth, DT)
    start = jax.random.uniform(jax.random.key(0), (N_BUOYS, 2), minval=120, maxval=380)
    times = DT * jnp.arange(N_STEPS + 1)[:, None, None]
    positions = start + times * (BETA + DRIFT)
    blank = jnp.zeros((N_STEPS + 1, N_BUOYS))
    problem = build_problem(modes, dynamics, positions, blank, NOISE)
    states, first, values = sample(state_space(problem, BETA), jax.random.key(1))
    elevation = jnp.concatenate([first[None], values])
    return modes, replace(problem, elevation=elevation), states


def test_estimate_recovers_the_current(synthetic):
    _, problem, _ = synthetic
    estimate = estimate_current(problem)
    se = np.sqrt(np.diag(estimate.covariance))
    assert estimate.converged
    assert np.all(np.abs(estimate.beta - np.asarray(BETA)) < 4 * se)
    assert np.all(se < 0.2)
    assert np.all(np.diff(estimate.log_marginals) >= -5e-2)
    best = float(log_marginal(problem, jnp.asarray(estimate.beta)))
    assert best >= float(log_marginal(problem, BETA))


def test_reconstruction_is_calibrated(synthetic):
    modes, problem, states = synthetic
    xx, yy = GRID.coordinates
    points = jnp.stack([xx[::8, ::8].ravel(), yy[::8, ::8].ravel()], axis=1)
    rows = elevation_rows(modes, points)
    result = reconstruct(problem, BETA, rows, problem.operator)
    truth = states @ rows.T
    z = (result.field.mean - truth) / jnp.sqrt(result.field.variance)
    assert 0.7 < float(jnp.sqrt(jnp.mean(z**2))) < 1.3
    assert float(jnp.mean(result.field.variance)) < 0.7 * float(jnp.var(truth))
    at_buoys = jnp.einsum("knd,kd->kn", problem.operator, states)
    error = result.points.mean - at_buoys
    assert float(jnp.mean(error**2)) < float(problem.noise)
    assert float(result.log_likelihood) == pytest.approx(
        float(log_marginal(problem, BETA)), rel=1e-5
    )


@pytest.mark.parametrize(
    "method, max_steps", [(newton, 50), (lbfgs, 100), (adam(0.05), 400)]
)
def test_optimizers_agree_with_fisher_scoring(synthetic, method, max_steps):
    _, problem, _ = synthetic
    scale = jnp.array([0.5, 0.5])
    reference = estimate_current(problem, scale=scale)
    estimate = estimate_current(problem, method, scale=scale, max_steps=max_steps)
    se = np.sqrt(np.diag(reference.covariance))
    assert np.all(np.abs(estimate.beta - reference.beta) < 0.5 * se)
    assert estimate.gradients.shape == estimate.iterates.shape
    assert estimate.converged


def test_noise_factor_recovers_misspecified_noise(synthetic):
    _, problem, _ = synthetic
    estimate = estimate_current(replace(problem, noise=4 * problem.noise))
    assert estimate.converged
    error = estimate.log_noise - np.log([0.25])
    assert np.all(np.abs(error) < 3 * estimate.log_noise_se)
    se = np.sqrt(np.diag(estimate.covariance))
    assert np.all(np.abs(estimate.beta - np.asarray(BETA)) < 4 * se)

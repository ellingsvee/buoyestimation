from dataclasses import replace

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from buoyestimation.inference import (
    Measurements,
    Noise,
    adam,
    chord_problem,
    estimate_current,
    mean_problem,
    position_rows,
    lbfgs,
    newton,
    log_marginal,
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
    gauss_legendre,
    mean_stokes_drift,
    sponge_profile,
    stochastic_sponge,
    stokes_drift,
)
from buoyestimation.prior import Band, WaveSpectrum
from buoyestimation.wacuba import Grid

SPECTRUM = WaveSpectrum(hs=1.5, tp=8.0, theta0=0.0, spread=10.0, depth=30.0)
GRID = Grid(500.0, 500.0, 80, 80)
BAND = Band(0.6, 2.5, np.deg2rad(75.0))
SPONGE = Sponge(width=100.0, attenuation=5.0)
DT, N_STEPS, N_BUOYS = 1.0, 60, 8
BETA = jnp.array([0.3, -0.2])
NOISE = Noise(jnp.asarray(0.05**2), 0.02**2 * jnp.eye(2), jnp.asarray(1e-3))
BANDWIDTH = 8.0


def vectors(values: jax.Array) -> jax.Array:
    return jnp.swapaxes(values.reshape(values.shape[0], 2, -1), 1, 2)


@pytest.fixture(scope="module", params=["chord", "mean"])
def synthetic(request):
    modes = band_modes(GRID, SPECTRUM, BAND)
    current = fourier_current(GRID, 0, 0.5, 0.2, 100.0)
    sponge = stochastic_sponge(modes, sponge_profile(GRID, SPONGE, SPECTRUM))
    dynamics = build_dynamics(modes, current, sponge, SPECTRUM.depth, DT)
    quadrature = gauss_legendre(2, DT)
    if request.param == "chord":
        drift = stokes_drift(modes, BAND, SPECTRUM, quadrature)
    else:
        drift = mean_stokes_drift(SPECTRUM)
    start = jax.random.uniform(jax.random.key(0), (N_BUOYS, 2), minval=120, maxval=380)
    path = start + DT * jnp.arange(N_STEPS + 1)[:, None, None] * (BETA + drift)
    unmeasured = Measurements(jnp.zeros((N_STEPS + 1, N_BUOYS)), path)
    if request.param == "chord":
        problem = chord_problem(
            modes, dynamics, current, unmeasured, NOISE, quadrature, drift
        )
    else:
        problem = mean_problem(
            modes, dynamics, current, unmeasured, NOISE, BANDWIDTH, drift
        )
    states, first, values = sample(state_space(problem, BETA), jax.random.key(1))
    measured = Measurements(
        jnp.concatenate([first[None], values[:, :N_BUOYS]]),
        jnp.concatenate([path[:1], vectors(values[:, N_BUOYS:])]),
    )
    return modes, replace(problem, measurements=measured), states


def test_estimate_recovers_the_current(synthetic):
    _, problem, _ = synthetic
    estimate = estimate_current(problem)
    se = np.sqrt(np.diag(estimate.covariance))
    assert estimate.converged
    assert np.all(np.abs(estimate.beta - np.asarray(BETA)) < 4 * se)
    assert np.all(se < 0.05)
    assert np.all(np.diff(estimate.log_marginals) >= -5e-2)
    best = float(log_marginal(problem, jnp.asarray(estimate.beta)))
    assert best >= float(log_marginal(problem, BETA))


def test_reconstruction_is_calibrated(synthetic):
    modes, problem, states = synthetic
    dim = modes.dim
    xx, yy = GRID.coordinates
    points = jnp.stack([xx[::8, ::8].ravel(), yy[::8, ::8].ravel()], axis=1)
    rows = elevation_rows(modes, points)
    result = reconstruct(problem, BETA, rows)
    truth = states[:, :dim] @ rows.T
    z = (result.field.mean - truth) / jnp.sqrt(result.field.variance)
    assert 0.7 < float(jnp.sqrt(jnp.mean(z**2))) < 1.3
    assert float(jnp.mean(result.field.variance)) < 0.7 * float(jnp.var(truth))
    rows = jax.vmap(lambda k: position_rows(problem, k))(jnp.arange(N_STEPS + 1))
    positions = vectors(jnp.einsum("kpd,kd->kp", rows, states))
    error = result.positions.mean - positions
    z = error / jnp.sqrt(result.positions.variance)
    assert 0.7 < float(jnp.sqrt(jnp.mean(z**2))) < 1.3
    measured = problem.measurements.positions - positions
    assert float(jnp.mean(error**2)) < float(jnp.mean(measured[1:] ** 2))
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


def test_noise_factors_recover_misspecified_noise(synthetic):
    _, problem, _ = synthetic
    wrong = replace(
        problem,
        noise=replace(
            problem.noise,
            elevation=4 * problem.noise.elevation,
            position=0.25 * problem.noise.position,
        ),
    )
    estimate = estimate_current(wrong)
    assert estimate.converged
    error = estimate.log_noise - np.log([0.25, 4.0, 1.0][: estimate.log_noise.size])
    assert np.all(np.abs(error) < 3 * estimate.log_noise_se)
    assert np.all(np.abs(estimate.beta - np.asarray(BETA)) < 0.05)

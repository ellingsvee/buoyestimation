import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax.scipy.linalg import expm

from buoybayesianinference.model import (
    Sponge,
    band_modes,
    build_dynamics,
    current_field,
    generator,
    fourier_current,
    fourier_fields,
    known_current,
    sponge_profile,
    stochastic_sponge,
    transition,
    wave_operator,
)
from buoybayesianinference.prior import Band, WaveSpectrum
from buoybayesianinference.wacuba import Grid, flat_dtn

SPECTRUM = WaveSpectrum(hs=1.5, tp=8.0, theta0=0.0, spread=10.0, depth=30.0)
GRID = Grid(500.0, 500.0, 80, 80)
BAND = Band(0.6, 2.5, np.deg2rad(75.0))
SPONGE = Sponge(width=100.0, attenuation=5.0)


@pytest.fixture(scope="module")
def modes():
    return band_modes(GRID, SPECTRUM, BAND)


@pytest.fixture(scope="module")
def free(modes):
    zeros = jnp.zeros((GRID.ny, GRID.nx))
    return wave_operator(
        modes, SPECTRUM.depth, flat_dtn(GRID, SPECTRUM.depth), zeros, zeros
    )


@pytest.fixture(scope="module")
def fourier(modes):
    current = fourier_current(GRID, 1, 0.5, 0.2, 100.0)
    sponge = stochastic_sponge(modes, sponge_profile(GRID, SPONGE, SPECTRUM))
    return current, build_dynamics(modes, current, sponge, SPECTRUM.depth, 1.0)


def test_free_generator_is_skew(free):
    assert jnp.max(jnp.abs(free + free.T)) < 1e-10 * jnp.max(jnp.abs(free))


def test_noise_is_the_integrated_sde_covariance(fourier):
    current, dynamics = fourier
    beta = 2 * current.scale * jnp.sign(jnp.sin(jnp.arange(current.size)))
    step, noise = transition(dynamics, beta)
    drift = generator(dynamics, beta)
    rate = dynamics.sponge.emission
    n_sub = 200
    h = dynamics.dt / n_sub

    def slope(p):
        return drift @ p + p @ drift.T + rate

    def advance(p, _):
        a = slope(p)
        b = slope(p + 0.5 * h * a)
        c = slope(p + 0.5 * h * b)
        d = slope(p + h * c)
        return p + h * (a + 2 * b + 2 * c + d) / 6, None

    integrated, _ = jax.lax.scan(advance, jnp.zeros_like(noise), None, length=n_sub)
    assert jnp.max(jnp.abs(noise - integrated)) < 1e-8
    assert jnp.linalg.eigvalsh(noise)[0] > -1e-10
    assert jnp.allclose(step, expm(dynamics.dt * drift), atol=1e-10)
    leak = jnp.eye(noise.shape[0]) - step @ step.T
    assert jnp.max(jnp.abs(leak - noise)) > 1e-5


def test_fourier_current_is_periodic_and_linear(fourier):
    current, dynamics = fourier
    assert current.size == 18
    beta = jax.random.normal(jax.random.key(2), (current.size,)) * current.scale
    ux, uy = current_field(current, beta)
    wide = Grid(2 * GRID.lx, 2 * GRID.ly, 2 * GRID.nx, 2 * GRID.ny)
    wide_ux, _, _ = fourier_fields(wide, 1, (GRID.lx, GRID.ly))
    tiled = jnp.tensordot(beta, wide_ux, 1)
    assert jnp.allclose(tiled[: GRID.ny, : GRID.nx], ux, atol=1e-12)
    assert jnp.allclose(tiled[GRID.ny :, GRID.nx :], ux, atol=1e-12)
    direct = build_dynamics(
        band_modes(GRID, SPECTRUM, BAND),
        known_current(ux, uy),
        dynamics.sponge,
        SPECTRUM.depth,
        1.0,
    )
    assert (
        max(
            float(jnp.max(jnp.abs(a - b)))
            for a, b in zip(
                transition(dynamics, beta), transition(direct, jnp.zeros(0))
            )
        )
        < 1e-10
    )


def test_transition_gradient_matches_finite_differences(fourier):
    current, dynamics = fourier
    probe = jax.random.normal(jax.random.key(3), (dynamics.base.shape[0],))
    direction = jax.random.normal(jax.random.key(4), (current.size,)) * current.scale
    beta = 0.5 * direction

    def value(alpha):
        f, q = transition(dynamics, beta + alpha * direction)
        return probe @ f @ f @ probe + probe @ q @ probe

    h = 1e-4
    finite = (value(h) - value(-h)) / (2 * h)
    assert jax.grad(value)(0.0) == pytest.approx(float(finite), rel=1e-6)

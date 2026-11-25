import jax
import jax.numpy as jnp
import numpy as np
import pytest

from buoybayesianinference.model import (
    Sponge,
    absorption_matrix,
    band_modes,
    discretize,
    matrix_of,
    project,
    sponge_profile,
    stochastic_sponge,
    synthesize,
    wave_operator,
)
from buoybayesianinference.prior import (
    Band,
    WaveSpectrum,
    group_velocity,
    peak_wavenumber,
)
from buoybayesianinference.wacuba import (
    Grid,
    WaveModel,
    build_environment,
    flat_dtn,
    rhs,
)

SPECTRUM = WaveSpectrum(hs=1.5, tp=8.0, theta0=0.0, spread=10.0, depth=30.0)
GRID = Grid(500.0, 500.0, 80, 80)
BAND = Band(0.6, 2.5, np.deg2rad(75.0))
SPONGE = Sponge(width=100.0, attenuation=5.0)


def relative(a: jnp.ndarray, b: jnp.ndarray) -> float:
    return float(jnp.linalg.norm(a - b) / jnp.linalg.norm(b))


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
def rate():
    return sponge_profile(GRID, SPONGE, SPECTRUM)


@pytest.fixture(scope="module")
def wacuba_sponge(modes, free, rate):
    model = WaveModel(
        GRID,
        flat_dtn(GRID, SPECTRUM.depth),
        build_environment(GRID, SPECTRUM.depth, 0.0, 0.0),
        rate,
    )

    def time_derivative(x):
        return project(modes, *rhs(model, *synthesize(modes, x)))

    return free - matrix_of(time_derivative, modes.dim)


def test_sponge_attenuation_sets_the_ring_integral():
    rate = sponge_profile(Grid(1000.0, 1000.0, 400, 400), SPONGE, SPECTRUM)
    speed = group_velocity(peak_wavenumber(SPECTRUM), SPECTRUM.depth)
    crossing = jnp.sum(rate[200]) * 2.5 / speed
    assert crossing == pytest.approx(SPONGE.attenuation, rel=0.02)


def test_uniform_absorption_is_the_wacuba_sponge(modes, free):
    rate = jnp.full((GRID.ny, GRID.nx), 0.07)
    model = WaveModel(
        GRID,
        flat_dtn(GRID, SPECTRUM.depth),
        build_environment(GRID, SPECTRUM.depth, 0.0, 0.0),
        rate,
    )
    x = jax.random.normal(jax.random.key(1), (modes.dim,))
    wacuba = project(modes, *rhs(model, *synthesize(modes, x)))
    assert jnp.allclose((free - absorption_matrix(modes, rate)) @ x, wacuba, atol=1e-10)


def test_wacuba_sponge_is_not_symmetric_on_the_whitened_state(wacuba_sponge):
    assert relative(wacuba_sponge.T, wacuba_sponge) > 0.5


def test_absorption_is_the_wacuba_sponge_on_physical_amplitudes(
    modes, rate, wacuba_sponge
):
    scale = jnp.concatenate([modes.scale, modes.scale])
    physical = scale[:, None] * wacuba_sponge / scale[None, :]
    assert relative(physical, absorption_matrix(modes, rate)) < 0.2


def test_absorption_is_symmetric_and_nonnegative(modes, rate):
    absorption = stochastic_sponge(modes, rate).absorption
    assert jnp.max(jnp.abs(absorption - absorption.T)) < 1e-14
    assert jnp.linalg.eigvalsh(absorption)[0] > -1e-12


def test_emission_balances_absorption(modes, free, rate):
    sponge = stochastic_sponge(modes, rate)
    step, noise = discretize(free - sponge.absorption, sponge.emission, 1.0)
    assert jnp.linalg.eigvalsh(noise)[0] > -1e-10
    assert jnp.linalg.svd(step, compute_uv=False)[0] < 1 + 1e-10
    assert jnp.allclose(step @ step.T + noise, jnp.eye(modes.dim), atol=1e-10)

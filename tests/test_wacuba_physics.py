import jax
import jax.numpy as jnp
import numpy as np
import pytest

from buoybayesianinference.wacuba import (
    GRAVITY,
    Grid,
    WaveModel,
    build_environment,
    flat_dtn,
    gaussian_bump,
    precompute_dtn,
    propagate,
    total_energy,
)

GRID = Grid(400.0, 200.0, 64, 32)
DEPTH = 10.0


def flat_model(ux: float = 0.0, uy: float = 0.0) -> WaveModel:
    environment = build_environment(GRID, DEPTH, ux, uy)
    return WaveModel(
        GRID, flat_dtn(GRID, DEPTH), environment, jnp.zeros((GRID.ny, GRID.nx))
    )


def progressive_wave(t: float, ux: float, uy: float) -> tuple[jnp.ndarray, jnp.ndarray]:
    kx, ky = 2 * np.pi * 4 / GRID.lx, 2 * np.pi * 1 / GRID.ly
    k = np.hypot(kx, ky)
    sigma = np.sqrt(GRAVITY * k * np.tanh(k * DEPTH))
    omega = sigma + kx * ux + ky * uy
    xx, yy = GRID.coordinates
    phase = kx * xx + ky * yy - omega * t
    return jnp.cos(phase), GRAVITY / sigma * jnp.sin(phase)


def wave_error(dt: float, t_final: float, ux: float, uy: float) -> float:
    eta, _ = propagate(
        flat_model(ux, uy), dt, round(t_final / dt), *progressive_wave(0.0, ux, uy)
    )
    return float(jnp.max(jnp.abs(eta - progressive_wave(t_final, ux, uy)[0])))


@pytest.mark.parametrize("ux, uy", [(0.0, 0.0), (0.7, -0.3)])
def test_progressive_wave_follows_doppler_shifted_dispersion(ux, uy):
    assert wave_error(0.05, 30.0, ux, uy) < 1e-6


def test_rk4_converges_at_fourth_order():
    errors = [wave_error(dt, 30.0, 0.7, -0.3) for dt in (0.4, 0.2)]
    assert 14.0 < errors[0] / errors[1] < 18.0


def test_energy_drift_over_variable_bathymetry_is_only_rk4_dissipation():
    depth = DEPTH - 5.0 * gaussian_bump(GRID, (250.0, 100.0), (60.0, 40.0))
    model = WaveModel(
        GRID,
        precompute_dtn(GRID, depth, k_cutoff=0.6),
        build_environment(GRID, depth, 0.0, 0.0),
        jnp.zeros((GRID.ny, GRID.nx)),
    )
    xx, _ = GRID.coordinates
    eta0 = gaussian_bump(GRID, (100.0, 100.0), (40.0, 30.0)) * jnp.cos(
        2 * np.pi * xx / 25.0
    )
    phi0 = jnp.zeros_like(eta0)
    energy0 = total_energy(model, eta0, phi0)
    drifts = [
        float(
            1.0
            - total_energy(model, *propagate(model, dt, round(60.0 / dt), eta0, phi0))
            / energy0
        )
        for dt in (0.05, 0.025)
    ]
    assert 0.0 < drifts[0] < 1e-5
    assert 28.0 < drifts[0] / drifts[1] < 36.0


def test_gradient_with_respect_to_current_matches_finite_differences():
    bump = gaussian_bump(GRID, (200.0, 100.0), (80.0, 40.0))
    eta0, phi0 = progressive_wave(0.0, 0.0, 0.0)
    weights = gaussian_bump(GRID, (300.0, 100.0), (30.0, 30.0))

    def loss(amplitude):
        model = WaveModel(
            GRID,
            flat_dtn(GRID, DEPTH),
            build_environment(GRID, DEPTH, amplitude * bump, 0.0),
            jnp.zeros_like(bump),
        )
        eta, _ = propagate(model, 0.1, 100, eta0, phi0)
        return jnp.sum(weights * eta)

    step = 1e-5
    finite_difference = (loss(0.3 + step) - loss(0.3 - step)) / (2 * step)
    assert jnp.allclose(jax.grad(loss)(0.3), finite_difference, rtol=1e-6)

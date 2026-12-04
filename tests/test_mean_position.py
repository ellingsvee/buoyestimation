import jax
import jax.numpy as jnp
import numpy as np
import pytest

from buoyestimation.model import (
    band_modes,
    build_mean_track,
    current_field,
    displacement_rows,
    fourier_current,
    known_current,
    mean_offsets,
    reference_track,
    smoothing_matrix,
    velocity_rows,
    wave_operator,
)
from buoyestimation.prior import Band, WaveSpectrum
from buoyestimation.wacuba import Grid, flat_dtn

SPECTRUM = WaveSpectrum(hs=1.5, tp=8.0, theta0=0.0, spread=10.0, depth=30.0)
GRID = Grid(500.0, 500.0, 80, 80)
BAND = Band(0.6, 2.5, np.deg2rad(75.0))
DT = 1.0


@pytest.fixture(scope="module")
def modes():
    return band_modes(GRID, SPECTRUM, BAND)


@pytest.fixture(scope="module")
def positions():
    start = jax.random.uniform(jax.random.key(0), (12, 2), minval=60, maxval=440)
    t = DT * jnp.arange(81)[:, None, None]
    return start + t * jnp.array([0.2, 0.05])


def test_displacement_changes_at_the_orbital_velocity(modes):
    zeros = jnp.zeros((GRID.ny, GRID.nx))
    free = wave_operator(
        modes, SPECTRUM.depth, flat_dtn(GRID, SPECTRUM.depth), zeros, zeros
    )
    points = jax.random.uniform(jax.random.key(1), (7, 2), maxval=GRID.lx)
    for chi, velocity in zip(displacement_rows(modes, points), velocity_rows(modes, points)):
        scale = float(jnp.max(jnp.abs(velocity)))
        assert float(jnp.max(jnp.abs(chi @ free - velocity))) < 1e-8 * scale


def test_displacement_points_along_the_wavevector(modes):
    point = jnp.zeros((1, 2))
    chi_x, chi_y = displacement_rows(modes, point)
    n = modes.n_modes
    assert jnp.allclose(chi_x[0, n:] * modes.ky, chi_y[0, n:] * modes.kx, atol=1e-12)
    assert jnp.allclose(chi_x[0, :n], 0.0, atol=1e-12)


def test_smoothing_reproduces_linear_tracks():
    matrix = smoothing_matrix(50, DT, 6.0)
    t = DT * np.arange(50)
    assert np.allclose(matrix.sum(axis=1), 1.0)
    assert np.allclose(matrix @ t, t)


def test_reference_track_removes_the_orbital_motion(positions):
    t = DT * jnp.arange(positions.shape[0])[:, None, None]
    wobble = 0.5 * jnp.sin(0.8 * t + jnp.arange(12)[None, :, None])
    track = reference_track(positions + wobble, DT, 8.0)
    error = jnp.abs(track - positions)
    assert float(jnp.max(error[20:-20])) < 5e-3
    assert float(jnp.max(error)) < 0.25


def test_current_offset_is_affine_in_beta(modes, positions):
    current = fourier_current(GRID, 1, 0.5, 0.2, 100.0)
    beta = 0.3 * current.scale
    drift = jnp.array([0.02, 0.01])
    track = build_mean_track(modes, current, positions, DT, 8.0, drift)
    direct = build_mean_track(
        modes,
        known_current(*current_field(current, beta)),
        positions,
        DT,
        8.0,
        drift,
    )
    assert jnp.allclose(
        mean_offsets(track, beta), mean_offsets(direct, jnp.zeros(0)), atol=1e-12
    )


def test_uniform_current_moves_the_mean_by_its_velocity(modes, positions):
    current = fourier_current(GRID, 0, 0.5, 0.2, 100.0)
    drift = jnp.array([0.02, 0.01])
    track = build_mean_track(modes, current, positions, DT, 8.0, drift)
    offsets = mean_offsets(track, jnp.array([0.3, -0.2]))
    n = track.n_buoys
    assert jnp.allclose(offsets[:, :n], DT * 0.32, atol=1e-10)
    assert jnp.allclose(offsets[:, n:], DT * -0.19, atol=1e-10)

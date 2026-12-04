import jax.numpy as jnp
import numpy as np

from buoyestimation.model import (
    band_modes,
    mean_stokes_drift,
    stokes_velocity,
    unresolved_drift,
    vertical_drift,
    vertical_stokes_velocity,
)
from buoyestimation.prior import Band, WaveSpectrum, intrinsic_frequency
from buoyestimation.wacuba import Grid

SPECTRUM = WaveSpectrum(hs=1.5, tp=8.0, theta0=0.0, spread=10.0, depth=30.0)


def test_surface_stokes_drift_is_the_classical_formula():
    k = jnp.linspace(0.01, 0.5, 50)
    kx, ky = k * 0.8, k * 0.6
    sigma = intrinsic_frequency(k, SPECTRUM.depth)
    variance = jnp.full_like(k, 0.5)
    total = stokes_velocity(kx, ky, variance, sigma) + vertical_stokes_velocity(
        kx, ky, variance, sigma
    )
    kh = k * SPECTRUM.depth
    classical = sigma * k * 2 * variance * jnp.cosh(2 * kh) / (2 * jnp.sinh(kh) ** 2)
    assert jnp.allclose(jnp.hypot(total[:, 0], total[:, 1]), classical, rtol=1e-10)


def test_mean_drift_splits_into_band_modes_and_the_rest():
    band = Band(0.6, 2.5, np.deg2rad(75.0))
    modes = band_modes(Grid(2000.0, 2000.0, 320, 320), SPECTRUM, band)
    resolved = jnp.sum(
        stokes_velocity(modes.kx, modes.ky, modes.scale**2, modes.sigma), axis=0
    )
    total = mean_stokes_drift(SPECTRUM)
    split = resolved + unresolved_drift(band, SPECTRUM)
    assert float(total[0]) > 0
    assert jnp.allclose(split, total, rtol=0.05, atol=1e-4)
    assert jnp.allclose(
        mean_stokes_drift(SPECTRUM, vertical=True), total + vertical_drift(SPECTRUM)
    )

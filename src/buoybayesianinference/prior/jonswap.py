from dataclasses import dataclass

import jax
import jax.numpy as jnp
from jax import Array
from jax.scipy.special import gammaln

from buoybayesianinference.prior.spectrum import (
    VARIANCE_QUADRATURE,
    WAVENUMBER_RANGE,
    Band,
    PolarQuadrature,
    band_mask,
    group_velocity,
    intrinsic_frequency,
    log_midpoints,
    polar_grid,
    wavenumber_from_frequency,
)

FREQUENCY_NODES = 20000


@jax.tree_util.register_dataclass
@dataclass(frozen=True)
class WaveSpectrum:
    """
    These as hyperparameters for the prior.
    """

    hs: float
    tp: float
    theta0: float
    spread: float
    depth: float
    gamma: float = 3.3


def peak_wavenumber(spectrum: WaveSpectrum) -> Array:
    return wavenumber_from_frequency(2 * jnp.pi / spectrum.tp, spectrum.depth)


def _jonswap_shape(spectrum: WaveSpectrum, omega: Array) -> Array:
    omega_p = 2 * jnp.pi / spectrum.tp
    width = jnp.where(omega <= omega_p, 0.07, 0.09)
    peak = spectrum.gamma ** jnp.exp(
        -((omega - omega_p) ** 2) / (2 * width**2 * omega_p**2)
    )
    return omega ** (-5.0) * jnp.exp(-1.25 * (omega_p / omega) ** 4) * peak


def frequency_spectrum(spectrum: WaveSpectrum, omega: Array) -> Array:
    low, high = intrinsic_frequency(jnp.asarray(WAVENUMBER_RANGE), spectrum.depth)
    nodes, step = log_midpoints(low, high, FREQUENCY_NODES)
    norm = jnp.sum(_jonswap_shape(spectrum, nodes) * nodes) * step
    safe = jnp.where(omega > 0, omega, 1.0)
    return jnp.where(
        omega > 0, spectrum.hs**2 / 16 * _jonswap_shape(spectrum, safe) / norm, 0.0
    )


def directional_distribution(spectrum: WaveSpectrum, theta: Array) -> Array:
    s = spectrum.spread
    norm = jnp.exp(gammaln(s + 1) - gammaln(s + 0.5)) / (2 * jnp.sqrt(jnp.pi))
    return norm * jnp.abs(jnp.cos((theta - spectrum.theta0) / 2)) ** (2 * s)


def in_band(band: Band | None, spectrum: WaveSpectrum, kx: Array, ky: Array) -> Array:
    if band is None:
        return jnp.ones(jnp.broadcast_shapes(jnp.shape(kx), jnp.shape(ky)), bool)
    return band_mask(band, peak_wavenumber(spectrum), spectrum.theta0, kx, ky)


def wavenumber_spectrum(spectrum: WaveSpectrum, kx: Array, ky: Array) -> Array:
    """
    Model works on a spatial grid, so need to convert from frequencies to wavenumbers.
    """
    k = jnp.hypot(kx, ky)
    safe = jnp.where(k > 0, k, 1.0)
    omega = intrinsic_frequency(safe, spectrum.depth)
    density = (
        frequency_spectrum(spectrum, omega)
        * group_velocity(safe, spectrum.depth)
        / safe
    )
    density = density * directional_distribution(spectrum, jnp.arctan2(ky, kx))
    return jnp.where(k > 0, density, 0.0)


def polar_quadrature(
    spectrum: WaveSpectrum, n_k: int, n_theta: int, support: Band | None = None
) -> PolarQuadrature:
    grid = polar_grid(n_k, n_theta, spectrum.theta0)
    density = wavenumber_spectrum(spectrum, grid.kx, grid.ky)
    mask = in_band(support, spectrum, grid.kx, grid.ky)
    return PolarQuadrature(grid.kx, grid.ky, density * mask * grid.weight)


def spectral_variance(spectrum: WaveSpectrum, support: Band | None = None) -> Array:
    return jnp.sum(polar_quadrature(spectrum, *VARIANCE_QUADRATURE, support).weight)

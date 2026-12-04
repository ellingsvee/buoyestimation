from collections.abc import Callable

import jax.numpy as jnp
from jax import Array

from buoyestimation.prior import (
    VARIANCE_QUADRATURE,
    Band,
    WaveSpectrum,
    in_band,
    intrinsic_frequency,
    polar_quadrature,
)
from buoyestimation.wacuba import GRAVITY


def stokes_velocity(kx: Array, ky: Array, variance: Array, sigma: Array) -> Array:
    speed = GRAVITY * jnp.hypot(kx, ky) / sigma
    return (variance * speed**2 / sigma)[:, None] * jnp.stack([kx, ky], axis=-1)


def vertical_stokes_velocity(
    kx: Array, ky: Array, variance: Array, sigma: Array
) -> Array:
    return (variance * sigma)[:, None] * jnp.stack([kx, ky], axis=-1)


def spectral_drift(
    spectrum: WaveSpectrum,
    support: Band | None,
    velocity: Callable[[Array, Array, Array, Array], Array],
    exclude: Band | None = None,
) -> Array:
    quadrature = polar_quadrature(spectrum, *VARIANCE_QUADRATURE, support)
    weight = quadrature.weight
    if exclude is not None:
        weight = weight * ~in_band(exclude, spectrum, quadrature.kx, quadrature.ky)
    sigma = intrinsic_frequency(jnp.hypot(quadrature.kx, quadrature.ky), spectrum.depth)
    return jnp.sum(velocity(quadrature.kx, quadrature.ky, weight, sigma), axis=0)


def unresolved_drift(
    band: Band, spectrum: WaveSpectrum, support: Band | None = None
) -> Array:
    return spectral_drift(spectrum, support, stokes_velocity, exclude=band)


def vertical_drift(spectrum: WaveSpectrum, support: Band | None = None) -> Array:
    return spectral_drift(spectrum, support, vertical_stokes_velocity)


def mean_stokes_drift(
    spectrum: WaveSpectrum, support: Band | None = None, vertical: bool = False
) -> Array:
    horizontal = spectral_drift(spectrum, support, stokes_velocity)
    return horizontal + vertical_drift(spectrum, support) if vertical else horizontal

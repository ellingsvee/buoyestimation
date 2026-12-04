import jax.numpy as jnp
from jax import Array

from buoyestimation.prior import VARIANCE_QUADRATURE, Band, WaveSpectrum, in_band, polar_quadrature


def unresolved_variance(
    band: Band, spectrum: WaveSpectrum, support: Band | None = None
) -> Array:
    quadrature = polar_quadrature(spectrum, *VARIANCE_QUADRATURE, support)
    outside = ~in_band(band, spectrum, quadrature.kx, quadrature.ky)
    return jnp.sum(quadrature.weight * outside)

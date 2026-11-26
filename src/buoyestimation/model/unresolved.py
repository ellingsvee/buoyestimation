from dataclasses import dataclass

import jax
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


@jax.tree_util.register_dataclass
@dataclass(frozen=True)
class Unresolved:
    elevation: Array
    displacement: Array


def unresolved(
    band: Band, spectrum: WaveSpectrum, support: Band | None = None
) -> Unresolved:
    quadrature = polar_quadrature(spectrum, *VARIANCE_QUADRATURE, support)
    outside = ~in_band(band, spectrum, quadrature.kx, quadrature.ky)
    weight = quadrature.weight * outside
    sigma = intrinsic_frequency(
        jnp.hypot(quadrature.kx, quadrature.ky), spectrum.depth
    )
    gain = GRAVITY * jnp.stack([quadrature.kx, quadrature.ky]) / sigma**2
    return Unresolved(jnp.sum(weight), (gain * weight) @ gain.T)

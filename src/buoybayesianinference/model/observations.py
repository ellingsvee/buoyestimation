import jax
from jax import Array

from buoybayesianinference.model.modes import Modes, elevation_rows


# @jax.tree_util.register_dataclass
# @dataclass(frozen=True)
# class OutOfBand:
#     elevation: Array
#     displacement: Array


def elevation_operator(modes: Modes, positions: Array) -> Array:
    """
    The elevation_rows at each buoy position at each time step.
    """
    return jax.vmap(lambda p: elevation_rows(modes, p))(positions)


# def point_moments(kx: Array, ky: Array, weight: Array, depth: float) -> OutOfBand:
#     sigma = intrinsic_frequency(jnp.hypot(kx, ky), depth)
#     gain = GRAVITY * jnp.stack([kx, ky]) / sigma**2
#     return OutOfBand(jnp.sum(weight), (gain * weight) @ gain.T)
#
#
# def out_of_band(
#     band: Band, spectrum: WaveSpectrum, support: Band | None = None
# ) -> OutOfBand:
#     quadrature = polar_quadrature(spectrum, *VARIANCE_QUADRATURE, support)
#     outside = ~in_band(band, spectrum, quadrature.kx, quadrature.ky)
#     return point_moments(
#         quadrature.kx, quadrature.ky, quadrature.weight * outside, spectrum.depth
#     )

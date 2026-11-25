from dataclasses import dataclass

import jax
import jax.numpy as jnp
from jax import Array

from buoybayesianinference.wacuba.grid import Grid


@jax.tree_util.register_dataclass
@dataclass(frozen=True)
class Environment:
    # Bathymetry
    depth: Array
    # Current x- and y- components
    ux: Array
    uy: Array
    # Divergence of the current
    div_u: Array


def spectral_gradient(grid: Grid, f: Array) -> tuple[Array, Array]:
    kx, ky = grid.wavenumbers
    f_hat = jnp.fft.fft2(f)
    return (
        jnp.real(jnp.fft.ifft2(1j * kx * f_hat)),
        jnp.real(jnp.fft.ifft2(1j * ky * f_hat)),
    )


def spectral_divergence(grid: Grid, fx: Array, fy: Array) -> Array:
    return spectral_gradient(grid, fx)[0] + spectral_gradient(grid, fy)[1]


def build_environment(grid: Grid, depth: Array, ux: Array, uy: Array) -> Environment:
    shape = (grid.ny, grid.nx)
    depth, ux, uy = (
        jnp.broadcast_to(jnp.asarray(f, float), shape) for f in (depth, ux, uy)
    )
    return Environment(
        depth=depth, ux=ux, uy=uy, div_u=spectral_divergence(grid, ux, uy)
    )


def gaussian_bump(
    grid: Grid, center: tuple[float, float], radius: tuple[float, float]
) -> Array:
    xx, yy = grid.coordinates
    return jnp.exp(
        -(((xx - center[0]) / radius[0]) ** 2) - ((yy - center[1]) / radius[1]) ** 2
    )


#
#
# def gaussian_vortex(
#     grid: Grid, center: tuple[float, float], radius: float, speed: float
# ) -> tuple[Array, Array]:
#     xx, yy = grid.coordinates
#     dx, dy = xx - center[0], yy - center[1]
#     profile = speed * jnp.exp(0.5 - (dx**2 + dy**2) / (2 * radius**2)) / radius
#     return -profile * dy, profile * dx

from dataclasses import dataclass

import jax
import jax.numpy as jnp
from jax import Array

from buoybayesianinference.wacuba import GRAVITY

WAVENUMBER_RANGE = (1e-3, 10.0)
VARIANCE_QUADRATURE = (4000, 720)


@jax.tree_util.register_dataclass
@dataclass(frozen=True)
class PolarQuadrature:
    kx: Array
    ky: Array
    weight: Array


@dataclass(frozen=True)
class Band:
    k_min: float
    k_max: float
    max_angle: float


def intrinsic_frequency(k: Array, depth: float) -> Array:
    return jnp.sqrt(GRAVITY * k * jnp.tanh(k * depth))


def group_velocity(k: Array, depth: float) -> Array:
    kh = k * depth
    return 0.5 * intrinsic_frequency(k, depth) / k * (1 + 2 * kh / jnp.sinh(2 * kh))


def wavenumber_from_frequency(
    omega: Array, depth: float, n_iterations: int = 30
) -> Array:
    def newton(k: Array, _: None) -> tuple[Array, None]:
        residual = intrinsic_frequency(k, depth) - omega
        return k - residual / group_velocity(k, depth), None

    k, _ = jax.lax.scan(newton, omega**2 / GRAVITY, None, length=n_iterations)
    return k


def log_midpoints(low: Array, high: Array, n: int) -> tuple[Array, Array]:
    step = jnp.log(high / low) / n
    return low * jnp.exp(step * (jnp.arange(n) + 0.5)), step


def band_mask(band: Band, k_peak: Array, theta0: float, kx: Array, ky: Array) -> Array:
    k = jnp.hypot(kx, ky)
    forward = kx * jnp.cos(theta0) + ky * jnp.sin(theta0)
    return (
        (k >= band.k_min * k_peak)
        & (k <= band.k_max * k_peak)
        & (forward >= jnp.cos(band.max_angle) * k)
    )


def polar_grid(n_k: int, n_theta: int, theta_center: float) -> PolarQuadrature:
    k, step = log_midpoints(*(jnp.asarray(v) for v in WAVENUMBER_RANGE), n_k)
    dtheta = 2 * jnp.pi / n_theta
    theta = theta_center + dtheta * (jnp.arange(n_theta) - n_theta // 2)
    kk, tt = jnp.meshgrid(k, theta, indexing="ij")
    return PolarQuadrature(
        (kk * jnp.cos(tt)).ravel(),
        (kk * jnp.sin(tt)).ravel(),
        (kk**2 * step * dtheta).ravel(),
    )

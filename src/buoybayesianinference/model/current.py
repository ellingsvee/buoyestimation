from dataclasses import dataclass

import jax
import jax.numpy as jnp
import numpy as np
from jax import Array

from buoybayesianinference.wacuba import Grid


@jax.tree_util.register_dataclass
@dataclass(frozen=True)
class CurrentModel:
    base_ux: Array
    base_uy: Array
    ux: Array
    uy: Array
    scale: Array

    @property
    def size(self) -> int:
        return self.ux.shape[0]


def fourier_wavevectors(order: int) -> np.ndarray:
    return np.array(
        [
            (mx, my)
            for mx in range(order + 1)
            for my in range(-order, order + 1)
            if mx > 0 or my > 0
        ],
        dtype=float,
    ).reshape(-1, 2)


def fourier_fields(
    grid: Grid,
    order: int,
    period: tuple[float, float],
    origin: tuple[float, float] = (0.0, 0.0),
) -> tuple[Array, Array, Array]:
    xx, yy = grid.coordinates
    k = 2 * jnp.pi * jnp.asarray(fourier_wavevectors(order)) / jnp.asarray(period)
    phase = k[:, :1, None] * (xx - origin[0]) + k[:, 1:, None] * (yy - origin[1])
    zero = jnp.zeros_like(phase)
    one = jnp.ones((1, grid.ny, grid.nx))
    wave_x = jnp.stack([jnp.cos(phase), zero, jnp.sin(phase), zero], axis=1)
    wave_y = jnp.stack([zero, jnp.cos(phase), zero, jnp.sin(phase)], axis=1)
    ux = jnp.concatenate([one, 0 * one, wave_x.reshape(-1, grid.ny, grid.nx)])
    uy = jnp.concatenate([0 * one, one, wave_y.reshape(-1, grid.ny, grid.nx)])
    modulus = jnp.concatenate(
        [jnp.zeros(2), jnp.repeat(jnp.hypot(k[:, 0], k[:, 1]), 4)]
    )
    return ux, uy, modulus


def fourier_current(
    grid: Grid, order: int, mean_std: float, std: float, length_scale: float
) -> CurrentModel:
    ux, uy, modulus = fourier_fields(grid, order, (grid.lx, grid.ly))
    scale = jnp.where(
        modulus > 0, std * jnp.exp(-((modulus * length_scale) ** 2) / 4), mean_std
    )
    zeros = jnp.zeros((grid.ny, grid.nx))
    return CurrentModel(zeros, zeros, ux, uy, scale)


def known_current(ux: Array, uy: Array) -> CurrentModel:
    empty = jnp.zeros((0, *ux.shape))
    return CurrentModel(ux, uy, empty, empty, jnp.zeros(0))


def current_field(current: CurrentModel, beta: Array) -> tuple[Array, Array]:
    return (
        current.base_ux + jnp.tensordot(beta, current.ux, 1),
        current.base_uy + jnp.tensordot(beta, current.uy, 1),
    )

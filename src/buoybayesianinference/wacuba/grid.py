from dataclasses import dataclass

import jax.numpy as jnp
from jax import Array


@dataclass(frozen=True)
class Grid:
    lx: float
    ly: float
    nx: int
    ny: int

    @property
    def dx(self) -> float:
        return self.lx / self.nx

    @property
    def dy(self) -> float:
        return self.ly / self.ny

    @property
    def x(self) -> Array:
        return jnp.arange(self.nx) * self.dx

    @property
    def y(self) -> Array:
        return jnp.arange(self.ny) * self.dy

    @property
    def coordinates(self) -> tuple[Array, Array]:
        return jnp.meshgrid(self.x, self.y, indexing="xy")

    @property
    def wavenumbers(self) -> tuple[Array, Array]:
        kx = 2 * jnp.pi * jnp.fft.fftfreq(self.nx, d=self.dx)
        ky = 2 * jnp.pi * jnp.fft.fftfreq(self.ny, d=self.dy)
        return jnp.meshgrid(kx, ky, indexing="xy")

    @property
    def wavenumber_modulus(self) -> Array:
        kx, ky = self.wavenumbers
        return jnp.hypot(kx, ky)

    @property
    def points(self) -> Array:
        xx, yy = self.coordinates
        return jnp.stack([xx.ravel(), yy.ravel()], axis=1)

    @property
    def cell_area(self) -> float:
        return self.dx * self.dy

    @property
    def wavenumber_cell(self) -> float:
        return (2 * jnp.pi / self.lx) * (2 * jnp.pi / self.ly)


def interpolate(grid: Grid, f_hat: Array, points: Array) -> Array:
    kx = 2 * jnp.pi * jnp.fft.fftfreq(grid.nx, d=grid.dx)
    ky = 2 * jnp.pi * jnp.fft.fftfreq(grid.ny, d=grid.dy)
    along_x = jnp.exp(1j * jnp.outer(kx, points[:, 0]))
    along_y = jnp.exp(1j * jnp.outer(ky, points[:, 1]))
    return jnp.real(jnp.sum(along_y * (f_hat @ along_x), axis=0)) / (grid.nx * grid.ny)


def build_sponge(
    grid: Grid, width: float, sigma_max: float, sides: str = "lrtb"
) -> Array:
    xx, yy = grid.coordinates
    distances = {"l": xx, "r": grid.lx - xx, "b": yy, "t": grid.ly - yy}
    distance = jnp.min(jnp.stack([distances[side] for side in sides]), axis=0)
    return jnp.where(
        distance < width, sigma_max * ((width - distance) / width) ** 3, 0.0
    )

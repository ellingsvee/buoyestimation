from dataclasses import dataclass

import jax
import jax.numpy as jnp
import numpy as np
from jax import Array

from buoybayesianinference.wacuba.grid import Grid


@jax.tree_util.register_dataclass
@dataclass(frozen=True)
class DtN:
    flat_factor: Array
    t_matrix: Array
    rows: Array
    cols: Array
    recon_factor: Array


def _active_modes(grid: Grid, k_cutoff: float) -> tuple[np.ndarray, np.ndarray]:
    k = np.asarray(grid.wavenumber_modulus)
    mask = k < k_cutoff
    mask[0, 0] = False
    return np.nonzero(mask)


def precompute_dtn(
    grid: Grid, depth: Array, k_cutoff: float, batch_size: int = 64
) -> DtN:
    kx, ky = grid.wavenumbers
    k = grid.wavenumber_modulus.at[0, 0].set(1.0)
    h = jnp.mean(depth)
    flat_factor = (k * jnp.tanh(k * h)).at[0, 0].set(0.0)
    rows, cols = (jnp.asarray(index) for index in _active_modes(grid, k_cutoff))
    kx_active, ky_active, k_active = kx[rows, cols], ky[rows, cols], k[rows, cols]
    relief = depth - h

    def column(j: Array) -> tuple[Array, Array]:
        kj = k_active[j]
        fft_a = jnp.fft.fft2(jnp.sinh(kj * relief) / jnp.cosh(kj * h))
        fft_b = jnp.fft.fft2(jnp.cosh(kj * depth) / jnp.cosh(kj * h) ** 2)
        shift = ((rows - rows[j]) % grid.ny, (cols - cols[j]) % grid.nx)
        l_dot_k = kx_active * kx_active[j] + ky_active * ky_active[j]
        return 1j * (l_dot_k / kj) * fft_a[shift], 1j * (l_dot_k / kj**2) * fft_b[shift]

    if rows.size == 0:
        return DtN(flat_factor, jnp.zeros((0, 0), complex), rows, cols, jnp.zeros(0))
    columns_a, columns_b = jax.lax.map(
        column, jnp.arange(rows.size), batch_size=batch_size
    )
    return DtN(
        flat_factor=flat_factor,
        t_matrix=jnp.linalg.solve(columns_b.T, columns_a.T),
        rows=rows,
        cols=cols,
        recon_factor=1.0 / jnp.cosh(k_active * h) ** 2,
    )


def flat_dtn(grid: Grid, depth: float) -> DtN:
    return precompute_dtn(grid, jnp.full((grid.ny, grid.nx), depth), k_cutoff=0.0)


def apply_dtn(dtn: DtN, phi: Array) -> Array:
    phi_hat = jnp.fft.fft2(phi)
    correction = (dtn.t_matrix @ phi_hat[dtn.rows, dtn.cols]) * dtn.recon_factor
    g_hat = (phi_hat * dtn.flat_factor).at[dtn.rows, dtn.cols].add(correction)
    return jnp.real(jnp.fft.ifft2(g_hat))

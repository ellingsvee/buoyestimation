"""
This describes what the "states" in the SSM actually are/contain.

band_modes keeps the FFT-grid wavevectors that fall inside the band. For each one it stores:
- kx, ky: the wavevector.
- sigma: the frequency omega(k).
- scale = sqrt(F(k) * Delta k): the prior standard deviation from JONSWAP.

State layout. Each mode has a real part a and an imaginary part b, so x = [a; b] and its length is 2 * n_modes. The complex amplitude is u = scale * (a + ib) (amplitudes).
"""

from dataclasses import dataclass, field

import jax
import jax.numpy as jnp
import numpy as np
from jax import Array

from buoyestimation.prior import (
    Band,
    WaveSpectrum,
    in_band,
    intrinsic_frequency,
    wavenumber_spectrum,
)
from buoyestimation.wacuba import GRAVITY, Grid


@jax.tree_util.register_dataclass
@dataclass(frozen=True)
class Modes:
    grid: Grid = field(metadata=dict(static=True))
    rows: Array
    cols: Array
    kx: Array
    ky: Array
    sigma: Array
    scale: Array

    @property
    def n_modes(self) -> int:
        return self.rows.shape[0]

    @property
    def dim(self) -> int:
        return 2 * self.n_modes


def band_modes(grid: Grid, spectrum: WaveSpectrum, band: Band) -> Modes:
    kx, ky = (np.asarray(a) for a in grid.wavenumbers)
    rows, cols = np.nonzero(np.asarray(in_band(band, spectrum, kx, ky)))
    kx, ky = jnp.asarray(kx[rows, cols]), jnp.asarray(ky[rows, cols])
    density = wavenumber_spectrum(spectrum, kx, ky)
    return Modes(
        grid=grid,
        rows=jnp.asarray(rows),
        cols=jnp.asarray(cols),
        kx=kx,
        ky=ky,
        sigma=intrinsic_frequency(jnp.hypot(kx, ky), spectrum.depth),
        scale=jnp.sqrt(density * grid.wavenumber_cell),
    )


def amplitudes(modes: Modes, x: Array) -> Array:
    a, b = jnp.split(x, 2)
    return modes.scale * (a + 1j * b)


def _field(modes: Modes, coefficients: Array) -> Array:
    g = modes.grid
    n = g.nx * g.ny
    full = jnp.zeros((g.ny, g.nx), complex)
    full = full.at[modes.rows, modes.cols].set(0.5 * n * coefficients)
    full = full.at[(-modes.rows) % g.ny, (-modes.cols) % g.nx].set(
        0.5 * n * jnp.conj(coefficients)
    )
    return jnp.real(jnp.fft.ifft2(full))


def synthesize(modes: Modes, x: Array) -> tuple[Array, Array]:
    """
    state -> fields.
    It places u on the FFT grid along with its conjugate (so the inverse FFT gives a real field), then inverse-FFTs to get eta.
    It also returns the velocity potential phi = −i·g/sigma * u. That is the linear-wave relation for a wave travelling in the direction of k, so each mode is a wave moving one way only.
    """

    u = amplitudes(modes, x)
    return _field(modes, u), _field(modes, -1j * GRAVITY / modes.sigma * u)


def project(modes: Modes, eta: Array, phi: Array) -> Array:
    """
    fields → state (the "inverse" of the synthesize).
    """
    g = modes.grid
    n = g.nx * g.ny
    eta_hat = jnp.fft.fft2(eta)[modes.rows, modes.cols] / n
    phi_hat = jnp.fft.fft2(phi)[modes.rows, modes.cols] / n
    u = (eta_hat + 1j * modes.sigma / GRAVITY * phi_hat) / modes.scale
    return jnp.concatenate([u.real, u.imag])


def _plane_waves(modes: Modes, points: Array, weight: Array) -> Array:
    phase = points[:, :1] * modes.kx + points[:, 1:] * modes.ky
    return jnp.concatenate([weight * jnp.cos(phase), -weight * jnp.sin(phase)], axis=1)


def elevation_rows(modes: Modes, points: Array) -> Array:
    """
    Evaluate eta at arbitrary points as a linear function of x.
    """
    return _plane_waves(modes, points, modes.scale)


def velocity_rows(modes: Modes, points: Array) -> tuple[Array, Array]:
    """
    Evaluate the horizontal orbital velocity u = g*k*scale/sigma at arbitrary points as a linear function of x.
    """
    gain = GRAVITY * modes.scale / modes.sigma
    return (
        _plane_waves(modes, points, gain * modes.kx),
        _plane_waves(modes, points, gain * modes.ky),
    )


def displacement_rows(modes: Modes, points: Array) -> tuple[Array, Array]:
    gain = GRAVITY * modes.scale / modes.sigma**2
    phase = points[:, :1] * modes.kx + points[:, 1:] * modes.ky

    def rows(weight: Array) -> Array:
        return jnp.concatenate(
            [-weight * jnp.sin(phase), -weight * jnp.cos(phase)], axis=1
        )

    return rows(gain * modes.kx), rows(gain * modes.ky)

from dataclasses import dataclass, field

import jax
import jax.numpy as jnp
from jax import Array

from buoyestimation.prior import (
    Band,
    WaveSpectrum,
    in_band,
    intrinsic_frequency,
    wavenumber_spectrum,
)
from buoyestimation.wacuba import (
    GRAVITY,
    Grid,
    WaveModel,
    apply_dtn,
    interpolate,
    rhs,
)

type CoupledState = tuple[Array, Array, Array]


@jax.tree_util.register_dataclass
@dataclass(frozen=True)
class TruthRecord:
    eta: Array
    positions: Array
    elevations: Array


@dataclass(frozen=True)
class Recording:
    dt: float
    steps_per_record: int
    n_records: int
    window: tuple[slice, slice] = field(default=(slice(None), slice(None)))
    vertical_stokes: bool = False


def sample_initial_condition(
    grid: Grid, spectrum: WaveSpectrum, key: Array, support: Band | None = None
) -> tuple[Array, Array]:
    kx, ky = grid.wavenumbers
    k = jnp.hypot(kx, ky)
    density = wavenumber_spectrum(spectrum, kx, ky) * in_band(support, spectrum, kx, ky)
    variance = 2 * density * grid.wavenumber_cell
    real, imag = jax.random.normal(key, (2, grid.ny, grid.nx))
    amplitudes = jnp.sqrt(variance / 2) * (real + 1j * imag)
    sigma = intrinsic_frequency(jnp.where(k > 0, k, 1.0), spectrum.depth)
    n = grid.nx * grid.ny
    eta = jnp.real(n * jnp.fft.ifft2(amplitudes))
    phi = jnp.real(n * jnp.fft.ifft2(-1j * GRAVITY / sigma * amplitudes))
    return eta, phi


def drift_velocity(
    model: WaveModel, eta: Array, phi: Array, points: Array, vertical: bool
) -> Array:
    kx, ky = model.grid.wavenumbers
    phi_hat = jnp.fft.fft2(phi)
    vertical_hat = jnp.fft.fft2(apply_dtn(model.dtn, phi))
    fields = jnp.stack(
        [
            1j * kx * phi_hat + jnp.fft.fft2(model.environment.ux),
            1j * ky * phi_hat + jnp.fft.fft2(model.environment.uy),
        ]
    )
    shear = jnp.stack([1j * kx * vertical_hat, 1j * ky * vertical_hat])

    def at(f: Array) -> Array:
        return interpolate(model.grid, f, points)

    horizontal = jax.vmap(at, out_axes=1)(fields)
    if not vertical:
        return horizontal
    surface = interpolate(model.grid, jnp.fft.fft2(eta), points)
    return horizontal + surface[:, None] * jax.vmap(at, out_axes=1)(shear)


def coupled_rhs(
    model: WaveModel, state: CoupledState, vertical: bool
) -> CoupledState:
    eta, phi, points = state
    return (*rhs(model, eta, phi), drift_velocity(model, eta, phi, points, vertical))


def coupled_rk4_step(
    model: WaveModel, dt: float, state: CoupledState, vertical: bool
) -> CoupledState:
    def shifted(slope: CoupledState, scale: float) -> CoupledState:
        moved = jax.tree.map(lambda s, d: s + scale * dt * d, state, slope)
        return coupled_rhs(model, moved, vertical)

    k1 = coupled_rhs(model, state, vertical)
    k2 = shifted(k1, 0.5)
    k3 = shifted(k2, 0.5)
    k4 = shifted(k3, 1.0)
    return jax.tree.map(
        lambda s, a, b, c, d: s + dt / 6 * (a + 2 * b + 2 * c + d),
        state,
        k1,
        k2,
        k3,
        k4,
    )


@jax.jit(static_argnames="recording")
def simulate_truth(
    model: WaveModel, eta: Array, phi: Array, buoys: Array, recording: Recording
) -> TruthRecord:
    def advance(state: CoupledState, _: None) -> tuple[CoupledState, TruthRecord]:
        eta, phi, points = state
        observed = TruthRecord(
            eta[recording.window],
            points,
            interpolate(model.grid, jnp.fft.fft2(eta), points),
        )
        new = jax.lax.fori_loop(
            0,
            recording.steps_per_record,
            lambda _, s: coupled_rk4_step(
                model, recording.dt, s, recording.vertical_stokes
            ),
            state,
        )
        return new, observed

    _, records = jax.lax.scan(
        advance, (eta, phi, buoys), None, length=recording.n_records
    )
    return records


def deploy_swarm(
    center: tuple[float, float], radius: float, n_buoys: int, key: Array
) -> Array:
    radius_key, angle_key = jax.random.split(key)
    r = radius * jnp.sqrt(jax.random.uniform(radius_key, (n_buoys,)))
    theta = 2 * jnp.pi * jax.random.uniform(angle_key, (n_buoys,))
    return jnp.stack(
        [center[0] + r * jnp.cos(theta), center[1] + r * jnp.sin(theta)], axis=1
    )


def add_noise(values: Array, std: float, key: Array) -> Array:
    return values + std * jax.random.normal(key, values.shape)

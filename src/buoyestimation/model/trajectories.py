from collections.abc import Callable
from dataclasses import dataclass, field
from math import factorial

import jax
import jax.numpy as jnp
import numpy as np
from jax import Array
from jax.scipy.linalg import expm

from buoyestimation.model.current import CurrentModel
from buoyestimation.model.dynamics import Dynamics, discretize, generator
from buoyestimation.model.modes import Modes, velocity_rows
from buoyestimation.prior import (
    VARIANCE_QUADRATURE,
    Band,
    WaveSpectrum,
    in_band,
    intrinsic_frequency,
    polar_quadrature,
)
from buoyestimation.wacuba import GRAVITY, Grid, interpolate


@jax.tree_util.register_dataclass
@dataclass(frozen=True)
class TimeQuadrature:
    nodes: Array
    weights: Array
    dt: float = field(metadata=dict(static=True))

    @property
    def n_nodes(self) -> int:
        return self.nodes.shape[0]


@jax.tree_util.register_dataclass
@dataclass(frozen=True)
class Track:
    quadrature: TimeQuadrature
    positions: Array
    velocity: Array
    base_current: Array
    current: Array
    drift: Array

    @property
    def n_buoys(self) -> int:
        return self.positions.shape[1] // 2


@jax.tree_util.register_dataclass
@dataclass(frozen=True)
class StepMoments:
    step: Array
    noise: Array
    propagators: Array
    with_end: Array
    between: Array


@jax.tree_util.register_dataclass
@dataclass(frozen=True)
class Increments:
    wave: Array
    offset: Array
    cross: Array
    noise: Array


def gauss_legendre(n_nodes: int, dt: float) -> TimeQuadrature:
    nodes, weights = np.polynomial.legendre.leggauss(n_nodes)
    return TimeQuadrature(
        jnp.asarray(dt * (nodes + 1) / 2), jnp.asarray(dt * weights / 2), dt
    )


def gauss_legendre_error(n_nodes: int, phase: float) -> float:
    n = n_nodes
    return phase ** (2 * n) * factorial(n) ** 4 / ((2 * n + 1) * factorial(2 * n) ** 3)


def node_count(frequency: float, dt: float, tolerance: float) -> int:
    n_nodes = 1
    while gauss_legendre_error(n_nodes, frequency * dt) > tolerance:
        n_nodes += 1
    return n_nodes


def encounter_frequency(modes: Modes, positions: Array, dt: float) -> float:
    chords = np.linalg.norm(np.diff(np.asarray(positions), axis=0), axis=-1)
    k = np.hypot(np.asarray(modes.kx), np.asarray(modes.ky))
    return float(np.max(np.asarray(modes.sigma)) + np.max(k) * np.max(chords) / dt)


def components(vectors: Array) -> Array:
    return jnp.concatenate([vectors[..., 0], vectors[..., 1]], axis=-1)


def chord_points(positions: Array, quadrature: TimeQuadrature) -> Array:
    start, end = positions[:-1], positions[1:]
    fraction = (quadrature.nodes / quadrature.dt)[None, :, None, None]
    return start[:, None] + fraction * (end - start)[:, None]


def current_at(grid: Grid, ux: Array, uy: Array, points: Array) -> Array:
    flat = points.reshape(-1, 2)
    values = jnp.stack(
        [
            interpolate(grid, jnp.fft.fft2(ux), flat),
            interpolate(grid, jnp.fft.fft2(uy), flat),
        ],
        axis=-1,
    )
    return values.reshape(points.shape)


def stokes_velocity(kx: Array, ky: Array, variance: Array, sigma: Array) -> Array:
    speed = GRAVITY * jnp.hypot(kx, ky) / sigma
    return (variance * speed**2 / sigma)[:, None] * jnp.stack([kx, ky], axis=-1)


def captured_fraction(sigma: Array, quadrature: TimeQuadrature) -> Array:
    s, dt = quadrature.nodes, quadrature.dt
    phase = sigma[:, None]
    correlation = (1 - s / dt) * jnp.cos(phase * s) + (s / dt) * jnp.cos(
        phase * (dt - s)
    )
    return correlation @ quadrature.weights / dt


def resolved_drift(modes: Modes, quadrature: TimeQuadrature) -> Array:
    missed = 1 - captured_fraction(modes.sigma, quadrature)
    return missed @ stokes_velocity(modes.kx, modes.ky, modes.scale**2, modes.sigma)


def vertical_stokes_velocity(
    kx: Array, ky: Array, variance: Array, sigma: Array
) -> Array:
    return (variance * sigma)[:, None] * jnp.stack([kx, ky], axis=-1)


def _spectral_drift(
    spectrum: WaveSpectrum,
    support: Band | None,
    velocity: Callable[[Array, Array, Array, Array], Array],
    exclude: Band | None = None,
) -> Array:
    quadrature = polar_quadrature(spectrum, *VARIANCE_QUADRATURE, support)
    weight = quadrature.weight
    if exclude is not None:
        weight = weight * ~in_band(exclude, spectrum, quadrature.kx, quadrature.ky)
    sigma = intrinsic_frequency(jnp.hypot(quadrature.kx, quadrature.ky), spectrum.depth)
    return jnp.sum(velocity(quadrature.kx, quadrature.ky, weight, sigma), axis=0)


def unresolved_drift(
    band: Band, spectrum: WaveSpectrum, support: Band | None = None
) -> Array:
    return _spectral_drift(spectrum, support, stokes_velocity, exclude=band)


def vertical_drift(spectrum: WaveSpectrum, support: Band | None = None) -> Array:
    return _spectral_drift(spectrum, support, vertical_stokes_velocity)


def stokes_drift(
    modes: Modes,
    band: Band,
    spectrum: WaveSpectrum,
    quadrature: TimeQuadrature,
    support: Band | None = None,
    vertical: bool = False,
) -> Array:
    horizontal = resolved_drift(modes, quadrature) + unresolved_drift(
        band, spectrum, support
    )
    return horizontal + vertical_drift(spectrum, support) if vertical else horizontal


def build_track(
    modes: Modes,
    current: CurrentModel,
    positions: Array,
    quadrature: TimeQuadrature,
    drift: Array,
) -> Track:
    points = chord_points(positions, quadrature)

    def rows(buoy_points: Array) -> Array:
        return jnp.concatenate(velocity_rows(modes, buoy_points))

    def integrated(ux: Array, uy: Array) -> Array:
        velocity = current_at(modes.grid, ux, uy, points)
        return components(jnp.einsum("kjbc,j->kbc", velocity, quadrature.weights))

    basis = jax.lax.map(lambda field: integrated(*field), (current.ux, current.uy))
    return Track(
        quadrature=quadrature,
        positions=components(positions),
        velocity=jax.vmap(jax.vmap(rows))(points),
        base_current=integrated(current.base_ux, current.base_uy),
        current=jnp.moveaxis(basis, 0, -1),
        drift=drift,
    )


def step_moments(
    drift: Array, diffusion: Array, quadrature: TimeQuadrature
) -> StepMoments:
    n_nodes = quadrature.n_nodes
    times = jnp.append(quadrature.nodes, quadrature.dt)
    propagators, noises = jax.vmap(lambda t: discretize(drift, diffusion, t))(times)

    def covariance(i: int, j: int) -> Array:
        if i < j:
            return covariance(j, i).T
        return expm((times[i] - times[j]) * drift) @ noises[j]

    nodes = range(n_nodes)
    return StepMoments(
        step=propagators[n_nodes],
        noise=noises[n_nodes],
        propagators=propagators[:n_nodes],
        with_end=jnp.stack([covariance(j, n_nodes) for j in nodes]),
        between=jnp.stack(
            [jnp.stack([covariance(i, j) for j in nodes]) for i in nodes]
        ),
    )


def wave_step_moments(track: Track, dynamics: Dynamics, beta: Array) -> StepMoments:
    assert track.quadrature.dt == dynamics.dt
    return step_moments(
        generator(dynamics, beta), dynamics.sponge.emission, track.quadrature
    )


def increments(track: Track, moments: StepMoments, beta: Array) -> Increments:
    weighted = track.quadrature.weights[None, :, None, None] * track.velocity
    spread = jnp.einsum("kird,ijde->kjre", weighted, moments.between)
    noise = jnp.einsum("kjre,kjse->krs", spread, weighted)
    return Increments(
        wave=jnp.einsum("kjrd,jde->kre", weighted, moments.propagators),
        offset=track.base_current
        + track.current @ beta
        + track.quadrature.dt * jnp.repeat(track.drift, track.n_buoys),
        cross=jnp.einsum("kjrd,jde->kre", weighted, moments.with_end),
        noise=0.5 * (noise + jnp.swapaxes(noise, 1, 2)),
    )


def joint_step(
    moments: StepMoments, increments: Increments, k: int
) -> tuple[Array, Array, Array]:
    dim, n_positions = moments.step.shape[0], increments.offset.shape[1]
    cross = increments.cross[k]
    transition = jnp.block(
        [
            [moments.step, jnp.zeros((dim, n_positions))],
            [increments.wave[k], jnp.eye(n_positions)],
        ]
    )
    covariance = jnp.block([[moments.noise, cross.T], [cross, increments.noise[k]]])
    offset = jnp.concatenate([jnp.zeros(dim), increments.offset[k]])
    return transition, covariance, offset

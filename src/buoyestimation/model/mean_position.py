from dataclasses import dataclass, field

import jax
import jax.numpy as jnp
import numpy as np
from jax import Array

from buoyestimation.model.current import CurrentModel, components, current_at
from buoyestimation.model.modes import Modes, displacement_rows, elevation_rows


@jax.tree_util.register_dataclass
@dataclass(frozen=True)
class MeanTrack:
    reference: Array
    elevation: Array
    displacement: Array
    base_current: Array
    current: Array
    drift: Array
    dt: float = field(metadata=dict(static=True))

    @property
    def n_buoys(self) -> int:
        return self.reference.shape[1]


def smoothing_matrix(n_times: int, dt: float, bandwidth: float) -> np.ndarray:
    times = dt * np.arange(n_times)
    lag = times[None, :] - times[:, None]
    weight = np.exp(-0.5 * (lag / bandwidth) ** 2)
    s0, s1, s2 = (np.sum(weight * lag**p, axis=1, keepdims=True) for p in range(3))
    return weight * (s2 - s1 * lag) / (s0 * s2 - s1**2)


def reference_track(positions: Array, dt: float, bandwidth: float) -> Array:
    matrix = jnp.asarray(smoothing_matrix(positions.shape[0], dt, bandwidth))
    return jnp.einsum("ts,snc->tnc", matrix, positions)


def stacked_displacement_rows(modes: Modes, points: Array) -> Array:
    return jnp.concatenate(displacement_rows(modes, points))


def build_mean_track(
    modes: Modes,
    current: CurrentModel,
    positions: Array,
    dt: float,
    bandwidth: float,
    drift: Array,
) -> MeanTrack:
    reference = reference_track(positions, dt, bandwidth)

    def stepped(ux: Array, uy: Array) -> Array:
        velocity = components(current_at(modes.grid, ux, uy, reference))
        return 0.5 * dt * (velocity[:-1] + velocity[1:])

    basis = jax.lax.map(lambda f: stepped(*f), (current.ux, current.uy))
    return MeanTrack(
        reference=reference,
        elevation=jax.vmap(lambda p: elevation_rows(modes, p))(reference),
        displacement=jax.vmap(lambda p: stacked_displacement_rows(modes, p))(
            reference
        ),
        base_current=stepped(current.base_ux, current.base_uy),
        current=jnp.moveaxis(basis, 0, -1),
        drift=drift,
        dt=dt,
    )


def mean_offsets(track: MeanTrack, beta: Array) -> Array:
    stokes = track.dt * jnp.repeat(track.drift, track.n_buoys)
    return track.base_current + track.current @ beta + stokes

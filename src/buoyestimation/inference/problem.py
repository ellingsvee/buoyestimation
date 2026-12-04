from dataclasses import dataclass, replace
from typing import TYPE_CHECKING

import jax
import jax.numpy as jnp
from jax import Array

from buoyestimation.model import Dynamics, Unresolved, components

if TYPE_CHECKING:
    from buoyestimation.inference.chord import ChordBuoys
    from buoyestimation.model import MeanTrack


@jax.tree_util.register_dataclass
@dataclass(frozen=True)
class Measurements:
    elevation: Array
    positions: Array

    @property
    def n_buoys(self) -> int:
        return self.elevation.shape[1]


@jax.tree_util.register_dataclass
@dataclass(frozen=True)
class Noise:
    elevation: Array
    position: Array
    drift: Array | float = 0.0


@jax.tree_util.register_dataclass
@dataclass(frozen=True)
class Problem:
    dynamics: Dynamics
    buoys: "ChordBuoys | MeanTrack"
    measurements: Measurements
    noise: Noise

    @property
    def n_steps(self) -> int:
        return self.measurements.elevation.shape[0] - 1

    @property
    def n_coefficients(self) -> int:
        return self.dynamics.current_effects.shape[0]

    @property
    def wave_dim(self) -> int:
        return self.dynamics.base.shape[0]


def float32[T](tree: T) -> T:
    def convert(leaf: Array) -> Array:
        leaf = jnp.asarray(leaf)
        floating = jnp.issubdtype(leaf.dtype, jnp.floating)
        return leaf.astype(jnp.float32) if floating else leaf

    return jax.tree.map(convert, tree)


def with_unresolved(noise: Noise, waves: Unresolved) -> Noise:
    return replace(
        noise,
        elevation=noise.elevation + waves.elevation,
        position=noise.position + waves.displacement,
    )


def scaled_noise(problem: Problem, log_factors: Array) -> Problem:
    if log_factors.size == 0:
        return problem
    factors = jnp.exp(log_factors)
    noise = problem.noise
    noise = Noise(
        noise.elevation * factors[0],
        noise.position * factors[1],
        noise.drift * factors[2] if factors.size > 2 else noise.drift,
    )
    return replace(problem, noise=noise)


def elevation_noise(problem: Problem) -> Array:
    return problem.noise.elevation * jnp.eye(problem.measurements.n_buoys)


def position_noise(problem: Problem) -> Array:
    return jnp.kron(problem.noise.position, jnp.eye(problem.measurements.n_buoys))


def stacked_positions(problem: Problem) -> Array:
    return components(problem.measurements.positions)

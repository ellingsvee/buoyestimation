from dataclasses import dataclass, replace

import jax
import jax.numpy as jnp
from jax import Array
from jax.scipy.linalg import block_diag

from buoyestimation.inference.kalman import (
    Gaussian,
    LinearGaussian,
    Measurement,
    StateSpace,
)
from buoyestimation.model import (
    CurrentModel,
    Dynamics,
    Modes,
    TimeQuadrature,
    Track,
    Unresolved,
    build_track,
    components,
    increments,
    joint_step,
    wave_step_moments,
)
from buoyestimation.model.observations import elevation_operator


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


@jax.tree_util.register_dataclass
@dataclass(frozen=True)
class Problem:
    dynamics: Dynamics
    track: Track
    elevation_rows: Array
    measurements: Measurements
    noise: Noise

    @property
    def n_steps(self) -> int:
        return self.measurements.elevation.shape[0] - 1

    @property
    def n_coefficients(self) -> int:
        return self.dynamics.current_effects.shape[0]


def float32[T](tree: T) -> T:
    def convert(leaf: Array) -> Array:
        leaf = jnp.asarray(leaf)
        floating = jnp.issubdtype(leaf.dtype, jnp.floating)
        return leaf.astype(jnp.float32) if floating else leaf

    return jax.tree.map(convert, tree)


def build_problem(
    modes: Modes,
    dynamics: Dynamics,
    current: CurrentModel,
    measurements: Measurements,
    noise: Noise,
    quadrature: TimeQuadrature,
    drift: Array,
) -> Problem:
    positions = measurements.positions
    return Problem(
        dynamics=float32(dynamics),
        track=float32(build_track(modes, current, positions, quadrature, drift)),
        elevation_rows=elevation_operator(modes, positions),
        measurements=measurements,
        noise=noise,
    )


def with_unresolved(noise: Noise, waves: Unresolved) -> Noise:
    return Noise(noise.elevation + waves.elevation, noise.position + waves.displacement)


NOISE_PARAMETERS = 2


def scaled_noise(problem: Problem, log_factors: Array) -> Problem:
    if log_factors.size == 0:
        return problem
    factors = jnp.exp(log_factors)
    noise = Noise(
        problem.noise.elevation * factors[0], problem.noise.position * factors[1]
    )
    return replace(problem, noise=noise)


def elevation_noise(problem: Problem) -> Array:
    return problem.noise.elevation * jnp.eye(problem.measurements.n_buoys)


def position_noise(problem: Problem) -> Array:
    return jnp.kron(problem.noise.position, jnp.eye(problem.measurements.n_buoys))


def stacked_positions(problem: Problem) -> Array:
    return components(problem.measurements.positions)


def initial_belief(problem: Problem) -> Gaussian:
    dim = problem.elevation_rows.shape[-1]
    return Gaussian(
        jnp.concatenate([jnp.zeros(dim), stacked_positions(problem)[0]]),
        block_diag(jnp.eye(dim), position_noise(problem)),
    )


def elevation_measurement(problem: Problem) -> Measurement:
    rows = problem.elevation_rows[0]
    n_positions = 2 * problem.measurements.n_buoys
    return Measurement(
        LinearGaussian(
            jnp.pad(rows, ((0, 0), (0, n_positions))),
            jnp.zeros(rows.shape[0]),
            elevation_noise(problem),
        ),
        problem.measurements.elevation[0],
    )


def record_measurement(problem: Problem, k: Array) -> Measurement:
    rows = problem.elevation_rows[k]
    positions = stacked_positions(problem)[k]
    return Measurement(
        LinearGaussian(
            block_diag(rows, jnp.eye(positions.size)),
            jnp.zeros(rows.shape[0] + positions.size),
            block_diag(elevation_noise(problem), position_noise(problem)),
        ),
        jnp.concatenate([problem.measurements.elevation[k], positions]),
    )


def state_space(problem: Problem, beta: Array) -> StateSpace:
    beta = beta.astype(jnp.float32)
    moments = wave_step_moments(problem.track, problem.dynamics, beta)
    moments, steps = float32((moments, increments(problem.track, moments, beta)))

    def step(k: Array) -> tuple[LinearGaussian, Measurement]:
        matrix, noise, offset = joint_step(moments, steps, k)
        transition = LinearGaussian(matrix, offset, noise)
        return float32((transition, record_measurement(problem, k + 1)))

    return StateSpace(
        prior=float32(initial_belief(problem)),
        first=float32(elevation_measurement(problem)),
        step=step,
        n_steps=problem.n_steps,
    )

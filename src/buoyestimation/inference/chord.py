from dataclasses import dataclass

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
from buoyestimation.inference.problem import (
    Measurements,
    Noise,
    Problem,
    elevation_noise,
    float32,
    position_noise,
    stacked_positions,
)
from buoyestimation.model import (
    ChordTrack,
    CurrentModel,
    Dynamics,
    Modes,
    TimeQuadrature,
    build_chord_track,
    increments,
    joint_step,
    wave_step_moments,
)
from buoyestimation.model.observations import elevation_operator

CHORD_NOISE_PARAMETERS = 2


@jax.tree_util.register_dataclass
@dataclass(frozen=True)
class ChordBuoys:
    track: ChordTrack
    elevation_rows: Array


def chord_problem(
    modes: Modes,
    dynamics: Dynamics,
    current: CurrentModel,
    measurements: Measurements,
    noise: Noise,
    quadrature: TimeQuadrature,
    drift: Array,
) -> Problem:
    positions = measurements.positions
    track = build_chord_track(modes, current, positions, quadrature, drift)
    return Problem(
        dynamics=float32(dynamics),
        buoys=ChordBuoys(float32(track), elevation_operator(modes, positions)),
        measurements=measurements,
        noise=noise,
    )


def initial_belief(problem: Problem) -> Gaussian:
    dim = problem.wave_dim
    return Gaussian(
        jnp.concatenate([jnp.zeros(dim), stacked_positions(problem)[0]]),
        block_diag(jnp.eye(dim), position_noise(problem)),
    )


def elevation_measurement(problem: Problem) -> Measurement:
    rows = problem.buoys.elevation_rows[0]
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
    rows = problem.buoys.elevation_rows[k]
    positions = stacked_positions(problem)[k]
    return Measurement(
        LinearGaussian(
            block_diag(rows, jnp.eye(positions.size)),
            jnp.zeros(rows.shape[0] + positions.size),
            block_diag(elevation_noise(problem), position_noise(problem)),
        ),
        jnp.concatenate([problem.measurements.elevation[k], positions]),
    )


def chord_state_space(problem: Problem, beta: Array) -> StateSpace:
    beta = beta.astype(jnp.float32)
    track = problem.buoys.track
    moments = wave_step_moments(track, problem.dynamics, beta)
    moments, steps = float32((moments, increments(track, moments, beta)))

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


def chord_position_rows(problem: Problem, k: Array) -> Array:
    n_positions = 2 * problem.measurements.n_buoys
    return jnp.eye(n_positions, problem.wave_dim + n_positions, problem.wave_dim)

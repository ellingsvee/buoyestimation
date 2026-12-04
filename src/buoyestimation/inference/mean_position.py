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
    CurrentModel,
    Dynamics,
    Modes,
    build_mean_track,
    mean_offsets,
    transition,
)

MEAN_NOISE_PARAMETERS = 3


def mean_problem(
    modes: Modes,
    dynamics: Dynamics,
    current: CurrentModel,
    measurements: Measurements,
    noise: Noise,
    bandwidth: float,
    drift: Array,
) -> Problem:
    track = build_mean_track(
        modes, current, measurements.positions, dynamics.dt, bandwidth, drift
    )
    return Problem(
        dynamics=float32(dynamics),
        buoys=float32(track),
        measurements=measurements,
        noise=noise,
    )


def initial_belief(problem: Problem) -> Gaussian:
    dim = problem.wave_dim
    displacement = problem.buoys.displacement[0]
    return Gaussian(
        jnp.concatenate([jnp.zeros(dim), stacked_positions(problem)[0]]),
        jnp.block(
            [
                [jnp.eye(dim), -displacement.T],
                [-displacement, displacement @ displacement.T + position_noise(problem)],
            ]
        ),
    )


def elevation_measurement(problem: Problem) -> Measurement:
    rows = problem.buoys.elevation[0]
    n_positions = 2 * problem.measurements.n_buoys
    return Measurement(
        LinearGaussian(
            jnp.pad(rows, ((0, 0), (0, n_positions))),
            jnp.zeros(rows.shape[0]),
            elevation_noise(problem),
        ),
        problem.measurements.elevation[0],
    )


def observation_matrix(problem: Problem, k: Array) -> Array:
    rows = problem.buoys.elevation[k]
    displacement = problem.buoys.displacement[k]
    n_positions = displacement.shape[0]
    return jnp.block(
        [
            [rows, jnp.zeros((rows.shape[0], n_positions))],
            [displacement, jnp.eye(n_positions)],
        ]
    )


def record_measurement(problem: Problem, k: Array) -> Measurement:
    matrix = observation_matrix(problem, k)
    positions = stacked_positions(problem)[k]
    return Measurement(
        LinearGaussian(
            matrix,
            jnp.zeros(matrix.shape[0]),
            block_diag(elevation_noise(problem), position_noise(problem)),
        ),
        jnp.concatenate([problem.measurements.elevation[k], positions]),
    )


def mean_state_space(problem: Problem, beta: Array) -> StateSpace:
    beta = beta.astype(jnp.float32)
    track = problem.buoys
    step_matrix, wave_noise = float32(transition(problem.dynamics, beta))
    offsets = float32(mean_offsets(track, beta))
    n_positions = offsets.shape[1]
    matrix = block_diag(step_matrix, jnp.eye(n_positions))
    noise = block_diag(
        wave_noise, problem.noise.drift * track.dt * jnp.eye(n_positions)
    )
    dim = problem.wave_dim

    def step(k: Array) -> tuple[LinearGaussian, Measurement]:
        offset = jnp.concatenate([jnp.zeros(dim), offsets[k]])
        moved = LinearGaussian(matrix, offset, noise)
        return float32((moved, record_measurement(problem, k + 1)))

    return StateSpace(
        prior=float32(initial_belief(problem)),
        first=float32(elevation_measurement(problem)),
        step=step,
        n_steps=problem.n_steps,
    )


def mean_position_rows(problem: Problem, k: Array) -> Array:
    displacement = problem.buoys.displacement[k]
    return jnp.concatenate(
        [displacement, jnp.eye(displacement.shape[0])], axis=1
    )

import jax.numpy as jnp
from jax import Array

from buoyestimation.inference.kalman import (
    Gaussian,
    LinearGaussian,
    Measurement,
    StateSpace,
)
from buoyestimation.inference.problem import Problem, float32
from buoyestimation.model import transition


def measurement(problem: Problem, k: Array) -> Measurement:
    rows = problem.operator[k]
    n_buoys = rows.shape[0]
    return float32(
        Measurement(
            LinearGaussian(rows, jnp.zeros(n_buoys), problem.noise * jnp.eye(n_buoys)),
            problem.elevation[k],
        )
    )


def state_space(problem: Problem, beta: Array) -> StateSpace:
    dim = problem.wave_dim
    step_matrix, noise = float32(transition(problem.dynamics, beta.astype(jnp.float32)))
    moved = LinearGaussian(step_matrix, jnp.zeros(dim, jnp.float32), noise)

    def step(k: Array) -> tuple[LinearGaussian, Measurement]:
        return moved, measurement(problem, k + 1)

    return StateSpace(
        prior=Gaussian(jnp.zeros(dim, jnp.float32), jnp.eye(dim, dtype=jnp.float32)),
        first=measurement(problem, jnp.asarray(0)),
        step=step,
        n_steps=problem.n_steps,
    )

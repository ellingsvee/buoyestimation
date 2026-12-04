from dataclasses import dataclass

import jax
import jax.numpy as jnp
from jax import Array

from buoyestimation.inference.kalman import Gaussian, rts_smoother
from buoyestimation.inference.problem import Problem
from buoyestimation.inference.state_space import state_space


@jax.tree_util.register_dataclass
@dataclass(frozen=True)
class Marginals:
    mean: Array
    variance: Array


@jax.tree_util.register_dataclass
@dataclass(frozen=True)
class Reconstruction:
    field: Marginals
    points: Marginals | None
    log_likelihood: Array


def marginals(state: Gaussian, rows: Array) -> Marginals:
    return Marginals(rows @ state.mean, jnp.sum((rows @ state.cov) * rows, axis=-1))


@jax.jit
def reconstruct(
    problem: Problem,
    beta: Array,
    field_rows: Array,
    point_rows: Array | None = None,
) -> Reconstruction:
    def summarize(state: Gaussian, k: Array) -> tuple[Marginals, Marginals | None]:
        return (
            marginals(state, field_rows),
            None if point_rows is None else marginals(state, point_rows[k]),
        )

    summaries, log_likelihood = rts_smoother(state_space(problem, beta), summarize)
    return Reconstruction(*summaries, log_likelihood)

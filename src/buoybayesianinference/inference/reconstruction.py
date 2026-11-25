from dataclasses import dataclass

import jax
import jax.numpy as jnp
from jax import Array

from buoybayesianinference.inference.kalman import Gaussian, rts_smoother
from buoybayesianinference.inference.problem import Problem, state_space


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
    positions: Marginals
    log_likelihood: Array


def marginals(state: Gaussian, rows: Array) -> Marginals:
    return Marginals(rows @ state.mean, jnp.sum((rows @ state.cov) * rows, axis=-1))


def split(state: Gaussian, dim: int) -> tuple[Gaussian, Gaussian]:
    return (
        Gaussian(state.mean[:dim], state.cov[:dim, :dim]),
        Gaussian(state.mean[dim:], state.cov[dim:, dim:]),
    )


def vectors(values: Array) -> Array:
    return values.reshape(2, -1).T


@jax.jit
def reconstruct(
    problem: Problem,
    beta: Array,
    field_rows: Array,
    point_rows: Array | None = None,
) -> Reconstruction:
    space = state_space(problem, beta)
    dim = field_rows.shape[-1]

    def summarize(
        state: Gaussian, k: Array
    ) -> tuple[Marginals, Marginals | None, Marginals]:
        wave, position = split(state, dim)
        return (
            marginals(wave, field_rows),
            None if point_rows is None else marginals(wave, point_rows[k]),
            Marginals(vectors(position.mean), vectors(jnp.diagonal(position.cov))),
        )

    summaries, log_likelihood = rts_smoother(space, summarize)
    return Reconstruction(*summaries, log_likelihood)

from collections.abc import Callable
from dataclasses import dataclass
from functools import partial

import jax
import jax.numpy as jnp
from jax import Array
from jax.scipy.linalg import cho_factor, cho_solve


@jax.tree_util.register_dataclass
@dataclass(frozen=True)
class Gaussian:
    mean: Array
    cov: Array


@jax.tree_util.register_dataclass
@dataclass(frozen=True)
class StateSpace:
    transition: Array
    process_noise: Array
    observation: Array
    observation_noise: Array
    observations: Array
    trajectory_coupling: Array


def _symmetrize(matrix: Array) -> Array:
    return 0.5 * (matrix + matrix.T)


def predict(state: Gaussian, transition: Array, process_noise: Array) -> Gaussian:
    return Gaussian(
        transition @ state.mean,
        _symmetrize(transition @ state.cov @ transition.T + process_noise),
    )


def update(
    state: Gaussian, observation: Array, noise: Array, y: Array
) -> tuple[Gaussian, Array]:
    ph = state.cov @ observation.T
    factor = cho_factor(observation @ ph + noise, lower=True)
    residual = y - observation @ state.mean
    gain = cho_solve(factor, ph.T).T
    log_det = 2 * jnp.sum(jnp.log(jnp.diag(factor[0])))
    log_likelihood = -0.5 * (
        residual @ cho_solve(factor, residual) + log_det + y.size * jnp.log(2 * jnp.pi)
    )
    return (
        Gaussian(state.mean + gain @ residual, _symmetrize(state.cov - gain @ ph.T)),
        log_likelihood.astype(jnp.float64),
    )


def transition_at(model: StateSpace, k: Array) -> Array:
    start = model.transition.shape[0] - model.trajectory_coupling.shape[1]
    return model.transition.at[start:].add(model.trajectory_coupling[k])


def innovation_moments(model: StateSpace, prior: Gaussian) -> tuple[Array, Array]:
    def step(predicted: Gaussian, k: Array) -> tuple[Gaussian, tuple[Array, Array]]:
        new, _ = _filter_step(model, predicted, k)
        observation = model.observation[k]
        residual = model.observations[k] - observation @ predicted.mean
        covariance = _symmetrize(
            observation @ predicted.cov @ observation.T + model.observation_noise
        )
        return new, (residual, covariance)

    _, (residuals, covariances) = jax.lax.scan(
        step, prior, jnp.arange(model.observations.shape[0])
    )
    return residuals, covariances


def innovations(model: StateSpace, prior: Gaussian) -> tuple[Array, Array]:
    """
    The Kalman filter innovations, but return the residuals and covariances.
    """
    residuals, covariances = innovation_moments(model, prior)
    return residuals, jnp.diagonal(covariances, axis1=1, axis2=2)


def _filter_step(
    model: StateSpace, predicted: Gaussian, k: Array
) -> tuple[Gaussian, tuple[Gaussian, Array]]:
    filtered, term = update(
        predicted, model.observation[k], model.observation_noise, model.observations[k]
    )
    new = predict(filtered, transition_at(model, k), model.process_noise)
    return new, (filtered, term)


def _filter_steps(
    model: StateSpace,
    predicted: Gaussian,
    index: Array,
) -> tuple[Gaussian, tuple[Gaussian, Array]]:
    return jax.lax.scan(partial(_filter_step, model), predicted, index)


def log_likelihood(model: StateSpace, prior: Gaussian, segment: int) -> Array:
    n_steps = model.observations.shape[0]
    assert n_steps % segment == 0

    @jax.checkpoint
    def forward(predicted: Gaussian, segment_index: Array) -> tuple[Gaussian, Array]:
        new, (_, terms) = _filter_steps(model, predicted, segment_index)
        return new, jnp.sum(terms)

    _, terms = jax.lax.scan(forward, prior, jnp.arange(n_steps).reshape(-1, segment))
    return jnp.sum(terms)


def kalman_smoother(
    model: StateSpace,
    prior: Gaussian,
    summarize: Callable[[Gaussian, Array], object],
    segment: int,
) -> tuple[object, Array]:
    n_steps = model.observations.shape[0]
    n_segments = n_steps // segment
    assert n_segments * segment == n_steps
    index = jnp.arange(n_steps).reshape(n_segments, segment)

    def forward(
        predicted: Gaussian, segment_index: Array
    ) -> tuple[Gaussian, tuple[Gaussian, Array]]:
        new, (_, terms) = _filter_steps(model, predicted, segment_index)
        return new, (predicted, jnp.sum(terms))

    _, (checkpoints, terms) = jax.lax.scan(forward, prior, index)

    def smooth_step(
        smoothed: Gaussian, inputs: tuple[Gaussian, Array]
    ) -> tuple[Gaussian, object]:
        filtered, k = inputs
        is_last = k == n_steps - 1
        transition = transition_at(model, k)
        predicted = predict(filtered, transition, model.process_noise)
        factor = cho_factor(predicted.cov, lower=True)
        gain = cho_solve(factor, transition @ filtered.cov).T
        rts = Gaussian(
            filtered.mean + gain @ (smoothed.mean - predicted.mean),
            _symmetrize(filtered.cov + gain @ (smoothed.cov - predicted.cov) @ gain.T),
        )
        new = Gaussian(
            jnp.where(is_last, filtered.mean, rts.mean),
            jnp.where(is_last, filtered.cov, rts.cov),
        )
        return new, summarize(new, k)

    def backward(
        smoothed: Gaussian, inputs: tuple[Gaussian, Array]
    ) -> tuple[Gaussian, object]:
        checkpoint, segment_index = inputs
        _, (filtered, _) = _filter_steps(model, checkpoint, segment_index)
        return jax.lax.scan(
            smooth_step, smoothed, (filtered, segment_index), reverse=True
        )

    _, summaries = jax.lax.scan(backward, prior, (checkpoints, index), reverse=True)

    def flatten_segments(values: Array) -> Array:
        return values.reshape(n_steps, *values.shape[2:])

    return jax.tree.map(flatten_segments, summaries), jnp.sum(terms)

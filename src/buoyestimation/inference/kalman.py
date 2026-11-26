from collections.abc import Callable
from dataclasses import dataclass

import jax
import jax.numpy as jnp
from jax import Array
from jax.scipy.linalg import cho_factor, cho_solve

SEGMENT = 20


@jax.tree_util.register_dataclass
@dataclass(frozen=True)
class Gaussian:
    mean: Array
    cov: Array


@jax.tree_util.register_dataclass
@dataclass(frozen=True)
class LinearGaussian:
    matrix: Array
    offset: Array
    noise: Array


@jax.tree_util.register_dataclass
@dataclass(frozen=True)
class Measurement:
    model: LinearGaussian
    value: Array


@jax.tree_util.register_dataclass
@dataclass(frozen=True)
class Innovation:
    residual: Array
    cov: Array


@dataclass(frozen=True)
class StateSpace:
    prior: Gaussian
    first: Measurement
    step: Callable[[Array], tuple[LinearGaussian, Measurement]]
    n_steps: int


def symmetrize(matrix: Array) -> Array:
    return 0.5 * (matrix + matrix.T)


def predict(state: Gaussian, transition: LinearGaussian) -> Gaussian:
    a = transition.matrix
    return Gaussian(
        a @ state.mean + transition.offset,
        symmetrize(a @ state.cov @ a.T + transition.noise),
    )


def condition(state: Gaussian, measurement: Measurement) -> tuple[Gaussian, Innovation]:
    h = measurement.model.matrix
    residual = measurement.value - h @ state.mean - measurement.model.offset
    shared = state.cov @ h.T
    cov = symmetrize(h @ shared + measurement.model.noise)
    gain = cho_solve(cho_factor(cov, lower=True), shared.T).T
    posterior = Gaussian(
        state.mean + gain @ residual, symmetrize(state.cov - gain @ shared.T)
    )
    return posterior, Innovation(residual, cov)


def log_density(innovation: Innovation) -> Array:
    factor, _ = cho_factor(innovation.cov, lower=True)
    whitened = jax.scipy.linalg.solve_triangular(
        factor, innovation.residual, lower=True
    )
    log_det = 2 * jnp.sum(jnp.log(jnp.diag(factor)))
    size = innovation.residual.size
    return -0.5 * (whitened @ whitened + log_det + size * jnp.log(2 * jnp.pi))


def advance(
    space: StateSpace, state: Gaussian, k: Array
) -> tuple[Gaussian, Innovation]:
    transition, measurement = space.step(k)
    return condition(predict(state, transition), measurement)


def first_state(space: StateSpace) -> tuple[Gaussian, Innovation]:
    return condition(space.prior, space.first)


def innovations(space: StateSpace) -> tuple[Innovation, Innovation]:
    state, first = first_state(space)

    def step(state: Gaussian, k: Array) -> tuple[Gaussian, Innovation]:
        return advance(space, state, k)

    _, rest = jax.lax.scan(step, state, jnp.arange(space.n_steps))
    return first, rest


def segments(n_steps: int, segment: int) -> Array:
    n_segments = -(-n_steps // segment)
    return jnp.arange(n_segments * segment).reshape(n_segments, segment)


def within[T](n_steps: int, k: Array, new: T, old: T) -> T:
    return jax.tree.map(lambda a, b: jnp.where(k < n_steps, a, b), new, old)


def log_likelihood(space: StateSpace, segment: int = SEGMENT) -> Array:
    state, first = first_state(space)

    def step(state: Gaussian, k: Array) -> tuple[Gaussian, Array]:
        new, innovation = advance(space, state, k)
        term = jnp.where(k < space.n_steps, log_density(innovation), 0.0)
        return within(space.n_steps, k, new, state), term

    @jax.checkpoint
    def run(state: Gaussian, steps: Array) -> tuple[Gaussian, Array]:
        state, terms = jax.lax.scan(step, state, steps)
        return state, jnp.sum(terms)

    _, terms = jax.lax.scan(run, state, segments(space.n_steps, segment))
    return log_density(first) + jnp.sum(terms)


def smooth(filtered: Gaussian, transition: LinearGaussian, later: Gaussian) -> Gaussian:
    predicted = predict(filtered, transition)
    factor = cho_factor(predicted.cov, lower=True)
    gain = cho_solve(factor, transition.matrix @ filtered.cov).T
    return Gaussian(
        filtered.mean + gain @ (later.mean - predicted.mean),
        symmetrize(filtered.cov + gain @ (later.cov - predicted.cov) @ gain.T),
    )


def rts_smoother(
    space: StateSpace,
    summarize: Callable[[Gaussian, Array], object],
    segment: int = SEGMENT,
) -> tuple[object, Array]:
    n_steps = space.n_steps
    state, first = first_state(space)

    def step(state: Gaussian, k: Array) -> tuple[Gaussian, tuple[Gaussian, Array]]:
        new, innovation = advance(space, state, k)
        term = jnp.where(k < n_steps, log_density(innovation), 0.0)
        return within(n_steps, k, new, state), (state, term)

    def forward(
        state: Gaussian, steps: Array
    ) -> tuple[Gaussian, tuple[Gaussian, Array]]:
        new, (_, terms) = jax.lax.scan(step, state, steps)
        return new, (state, jnp.sum(terms))

    index = segments(n_steps, segment)
    last, (starts, terms) = jax.lax.scan(forward, state, index)

    def backward_step(
        later: Gaussian, inputs: tuple[Gaussian, Array]
    ) -> tuple[Gaussian, object]:
        filtered, k = inputs
        smoothed = within(n_steps, k, smooth(filtered, space.step(k)[0], later), later)
        return smoothed, summarize(smoothed, k)

    def backward(
        later: Gaussian, inputs: tuple[Gaussian, Array]
    ) -> tuple[Gaussian, object]:
        start, steps = inputs
        _, (filtered, _) = jax.lax.scan(step, start, steps)
        return jax.lax.scan(backward_step, later, (filtered, steps), reverse=True)

    _, summaries = jax.lax.scan(backward, last, (starts, index), reverse=True)

    def records(values: Array, final: Array) -> Array:
        flat = values.reshape(-1, *values.shape[2:])[:n_steps]
        return jnp.concatenate([flat, final[None]])

    summaries = jax.tree.map(records, summaries, summarize(last, jnp.asarray(n_steps)))
    return summaries, log_density(first) + jnp.sum(terms)

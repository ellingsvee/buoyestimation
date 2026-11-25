import jax
import jax.numpy as jnp
from jax import Array

from buoybayesianinference.inference.kalman import LinearGaussian, StateSpace


def draw(key: Array, mean: Array, cov: Array) -> Array:
    values, vectors = jnp.linalg.eigh(cov)
    root = vectors * jnp.sqrt(jnp.clip(values, 0.0))
    return mean + root @ jax.random.normal(key, mean.shape, mean.dtype)


def observe(key: Array, state: Array, model: LinearGaussian) -> Array:
    return draw(key, model.matrix @ state + model.offset, model.noise)


def sample(space: StateSpace, key: Array) -> tuple[Array, Array, Array]:
    prior_key, first_key, key = jax.random.split(key, 3)
    state = draw(prior_key, space.prior.mean, space.prior.cov)
    first = observe(first_key, state, space.first.model)

    def step(state: Array, inputs: tuple[Array, Array]) -> tuple[Array, tuple]:
        k, key = inputs
        move_key, observe_key = jax.random.split(key)
        transition, measurement = space.step(k)
        new = draw(
            move_key, transition.matrix @ state + transition.offset, transition.noise
        )
        return new, (new, observe(observe_key, new, measurement.model))

    keys = jax.random.split(key, space.n_steps)
    _, (states, values) = jax.lax.scan(step, state, (jnp.arange(space.n_steps), keys))
    return jnp.concatenate([state[None], states]), first, values

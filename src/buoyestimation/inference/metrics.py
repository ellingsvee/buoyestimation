import jax.numpy as jnp
from jax import Array


def rmse(estimate: Array, truth: Array, axis=None) -> Array:
    return jnp.sqrt(jnp.mean((estimate - truth) ** 2, axis=axis))

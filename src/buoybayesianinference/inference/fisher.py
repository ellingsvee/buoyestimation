from collections.abc import Callable

import jax
import jax.numpy as jnp
from jax import Array

from buoybayesianinference.inference.kalman import Innovation, StateSpace, innovations


def innovation_information(innovation: Innovation, tangent: Innovation) -> Array:
    whiten = jnp.linalg.inv(jnp.linalg.cholesky(innovation.cov))
    residual = jnp.einsum("...ij,p...j->p...i", whiten, tangent.residual)
    cov = jnp.einsum("...ij,p...jk,...lk->p...il", whiten, tangent.cov, whiten)
    return jnp.einsum("p...i,q...i->pq", residual, residual) + 0.5 * jnp.einsum(
        "p...ij,q...ij->pq", cov, cov
    )


def fisher_information(model: Callable[[Array], StateSpace], beta: Array) -> Array:
    def moments(b: Array) -> tuple[Innovation, Innovation]:
        return innovations(model(b))

    def along(direction: Array) -> tuple[Innovation, Innovation]:
        return jax.jvp(moments, (beta,), (direction,))[1]

    value = moments(beta)
    tangents = jax.lax.map(along, jnp.eye(beta.size, dtype=beta.dtype))
    terms = [innovation_information(*pair) for pair in zip(value, tangents)]
    return sum(terms[1:], start=terms[0])

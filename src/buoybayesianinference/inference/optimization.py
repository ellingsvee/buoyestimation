from collections.abc import Callable
from dataclasses import dataclass

import jax
import jax.numpy as jnp
import optax
from jax import Array


def hessian(objective: Callable[[Array], Array], params: Array) -> Array:
    gradient = jax.grad(objective)

    def column(direction: Array) -> Array:
        return jax.jvp(gradient, (params,), (direction,))[1]

    matrix = jax.lax.map(column, jnp.eye(params.size, dtype=params.dtype))
    return 0.5 * (matrix + matrix.T)


def preconditioned(
    metric: Callable[[Array], Array],
) -> optax.GradientTransformationExtraArgs:
    def direction(gradient: Array, params: Array) -> Array:
        return -jnp.linalg.solve(metric(params), gradient)

    return optax.chain(
        optax.stateless(direction),
        optax.scale_by_backtracking_linesearch(max_backtracking_steps=20),
    )


type Step = Callable[
    [Array, optax.OptState], tuple[Array, optax.OptState, Array, Array]
]


def step_of(
    objective: Callable[[Array], Array],
    optimizer: optax.GradientTransformationExtraArgs,
) -> Step:
    def step(
        params: Array, state: optax.OptState
    ) -> tuple[Array, optax.OptState, Array, Array]:
        value, gradient = jax.value_and_grad(objective)(params)
        updates, state = optimizer.update(
            gradient, state, params, value=value, grad=gradient, value_fn=objective
        )
        return optax.apply_updates(params, updates), state, value, gradient

    return step


@dataclass(frozen=True)
class Trace:
    iterates: list[Array]
    values: list[float]
    gradient_norms: list[float]
    converged: bool


def minimize(
    step: Step,
    params: Array,
    state: optax.OptState,
    tolerance: float,
    max_steps: int,
) -> Trace:
    iterates, values, gradient_norms = [], [], []
    for _ in range(max_steps):
        update, state, value, gradient = step(params, state)
        iterates.append(params)
        values.append(float(value))
        gradient_norms.append(float(jnp.linalg.norm(gradient)))
        if len(values) > 1 and abs(values[-2] - values[-1]) < tolerance:
            return Trace(iterates, values, gradient_norms, True)
        params = update
    return Trace(iterates, values, gradient_norms, False)

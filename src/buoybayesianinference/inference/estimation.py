from collections.abc import Callable
from dataclasses import dataclass
from functools import partial

import jax
import jax.numpy as jnp
import numpy as np
import optax
from jax import Array

from buoybayesianinference.inference.fisher import fisher_information
from buoybayesianinference.inference.kalman import StateSpace, log_likelihood
from buoybayesianinference.inference.optimization import (
    hessian,
    minimize,
    preconditioned,
    step_of,
)
from buoybayesianinference.inference.problem import Problem, state_space

type Model = Callable[[Array], StateSpace]
type Method = Callable[[Model], optax.GradientTransformationExtraArgs]


@dataclass(frozen=True)
class CurrentEstimate:
    beta: np.ndarray
    covariance: np.ndarray
    iterates: np.ndarray
    log_marginals: np.ndarray
    gradients: np.ndarray
    improvements: np.ndarray
    converged: bool


def negative_log_likelihood(model: Model) -> Callable[[Array], Array]:
    def objective(theta: Array) -> Array:
        return -log_likelihood(model(theta))

    return objective


def negative_log_marginal(problem: Problem) -> Callable[[Array], Array]:
    return negative_log_likelihood(partial(state_space, problem))


def whitened(problem: Problem, scale: Array) -> Model:
    def model(theta: Array) -> StateSpace:
        return state_space(problem, scale * theta)

    return model


def fisher_scoring(model: Model) -> optax.GradientTransformationExtraArgs:
    return preconditioned(partial(fisher_information, model))


def newton(model: Model) -> optax.GradientTransformationExtraArgs:
    return preconditioned(partial(hessian, negative_log_likelihood(model)))


def lbfgs(model: Model) -> optax.GradientTransformationExtraArgs:
    return optax.lbfgs()


def adam(learning_rate: float) -> Method:
    def method(model: Model) -> optax.GradientTransformationExtraArgs:
        return optax.with_extra_args_support(optax.adam(learning_rate))

    return method


@jax.jit
def log_marginal(problem: Problem, beta: Array) -> Array:
    return log_likelihood(state_space(problem, beta))


@jax.jit
def observed_information(problem: Problem, beta: Array) -> Array:
    return hessian(negative_log_marginal(problem), beta)


@partial(jax.jit, static_argnames="method")
def descend(
    problem: Problem,
    scale: Array,
    theta: Array,
    state: optax.OptState,
    method: Method,
) -> tuple[Array, optax.OptState, Array, Array]:
    model = whitened(problem, scale)
    step = step_of(negative_log_likelihood(model), method(model))
    return step(theta, state)


def estimate_current(
    problem: Problem,
    method: Method = fisher_scoring,
    scale: Array | None = None,
    start: Array | None = None,
    tolerance: float = 1e-2,
    max_steps: int = 50,
) -> CurrentEstimate:
    size = problem.n_coefficients
    scale = jnp.ones(size) if scale is None else jnp.asarray(scale)
    scale = scale.astype(jnp.float32)
    theta = jnp.zeros(size, jnp.float32) if start is None else start / scale
    trace = minimize(
        partial(descend, problem, scale, method=method),
        theta,
        method(whitened(problem, scale)).init(theta),
        tolerance,
        max_steps,
    )
    beta = scale * trace.iterates[-1]
    information = np.asarray(observed_information(problem, beta), np.float64)
    positive = bool(np.linalg.eigvalsh(information)[0] > 0)
    return CurrentEstimate(
        beta=np.asarray(beta),
        covariance=np.linalg.inv(information),
        iterates=np.asarray(scale) * np.stack(trace.iterates),
        log_marginals=-np.array(trace.values),
        gradients=-np.stack(trace.gradients) / np.asarray(scale),
        improvements=np.array(trace.improvements),
        converged=trace.converged and positive,
    )

from collections.abc import Callable
from dataclasses import dataclass
from functools import partial

import jax
import jax.numpy as jnp
import numpy as np
import optax
from jax import Array

from buoyestimation.inference.fisher import fisher_information
from buoyestimation.inference.kalman import StateSpace, log_likelihood
from buoyestimation.inference.optimization import (
    hessian,
    minimize,
    preconditioned,
    step_of,
)
from buoyestimation.inference.problem import Problem, scaled_noise
from buoyestimation.inference.state_space import noise_parameters, state_space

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
    log_noise: np.ndarray
    log_noise_se: np.ndarray


def negative_log_likelihood(model: Model) -> Callable[[Array], Array]:
    def objective(theta: Array) -> Array:
        return -log_likelihood(model(theta))

    return objective


def negative_log_posterior(model: Model) -> Callable[[Array], Array]:
    likelihood = negative_log_likelihood(model)

    def objective(theta: Array) -> Array:
        return likelihood(theta) + 0.5 * theta @ theta

    return objective


def parametrized(problem: Problem, n_beta: int) -> Model:
    def model(params: Array) -> StateSpace:
        noisy = scaled_noise(problem, params[n_beta:])
        return state_space(noisy, params[:n_beta])

    return model


def negative_log_marginal(
    problem: Problem, n_beta: int | None = None
) -> Callable[[Array], Array]:
    if n_beta is None:
        return negative_log_likelihood(partial(state_space, problem))
    return negative_log_likelihood(parametrized(problem, n_beta))


def whitened(problem: Problem, scale: Array, n_beta: int | None = None) -> Model:
    n_beta = scale.size if n_beta is None else n_beta
    model = parametrized(problem, n_beta)

    def scaled(theta: Array) -> StateSpace:
        return model(scale * theta)

    return scaled


def fisher_scoring(model: Model) -> optax.GradientTransformationExtraArgs:
    def metric(theta: Array) -> Array:
        information = fisher_information(model, theta)
        return information + jnp.eye(theta.size, dtype=theta.dtype)

    return preconditioned(metric)


def newton(model: Model) -> optax.GradientTransformationExtraArgs:
    return preconditioned(partial(hessian, negative_log_posterior(model)))


def lbfgs(model: Model) -> optax.GradientTransformationExtraArgs:
    return optax.lbfgs()


def adam(learning_rate: float) -> Method:
    def method(model: Model) -> optax.GradientTransformationExtraArgs:
        return optax.with_extra_args_support(optax.adam(learning_rate))

    return method


@jax.jit
def log_marginal(problem: Problem, beta: Array) -> Array:
    return log_likelihood(state_space(problem, beta))


@partial(jax.jit, static_argnames="n_beta")
def observed_information(
    problem: Problem, params: Array, n_beta: int | None = None
) -> Array:
    return hessian(negative_log_marginal(problem, n_beta), params)


@partial(jax.jit, static_argnames=("method", "n_beta"))
def descend(
    problem: Problem,
    scale: Array,
    theta: Array,
    state: optax.OptState,
    method: Method,
    n_beta: int,
) -> tuple[Array, optax.OptState, Array, Array]:
    model = whitened(problem, scale, n_beta)
    step = step_of(negative_log_posterior(model), method(model))
    return step(theta, state)


def posterior_mode(
    problem: Problem,
    method: Method,
    scale: Array,
    start: Array | None,
    tolerance: float,
    max_steps: int,
    n_beta: int,
) -> CurrentEstimate:
    scale = scale.astype(jnp.float32)
    theta = jnp.zeros(scale.size, jnp.float32)
    if start is not None:
        theta = theta.at[:n_beta].set(start / scale[:n_beta])
    trace = minimize(
        partial(descend, problem, scale, method=method, n_beta=n_beta),
        theta,
        method(whitened(problem, scale, n_beta)).init(theta),
        tolerance,
        max_steps,
    )
    params = scale * trace.iterates[-1]
    information = np.asarray(observed_information(problem, params, n_beta), np.float64)
    information = information + np.diag(1 / np.asarray(scale, np.float64) ** 2)
    thetas = np.stack(trace.iterates)
    positive = bool(np.linalg.eigvalsh(information)[0] > 0)
    covariance = np.linalg.inv(information)
    iterates = np.asarray(scale) * thetas
    gradients = -(np.stack(trace.gradients) - thetas) / np.asarray(scale)
    return CurrentEstimate(
        beta=np.asarray(params[:n_beta]),
        covariance=covariance[:n_beta, :n_beta],
        iterates=iterates[:, :n_beta],
        log_marginals=-np.array(trace.values) + 0.5 * np.sum(thetas**2, axis=1),
        gradients=gradients[:, :n_beta],
        improvements=np.array(trace.improvements),
        converged=trace.converged and positive,
        log_noise=np.asarray(params[n_beta:]),
        log_noise_se=np.sqrt(np.diag(covariance)[n_beta:]),
    )


def estimate_current(
    problem: Problem,
    method: Method = fisher_scoring,
    scale: Array | None = None,
    start: Array | None = None,
    tolerance: float = 1e-2,
    max_steps: int = 50,
    noise_scale: float = 2.0,
) -> CurrentEstimate:
    n_beta = problem.n_coefficients
    beta_scale = jnp.ones(n_beta) if scale is None else jnp.asarray(scale)
    fit = partial(
        posterior_mode,
        problem,
        method,
        tolerance=tolerance,
        max_steps=max_steps,
        n_beta=n_beta,
    )
    if n_beta > 0:
        start = fit(beta_scale, start).beta
    noise = jnp.full(noise_parameters(problem), noise_scale)
    return fit(jnp.concatenate([beta_scale, noise]), start)

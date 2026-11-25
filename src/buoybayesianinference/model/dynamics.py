from collections.abc import Callable
from dataclasses import dataclass, field

import jax
import jax.numpy as jnp
from jax import Array
from jax.scipy.linalg import expm

from buoybayesianinference.model.current import CurrentModel
from buoybayesianinference.model.modes import Modes, project, synthesize
from buoybayesianinference.model.sponge import StochasticSponge
from buoybayesianinference.wacuba import (
    DtN,
    WaveModel,
    build_environment,
    flat_dtn,
    rhs,
)


@jax.tree_util.register_dataclass
@dataclass(frozen=True)
class Dynamics:
    base: Array
    current_effects: Array
    sponge: StochasticSponge
    dt: float = field(metadata=dict(static=True))


def matrix_of(
    linear_map: Callable[[Array], Array], dim: int, batch_size: int = 128
) -> Array:
    columns = jax.lax.map(linear_map, jnp.eye(dim), batch_size=batch_size)
    return columns.T


def wave_operator(
    modes: Modes, depth: float, dtn: DtN, ux: Array, uy: Array, batch_size: int = 128
) -> Array:
    grid = modes.grid
    wacuba_sponge_off = jnp.zeros((grid.ny, grid.nx))
    model = WaveModel(
        grid, dtn, build_environment(grid, depth, ux, uy), wacuba_sponge_off
    )

    def time_derivative(x: Array) -> Array:
        eta, phi = synthesize(modes, x)
        return project(modes, *rhs(model, eta, phi))

    return matrix_of(time_derivative, modes.dim, batch_size)


def build_dynamics(
    modes: Modes,
    current: CurrentModel,
    sponge: StochasticSponge,
    depth: float,
    dt: float,
) -> Dynamics:
    dtn = flat_dtn(modes.grid, depth)
    zero = jnp.zeros((modes.grid.ny, modes.grid.nx))

    def operator(ux: Array, uy: Array) -> Array:
        return wave_operator(modes, depth, dtn, ux, uy)

    without_current = operator(zero, zero)

    def current_effect(basis_field: tuple[Array, Array]) -> Array:
        return operator(*basis_field) - without_current

    return Dynamics(
        base=operator(current.base_ux, current.base_uy),
        current_effects=jax.lax.map(current_effect, (current.ux, current.uy)),
        sponge=sponge,
        dt=dt,
    )


def wave_matrix(dynamics: Dynamics, beta: Array) -> Array:
    return dynamics.base + jnp.tensordot(beta, dynamics.current_effects, 1)


def generator(dynamics: Dynamics, beta: Array) -> Array:
    return wave_matrix(dynamics, beta) - dynamics.sponge.absorption


def discretize(drift: Array, diffusion: Array, dt: float) -> tuple[Array, Array]:
    dim = drift.shape[0]
    block = jnp.block([[drift, diffusion], [jnp.zeros((dim, dim)), -drift.T]])
    exponential = expm(dt * block)
    step = exponential[:dim, :dim]
    noise = exponential[:dim, dim:] @ step.T
    return step, 0.5 * (noise + noise.T)


def transition(dynamics: Dynamics, beta: Array) -> tuple[Array, Array]:
    return discretize(generator(dynamics, beta), dynamics.sponge.emission, dynamics.dt)

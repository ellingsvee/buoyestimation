from dataclasses import dataclass, field

import jax
from jax import Array
import jax.numpy as jnp

from buoybayesianinference.wacuba.dtn import DtN, apply_dtn
from buoybayesianinference.wacuba.environment import Environment, spectral_gradient
from buoybayesianinference.wacuba.grid import Grid

GRAVITY = 9.81


@jax.tree_util.register_dataclass
@dataclass(frozen=True)
class WaveModel:
    grid: Grid = field(metadata=dict(static=True))
    dtn: DtN
    environment: Environment
    sponge: Array


def rhs(model: WaveModel, eta: Array, phi: Array) -> tuple[Array, Array]:
    env = model.environment
    dx_eta, dy_eta = spectral_gradient(model.grid, eta)
    phi_dx, phi_dy = spectral_gradient(model.grid, phi)

    # TODO: Add sponge
    dt_eta = (
        # Product rule of the div (u * eta) term
        -(env.ux * dx_eta + env.uy * dy_eta)
        - env.div_u * eta
        # Dirichlet-to-Neumann operator G(b) phi
        + apply_dtn(model.dtn, phi)
        # Sponge term
        - model.sponge * eta
    )
    dt_phi = (
        # u grad phi term
        -(env.ux * phi_dx + env.uy * phi_dy)
        # Gravity term
        - GRAVITY * eta
        # Sponge term
        - model.sponge * phi
    )

    return dt_eta, dt_phi


def rk4_step(
    model: WaveModel, dt: float, eta: Array, phi: Array
) -> tuple[Array, Array]:
    def shifted(k: tuple[Array, Array], scale: float) -> tuple[Array, Array]:
        return rhs(model, eta + scale * dt * k[0], phi + scale * dt * k[1])

    k1 = rhs(model, eta, phi)
    k2 = shifted(k1, 0.5)
    k3 = shifted(k2, 0.5)
    k4 = shifted(k3, 1.0)
    return (
        eta + dt / 6 * (k1[0] + 2 * k2[0] + 2 * k3[0] + k4[0]),
        phi + dt / 6 * (k1[1] + 2 * k2[1] + 2 * k3[1] + k4[1]),
    )


def propagate(
    model: WaveModel, dt: float, n_steps: int, eta: Array, phi: Array
) -> tuple[Array, Array]:
    return jax.lax.fori_loop(
        0, n_steps, lambda _, s: rk4_step(model, dt, *s), (eta, phi)
    )


def simulate(
    model: WaveModel,
    eta0: Array,
    phi0: Array,
    dt: float,
    n_snapshots: int,
    steps_per_snapshot: int,
) -> tuple[Array, Array]:
    def advance(
        state: tuple[Array, Array], _: None
    ) -> tuple[tuple[Array, Array], tuple[Array, Array]]:
        new = propagate(model, dt, steps_per_snapshot, *state)
        return new, new

    _, (etas, phis) = jax.lax.scan(advance, (eta0, phi0), None, length=n_snapshots)
    return jnp.concatenate([eta0[None], etas]), jnp.concatenate([phi0[None], phis])


def energy_density(model: WaveModel, eta: Array, phi: Array) -> Array:
    return 0.5 * (GRAVITY * eta**2 + phi * apply_dtn(model.dtn, phi))


def total_energy(model: WaveModel, eta: Array, phi: Array) -> Array:
    return jnp.sum(energy_density(model, eta, phi)) * model.grid.cell_area

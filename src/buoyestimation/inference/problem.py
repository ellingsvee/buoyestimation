from dataclasses import dataclass, replace

import jax
import jax.numpy as jnp
from jax import Array

from buoyestimation.model import Dynamics, Modes, elevation_operator

NOISE_PARAMETERS = 1


@jax.tree_util.register_dataclass
@dataclass(frozen=True)
class Problem:
    dynamics: Dynamics
    operator: Array
    elevation: Array
    noise: Array

    @property
    def n_steps(self) -> int:
        return self.elevation.shape[0] - 1

    @property
    def n_buoys(self) -> int:
        return self.elevation.shape[1]

    @property
    def n_coefficients(self) -> int:
        return self.dynamics.current_effects.shape[0]

    @property
    def wave_dim(self) -> int:
        return self.dynamics.base.shape[0]


def float32[T](tree: T) -> T:
    def convert(leaf: Array) -> Array:
        leaf = jnp.asarray(leaf)
        floating = jnp.issubdtype(leaf.dtype, jnp.floating)
        return leaf.astype(jnp.float32) if floating else leaf

    return jax.tree.map(convert, tree)


def build_problem(
    modes: Modes,
    dynamics: Dynamics,
    positions: Array,
    elevation: Array,
    noise: Array,
) -> Problem:
    return float32(
        Problem(
            dynamics=dynamics,
            operator=elevation_operator(modes, jnp.asarray(positions)),
            elevation=jnp.asarray(elevation),
            noise=jnp.asarray(noise),
        )
    )


def scaled_noise(problem: Problem, log_factors: Array) -> Problem:
    if log_factors.size == 0:
        return problem
    return replace(problem, noise=problem.noise * jnp.exp(log_factors[0]))

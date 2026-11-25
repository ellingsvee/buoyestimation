from dataclasses import dataclass

import jax
import jax.numpy as jnp
from jax import Array

from buoybayesianinference.model.modes import Modes
from buoybayesianinference.prior import WaveSpectrum, group_velocity, peak_wavenumber
from buoybayesianinference.wacuba import Grid, build_sponge


@dataclass(frozen=True)
class Sponge:
    width: float
    attenuation: float


@jax.tree_util.register_dataclass
@dataclass(frozen=True)
class StochasticSponge:
    absorption: Array

    @property
    def emission(self) -> Array:
        return 2 * self.absorption


def sponge_profile(grid: Grid, sponge: Sponge, spectrum: WaveSpectrum) -> Array:
    peak_speed = group_velocity(peak_wavenumber(spectrum), spectrum.depth)
    max_rate = 2 * sponge.attenuation * peak_speed / sponge.width
    return build_sponge(grid, sponge.width, max_rate)


def mode_patterns(modes: Modes) -> Array:
    phase = modes.grid.points @ jnp.stack([modes.kx, modes.ky])
    patterns = jnp.concatenate([jnp.cos(phase), -jnp.sin(phase)], axis=1)
    return patterns / jnp.linalg.norm(patterns, axis=0)


def absorption_matrix(modes: Modes, rate: Array) -> Array:
    patterns = mode_patterns(modes)
    return patterns.T @ (rate.ravel()[:, None] * patterns)


def stochastic_sponge(modes: Modes, rate: Array) -> StochasticSponge:
    return StochasticSponge(absorption=absorption_matrix(modes, rate))

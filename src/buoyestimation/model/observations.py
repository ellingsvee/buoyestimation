import jax
from jax import Array

from buoyestimation.model.modes import Modes, elevation_rows


def elevation_operator(modes: Modes, positions: Array) -> Array:
    return jax.vmap(lambda p: elevation_rows(modes, p))(positions)

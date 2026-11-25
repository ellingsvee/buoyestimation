from dataclasses import dataclass
from pathlib import Path

import jax.numpy as jnp
import numpy as np

from buoybayesianinference.wacuba import GRAVITY, Grid, gaussian_bump

OUTPUT_DIR = Path("examples/wacuba/output")


@dataclass(frozen=True)
class RefractionCase:
    grid: Grid = Grid(500.0, 250.0, 256, 128)
    k0: float = np.pi / 10
    k_cutoff: float = 0.6
    dt: float = 0.1
    steps_per_snapshot: int = 50
    n_snapshots: int = 20
    sponge_frac: float = 3 * 2 * np.pi / (np.pi / 10) / 500.0

    @property
    def sponge_width(self) -> float:
        return self.sponge_frac * min(self.grid.lx, self.grid.ly)

    @property
    def sigma_max(self) -> float:
        return 5 * np.sqrt(GRAVITY * self.k0) / (3 * np.pi)

    @property
    def depth(self) -> jnp.ndarray:
        g = self.grid
        return 10.0 - 5.0 * gaussian_bump(
            g, (3 * g.lx / 5, g.ly / 2), (g.lx / 6, g.lx / 15)
        )

    @property
    def initial_condition(self) -> tuple[jnp.ndarray, jnp.ndarray]:
        g = self.grid
        xx, _ = g.coordinates
        eta0 = gaussian_bump(g, (g.lx / 4, g.ly / 2), (g.lx / 10, g.lx / 15)) * jnp.cos(
            self.k0 * (xx - g.lx / 2)
        )
        return eta0, jnp.zeros_like(eta0)

    @property
    def energy_mask(self) -> jnp.ndarray:
        g = self.grid
        xx, yy = g.coordinates
        return (
            (xx > 0.3 * g.lx)
            & (xx < 0.9 * g.lx)
            & (yy > 0.1 * g.ly)
            & (yy < 0.9 * g.ly)
        )

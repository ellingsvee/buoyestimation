from dataclasses import dataclass
from pathlib import Path
from enum import Enum

import jax.numpy as jnp
import numpy as np
from jax import Array

from buoybayesianinference.model import (
    CurrentModel,
    Sponge,
    fourier_current,
    fourier_fields,
    fourier_wavevectors,
)
from buoybayesianinference.prior import Band, WaveSpectrum
from buoybayesianinference.wacuba import Grid
from examples.common import (
    ModelConfig,
    WaveConfig,
    band,
    read_config,
    spectrum,
    sponge,
    support,
    window_grid,
)

OUTPUT_ROOT = Path("examples/synthetic/output")
PRECISIONS = {"float32": jnp.float32, "float64": jnp.float64}


@dataclass(frozen=True)
class Window:
    grid: Grid
    origin: tuple[float, float]
    offset: int
    refinement: int

    @property
    def center(self) -> tuple[float, float]:
        return (self.origin[0] + self.grid.lx / 2, self.origin[1] + self.grid.ly / 2)

    @property
    def slices(self) -> tuple[slice, slice]:
        r = self.refinement
        cells = slice(r * self.offset, r * (self.offset + self.grid.nx), r)
        return cells, cells


@dataclass(frozen=True)
class FourierCurrent:
    order: int
    coefficients: tuple[float, ...]

    def velocity(
        self, grid: Grid, origin: tuple[float, float], size: tuple[float, float]
    ) -> tuple[Array, Array]:
        ux, uy, _ = fourier_fields(grid, self.order, size, origin)
        beta = jnp.asarray(self.coefficients)
        return jnp.tensordot(beta, ux, 1), jnp.tensordot(beta, uy, 1)


class CurrentType(Enum):
    fourier = FourierCurrent


@dataclass(frozen=True)
class BuoyConfig:
    count: int
    heldout: int
    swarm_radius: float
    noise_std: float
    position_noise_std: float


@dataclass(frozen=True)
class RecordConfig:
    steps: int
    interval: float


@dataclass(frozen=True)
class TruthConfig:
    domain_points: int
    refinement: int
    dt: float
    spinup: float
    seed: int


@dataclass(frozen=True)
class CurrentModelConfig:
    order: int
    mean_std: float
    std: float
    length_scale: float


@dataclass(frozen=True)
class Config:
    name: str
    waves: WaveConfig
    model: ModelConfig
    current: CurrentType
    buoys: BuoyConfig
    record: RecordConfig
    truth: TruthConfig
    current_model: CurrentModelConfig
    precision: str

    @property
    def spectrum(self) -> WaveSpectrum:
        return spectrum(self.waves)

    @property
    def band(self) -> Band:
        return band(self.model)

    @property
    def support(self) -> Band | None:
        return support(self.waves, self.model, self.truth_grid.dx)

    @property
    def sponge(self) -> Sponge:
        return sponge(self.waves, self.model)

    @property
    def window(self) -> Window:
        offset = (self.truth.domain_points - self.model.window_points) // 2
        origin = offset * self.model.dx
        return Window(
            window_grid(self.model), (origin, origin), offset, self.truth.refinement
        )

    @property
    def truth_grid(self) -> Grid:
        length = self.truth.domain_points * self.model.dx
        points = self.truth.domain_points * self.truth.refinement
        return Grid(length, length, points, points)

    @property
    def times(self) -> np.ndarray:
        return self.record.interval * np.arange(self.record.steps)

    @property
    def train(self) -> np.ndarray:
        return np.arange(self.buoys.count - self.buoys.heldout)

    @property
    def heldout(self) -> np.ndarray:
        return np.arange(self.buoys.count - self.buoys.heldout, self.buoys.count)

    @property
    def dtype(self) -> type:
        return PRECISIONS[self.precision]

    @property
    def output_dir(self) -> Path:
        return OUTPUT_ROOT / self.name

    def true_current(
        self, grid: Grid, origin: tuple[float, float]
    ) -> tuple[Array, Array]:
        if self.current is None:
            zeros = jnp.zeros((grid.ny, grid.nx))
            return zeros, zeros
        window = self.window
        relative = (window.origin[0] - origin[0], window.origin[1] - origin[1])
        return self.current.velocity(grid, relative, (window.grid.lx, window.grid.ly))

    def fourier_model(self) -> CurrentModel:
        c = self.current_model
        return fourier_current(
            self.window.grid, c.order, c.mean_std, c.std, c.length_scale
        )


def parameter_names(order: int) -> list[str]:
    names = ["U_x", "U_y"]
    for mx, my in fourier_wavevectors(order).astype(int):
        names += [f"{part}({mx},{my}) {c}" for part in ("cos", "sin") for c in "xy"]
    return names


def build_current(section: dict | None) -> Vortex | FourierCurrent | None:
    if section is None:
        return None
    fields = {k: v for k, v in section.items() if k != "kind"}
    if section["kind"] == "fourier":
        fields["coefficients"] = tuple(fields["coefficients"])
    return CURRENTS[section["kind"]](**fields)


def load_config() -> Config:
    path, raw = read_config()
    return Config(
        name=path.stem,
        waves=WaveConfig(**raw["waves"]),
        model=ModelConfig(**raw["model"]),
        current=build_current(raw.get("current")),
        buoys=BuoyConfig(**raw["buoys"]),
        record=RecordConfig(**raw["record"]),
        truth=TruthConfig(**raw["truth"]),
        current_model=CurrentModelConfig(**raw["current_model"]),
        precision=raw["inference"]["precision"],
    )


def load_data(config: Config) -> dict[str, np.ndarray]:
    return dict(np.load(config.output_dir / "data.npz"))

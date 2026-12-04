import argparse
from dataclasses import dataclass
from enum import Enum
from pathlib import Path

import jax.numpy as jnp
import numpy as np
from jax import Array

from buoyestimation.inference import (
    Method,
    adam,
    fisher_scoring,
    lbfgs,
    newton,
)
from buoyestimation.model import (
    CurrentModel,
    Sponge,
    fourier_current,
    fourier_fields,
    fourier_wavevectors,
    local_current,
)
from buoyestimation.prior import Band, WaveSpectrum
from buoyestimation.wacuba import Grid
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
        self, grid: Grid, origin: tuple[float, float], period: tuple[float, float]
    ) -> tuple[Array, Array]:
        ux, uy, _ = fourier_fields(grid, self.order, period, origin)
        beta = jnp.asarray(self.coefficients)
        return jnp.tensordot(beta, ux, 1), jnp.tensordot(beta, uy, 1)


@dataclass(frozen=True)
class BuoyConfig:
    count: int
    heldout: int
    swarm_radius: float
    elevation_noise_std: float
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
    kind: str
    order: int
    mean_std: float
    std: float
    length_scale: float
    gradient_std: float


class Optimizer(Enum):
    FISHER = "fisher"
    NEWTON = "newton"
    LBFGS = "lbfgs"
    ADAM = "adam"


class Trajectory(Enum):
    CHORD = "chord"
    MEAN = "mean"


@dataclass(frozen=True)
class TrajectoryConfig:
    models: tuple[Trajectory, ...]
    time_nodes: int
    track_bandwidth: float
    drift_noise: float


@dataclass(frozen=True)
class EstimationConfig:
    optimizer: Optimizer
    tolerance: float
    max_steps: int
    learning_rate: float
    slice_parameters: tuple[int, ...]
    slice_points: int
    slice_width: float
    noise_scale: float

    @property
    def method(self) -> Method:
        match self.optimizer:
            case Optimizer.FISHER:
                return fisher_scoring
            case Optimizer.NEWTON:
                return newton
            case Optimizer.LBFGS:
                return lbfgs
            case Optimizer.ADAM:
                return adam(self.learning_rate)


@dataclass(frozen=True)
class DiagnosticsConfig:
    region_distance: float
    snapshot_time: float
    series_buoy: int
    series_start: float
    series_duration: float
    max_lag: int


@dataclass(frozen=True)
class Config:
    name: str
    waves: WaveConfig
    model: ModelConfig
    trajectory: TrajectoryConfig
    current: FourierCurrent
    buoys: BuoyConfig
    record: RecordConfig
    truth: TruthConfig
    current_model: CurrentModelConfig
    estimation: EstimationConfig
    diagnostics: DiagnosticsConfig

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
    def in_family(self) -> bool:
        model = self.current_model
        return model.kind == "fourier" and self.current.order == model.order

    @property
    def output_dir(self) -> Path:
        return OUTPUT_ROOT / self.name / f"seed_{self.truth.seed}"

    def model_dir(self, model: Trajectory) -> Path:
        return self.output_dir / model.value

    def figure_dir(self, model: Trajectory) -> Path:
        return self.model_dir(model) / "figures"

    def animation_dir(self, model: Trajectory) -> Path:
        return self.model_dir(model) / "animations"

    @property
    def track_bandwidth(self) -> float:
        return self.trajectory.track_bandwidth * self.waves.tp

    def true_current(
        self, grid: Grid, origin: tuple[float, float]
    ) -> tuple[Array, Array]:
        window = self.window
        relative = (window.origin[0] - origin[0], window.origin[1] - origin[1])
        return self.current.velocity(grid, relative, (window.grid.lx, window.grid.ly))

    def current_basis(self) -> CurrentModel:
        c = self.current_model
        grid = self.window.grid
        match c.kind:
            case "fourier":
                return fourier_current(grid, c.order, c.mean_std, c.std, c.length_scale)
            case "local":
                center = (grid.lx / 2, grid.ly / 2)
                return local_current(
                    grid, center, self.sponge.width, c.mean_std, c.gradient_std
                )
        raise ValueError(f"unknown current model {c.kind}")

    @property
    def parameter_names(self) -> list[str]:
        if self.current_model.kind == "local":
            return LOCAL_NAMES
        return parameter_names(self.current_model.order)


LOCAL_NAMES = ["U_x", "U_y", "dU_x/dx", "dU_x/dy", "dU_y/dx", "dU_y/dy"]


def parameter_names(order: int) -> list[str]:
    names = ["U_x", "U_y"]
    for mx, my in fourier_wavevectors(order).astype(int):
        names += [f"{part}({mx},{my}) {c}" for part in ("cos", "sin") for c in "xy"]
    return names


def validate(config: Config) -> Config:
    periods = config.truth.domain_points / config.model.window_points
    if periods != int(periods):
        raise ValueError("domain_points must be a multiple of window_points")
    n_coefficients = len(parameter_names(config.current.order))
    if len(config.current.coefficients) != n_coefficients:
        raise ValueError(f"current needs {n_coefficients} coefficients")
    if config.record.interval / config.truth.dt != round(
        config.record.interval / config.truth.dt
    ):
        raise ValueError("record interval must be a multiple of the truth dt")
    return config


def seed_override() -> dict[str, int]:
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int)
    seed = parser.parse_known_args()[0].seed
    return {} if seed is None else dict(seed=seed)


def trajectory_override() -> dict[str, tuple[Trajectory, ...]]:
    parser = argparse.ArgumentParser()
    parser.add_argument("--trajectory", choices=[t.value for t in Trajectory])
    trajectory = parser.parse_known_args()[0].trajectory
    return {} if trajectory is None else dict(models=(Trajectory(trajectory),))


def trajectory_config(raw: dict) -> TrajectoryConfig:
    models = tuple(Trajectory(m) for m in raw["models"])
    return TrajectoryConfig(**raw | dict(models=models) | trajectory_override())


def load_config() -> Config:
    path, raw = read_config()
    estimation = raw["estimation"]
    return validate(
        Config(
            name=path.stem,
            waves=WaveConfig(**raw["waves"]),
            model=ModelConfig(**raw["model"]),
            trajectory=trajectory_config(raw["trajectory"]),
            current=FourierCurrent(
                raw["current"]["order"], tuple(raw["current"]["coefficients"])
            ),
            buoys=BuoyConfig(**raw["buoys"]),
            record=RecordConfig(**raw["record"]),
            truth=TruthConfig(**raw["truth"] | seed_override()),
            current_model=CurrentModelConfig(**raw["current_model"]),
            estimation=EstimationConfig(
                **estimation
                | dict(
                    optimizer=Optimizer(estimation["optimizer"]),
                    slice_parameters=tuple(estimation["slice_parameters"]),
                )
            ),
            diagnostics=DiagnosticsConfig(**raw["diagnostics"]),
        )
    )

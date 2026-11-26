import argparse
import tomllib
from dataclasses import dataclass
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np

from buoyestimation.model import Sponge
from buoyestimation.prior import Band, WaveSpectrum, peak_wavenumber
from buoyestimation.wacuba import Grid

jax.config.update(
    "jax_compilation_cache_dir", str(Path(__file__).parent / ".jax_cache")
)


@dataclass(frozen=True)
class WaveConfig:
    hs: float
    tp: float
    direction: float
    spread: float
    depth: float
    band_limited: bool
    vertical_stokes: bool


@dataclass(frozen=True)
class ModelConfig:
    window_points: int
    dx: float
    k_min: float
    k_max: float
    max_angle: float
    sponge_width: float
    sponge_attenuation: float
    time_nodes: int


def spectrum(waves: WaveConfig) -> WaveSpectrum:
    return WaveSpectrum(
        hs=waves.hs,
        tp=waves.tp,
        theta0=float(jnp.deg2rad(waves.direction)),
        spread=waves.spread,
        depth=waves.depth,
    )


def peak(waves: WaveConfig) -> float:
    return float(peak_wavenumber(spectrum(waves)))


def band(model: ModelConfig) -> Band:
    return Band(model.k_min, model.k_max, float(np.deg2rad(model.max_angle)))


def support(waves: WaveConfig, model: ModelConfig, dx: float | None) -> Band | None:
    if waves.band_limited:
        return band(model)
    if dx is None:
        return None
    return Band(0.0, float(jnp.pi / (dx * peak(waves))), float(np.pi))


def sponge(waves: WaveConfig, model: ModelConfig) -> Sponge:
    return Sponge(
        width=model.sponge_width * 2 * np.pi / peak(waves),
        attenuation=model.sponge_attenuation,
    )


def window_grid(model: ModelConfig) -> Grid:
    length = model.window_points * model.dx
    return Grid(length, length, model.window_points, model.window_points)


def read_config() -> tuple[Path, dict]:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, required=True)
    path = parser.parse_known_args()[0].config
    return path, tomllib.loads(path.read_text())

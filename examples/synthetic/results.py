from dataclasses import dataclass
from pathlib import Path

import numpy as np

from examples.synthetic.configs import Config
from examples.synthetic.data import (
    Estimation,
    Observations,
    Smoothed,
    Truth,
    load,
    observations_path,
    truth_path,
)

LABELS = {"known": "known current", "estimated": "estimated current"}


@dataclass(frozen=True)
class Results:
    config: Config
    observations: Observations
    truth: Truth
    known: Smoothed
    estimated: Smoothed
    estimation: Estimation
    distance: np.ndarray

    @property
    def directory(self) -> Path:
        return self.config.output_dir

    @property
    def region(self) -> np.ndarray:
        return self.distance <= self.config.diagnostics.region_distance

    @property
    def smoothers(self) -> tuple[tuple[str, Smoothed], ...]:
        return (("known", self.known), ("estimated", self.estimated))

    @property
    def snapshot(self) -> int:
        return int(
            np.argmin(np.abs(self.config.times - self.config.diagnostics.snapshot_time))
        )

    @property
    def true_beta(self) -> np.ndarray:
        if not self.config.in_family:
            return np.full(self.estimation.beta.size, np.nan)
        return np.asarray(self.config.current.coefficients)


def nearest_buoy_distance(config: Config, positions: np.ndarray) -> np.ndarray:
    grid = config.window.grid
    points = np.asarray(grid.points)
    return np.stack(
        [
            np.min(
                np.linalg.norm(points[:, None] - buoys[None], axis=-1), axis=1
            ).reshape(grid.ny, grid.nx)
            for buoys in positions
        ]
    )


def load_results(config: Config) -> Results:
    output = config.output_dir
    truth = load(Truth, truth_path(output))
    return Results(
        config=config,
        observations=load(Observations, observations_path(output)),
        truth=truth,
        known=load(Smoothed, output / "known.npz"),
        estimated=load(Smoothed, output / "estimated.npz"),
        estimation=load(Estimation, output / "estimation.npz"),
        distance=nearest_buoy_distance(config, truth.positions[:, config.train]),
    )

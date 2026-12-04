from dataclasses import asdict, dataclass, fields
from pathlib import Path

import numpy as np


@dataclass(frozen=True)
class Observations:
    times: np.ndarray
    positions: np.ndarray
    elevations: np.ndarray


@dataclass(frozen=True)
class Truth:
    eta: np.ndarray
    positions: np.ndarray
    elevations: np.ndarray
    ux: np.ndarray
    uy: np.ndarray


@dataclass(frozen=True)
class Smoothed:
    field_mean: np.ndarray
    field_variance: np.ndarray
    heldout_mean: np.ndarray
    heldout_variance: np.ndarray
    position_mean: np.ndarray
    position_variance: np.ndarray
    center_mean: np.ndarray
    center_variance: np.ndarray
    elevation_innovations: np.ndarray
    position_innovations: np.ndarray
    log_likelihood: float
    elapsed: float
    log_noise: np.ndarray


@dataclass(frozen=True)
class Estimation:
    beta: np.ndarray
    covariance: np.ndarray
    iterates: np.ndarray
    log_marginals: np.ndarray
    gradients: np.ndarray
    improvements: np.ndarray
    converged: bool
    log_marginal_truth: float
    log_marginal_zero: float
    slice_offsets: np.ndarray
    slice_values: np.ndarray
    elapsed: float
    log_noise: np.ndarray
    log_noise_se: np.ndarray
    channel_information: np.ndarray
    drift: np.ndarray

    @property
    def log_marginal(self) -> float:
        return float(self.log_marginals[-1])

    @property
    def se(self) -> np.ndarray:
        return np.sqrt(np.diag(self.covariance))


def save(record: object, path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(path, **asdict(record))
    return path


def load[T](kind: type[T], path: Path) -> T:
    with np.load(path) as stored:
        values = {f.name: stored[f.name] for f in fields(kind)}
    scalars = {name: value.item() for name, value in values.items() if value.ndim == 0}
    return kind(**values | scalars)


def observations_path(output_dir: Path) -> Path:
    return output_dir / "observations.npz"


def truth_path(output_dir: Path) -> Path:
    return output_dir / "truth.npz"

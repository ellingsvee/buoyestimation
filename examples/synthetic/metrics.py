from dataclasses import dataclass

import jax.numpy as jnp
import numpy as np
from jax.scipy.special import gammaincc
from jax.scipy.stats import norm

from buoyestimation.model import current_field, reference_track
from examples.synthetic.configs import Trajectory
from examples.synthetic.data import Smoothed
from examples.synthetic.results import Results

LEVEL = 0.9


@dataclass(frozen=True)
class DataMetrics:
    eta_std: float
    elevation_noise_std: float
    position_noise_std: float
    mean_buoy_speed: float
    fraction_in_sponge: float


@dataclass(frozen=True)
class WaveMetrics:
    log_likelihood: float
    field_rmse: float
    field_coverage: float
    heldout_rmse: float
    heldout_coverage: float
    position_rmse: float
    position_rmse_measured: float
    position_coverage: float
    elevation_innovation_z2: float
    position_innovation_z2: float
    elevation_innovation_lag1: float
    position_innovation_lag1: float
    elevation_innovation_lag2: float
    position_innovation_lag2: float
    elevation_innovation_acf_max: float
    position_innovation_acf_max: float
    noise_factors: tuple[float, ...]


@dataclass(frozen=True)
class Parameter:
    name: str
    truth: float
    estimate: float
    se: float
    z: float
    se_full_fisher: float
    se_without_elevation: float
    se_without_positions: float


@dataclass(frozen=True)
class CurrentMetrics:
    optimizer: str
    converged: bool
    steps: int
    elapsed: float
    final_improvement: float
    current_rmse: float
    current_rmse_zero: float
    current_coverage: float
    log_marginal_estimate: float
    log_marginal_truth: float
    log_marginal_zero: float
    likelihood_ratio: float
    likelihood_ratio_p: float
    wald: float
    wald_p: float
    noise_factors: tuple[float, ...]
    noise_log_se: tuple[float, ...]
    parameters: tuple[Parameter, ...]


@dataclass(frozen=True)
class TrajectoryMetrics:
    model: str
    stokes_drift: tuple[float, ...]
    drift_noise: float
    reference_track_rmse: float


@dataclass(frozen=True)
class Metrics:
    coverage_level: float
    trajectory: TrajectoryMetrics
    data: DataMetrics
    known: WaveMetrics
    estimated: WaveMetrics
    current: CurrentMetrics


def half_width(level: float) -> float:
    return float(norm.ppf(0.5 + level / 2))


def coverage(
    mean: np.ndarray, variance: np.ndarray, truth: np.ndarray, level: float
) -> float:
    return float(np.mean(np.abs(mean - truth) <= half_width(level) * np.sqrt(variance)))


def rmse(estimate: np.ndarray, truth: np.ndarray) -> float:
    return float(np.sqrt(np.mean((estimate - truth) ** 2)))


def chi2_sf(value: float, dof: int) -> float:
    return float(gammaincc(dof / 2, value / 2))


def autocorrelation(series: np.ndarray, max_lag: int) -> np.ndarray:
    flat = series.reshape(series.shape[0], -1)
    centered = flat - flat.mean(axis=0)
    scale = np.mean(centered**2)
    return np.array(
        [
            np.mean(centered[lag:] * centered[: centered.shape[0] - lag]) / scale
            for lag in range(max_lag + 1)
        ]
    )


def acf_max(series: np.ndarray, max_lag: int) -> float:
    return float(np.max(np.abs(autocorrelation(series, max_lag)[1:])))


def sponge_mask(results: Results, positions: np.ndarray) -> np.ndarray:
    length, width = results.config.window.grid.lx, results.config.sponge.width
    return np.any((positions < width) | (positions > length - width), axis=-1)


def data_metrics(results: Results) -> DataMetrics:
    truth, observed = results.truth, results.observations
    steps = np.linalg.norm(np.diff(truth.positions, axis=0), axis=-1)
    return DataMetrics(
        eta_std=float(truth.eta.std()),
        elevation_noise_std=float(np.std(observed.elevations - truth.elevations)),
        position_noise_std=float(np.std(observed.positions - truth.positions)),
        mean_buoy_speed=float(steps.mean() / results.config.record.interval),
        fraction_in_sponge=float(np.mean(sponge_mask(results, truth.positions))),
    )


def wave_metrics(results: Results, smoothed: Smoothed) -> WaveMetrics:
    config, truth = results.config, results.truth
    region = results.region
    heldout = truth.elevations[:, config.heldout]
    positions = truth.positions[:, config.train]
    measured = results.observations.positions[:, config.train]
    return WaveMetrics(
        log_likelihood=smoothed.log_likelihood,
        field_rmse=rmse(smoothed.field_mean[region], truth.eta[region]),
        field_coverage=coverage(
            smoothed.field_mean[region],
            smoothed.field_variance[region],
            truth.eta[region],
            LEVEL,
        ),
        heldout_rmse=rmse(smoothed.heldout_mean, heldout),
        heldout_coverage=coverage(
            smoothed.heldout_mean, smoothed.heldout_variance, heldout, LEVEL
        ),
        position_rmse=rmse(smoothed.position_mean, positions),
        position_rmse_measured=rmse(measured, positions),
        position_coverage=coverage(
            smoothed.position_mean, smoothed.position_variance, positions, LEVEL
        ),
        elevation_innovation_z2=float(np.mean(smoothed.elevation_innovations**2)),
        position_innovation_z2=float(np.mean(smoothed.position_innovations**2)),
        elevation_innovation_lag1=float(
            autocorrelation(smoothed.elevation_innovations, 1)[1]
        ),
        position_innovation_lag1=float(
            autocorrelation(smoothed.position_innovations, 1)[1]
        ),
        elevation_innovation_lag2=float(
            autocorrelation(smoothed.elevation_innovations, 2)[2]
        ),
        position_innovation_lag2=float(
            autocorrelation(smoothed.position_innovations, 2)[2]
        ),
        elevation_innovation_acf_max=acf_max(
            smoothed.elevation_innovations, config.diagnostics.max_lag
        ),
        position_innovation_acf_max=acf_max(
            smoothed.position_innovations, config.diagnostics.max_lag
        ),
        noise_factors=tuple(float(f) for f in np.exp(smoothed.log_noise)),
    )


def current_fields(results: Results) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    basis = results.config.current_basis()
    estimation = results.estimation
    estimate = np.stack(
        [np.asarray(f) for f in current_field(basis, jnp.asarray(estimation.beta))]
    )
    fields = np.stack([np.asarray(basis.ux), np.asarray(basis.uy)], axis=1)
    variance = np.einsum("rcij,rs,scij->cij", fields, estimation.covariance, fields)
    truth = np.stack([results.truth.ux, results.truth.uy])
    return truth, estimate, np.sqrt(np.clip(variance, 0.0, None))


def channel_se(results: Results) -> np.ndarray:
    config = results.config
    precision = np.diag(1 / np.asarray(config.current_basis().scale, np.float64) ** 2)
    return np.stack(
        [
            np.sqrt(np.diag(np.linalg.inv(np.asarray(info, np.float64) + precision)))
            for info in results.estimation.channel_information
        ]
    )


def current_metrics(results: Results) -> CurrentMetrics:
    config, estimation = results.config, results.estimation
    truth, estimate, std = current_fields(results)
    visited = np.any(results.region, axis=0)
    error = estimate - truth
    beta, se, true_beta = estimation.beta, estimation.se, results.true_beta
    difference = beta - true_beta
    information = np.linalg.inv(estimation.covariance)
    wald = float(difference @ information @ difference)
    ratio = 2 * (estimation.log_marginal - estimation.log_marginal_truth)
    names = config.parameter_names
    channels = channel_se(results)
    return CurrentMetrics(
        optimizer=config.estimation.optimizer.value,
        converged=estimation.converged,
        steps=int(estimation.log_marginals.size),
        elapsed=estimation.elapsed,
        final_improvement=float(estimation.improvements[-1]),
        current_rmse=float(np.sqrt(np.mean(np.sum(error**2, axis=0)[visited]))),
        current_rmse_zero=float(np.sqrt(np.mean(np.sum(truth**2, axis=0)[visited]))),
        current_coverage=float(
            np.mean((np.abs(error) <= half_width(LEVEL) * std)[:, visited])
        ),
        log_marginal_estimate=estimation.log_marginal,
        log_marginal_truth=estimation.log_marginal_truth,
        log_marginal_zero=estimation.log_marginal_zero,
        likelihood_ratio=ratio,
        likelihood_ratio_p=chi2_sf(ratio, beta.size),
        wald=wald,
        wald_p=chi2_sf(wald, beta.size),
        noise_factors=tuple(float(f) for f in np.exp(estimation.log_noise)),
        noise_log_se=tuple(float(s) for s in estimation.log_noise_se),
        parameters=tuple(
            Parameter(name, float(t), float(b), float(s), float(d / s), *map(float, c))
            for name, t, b, s, d, c in zip(
                names, true_beta, beta, se, difference, channels.T
            )
        ),
    )


def smoothed_track(results: Results, positions: np.ndarray) -> np.ndarray:
    config = results.config
    return np.asarray(
        reference_track(
            jnp.asarray(positions), config.record.interval, config.track_bandwidth
        )
    )


def trajectory_metrics(results: Results) -> TrajectoryMetrics:
    config, estimation = results.config, results.estimation
    mean = results.model == Trajectory.MEAN
    train = config.train
    track_rmse = rmse(
        smoothed_track(results, results.observations.positions[:, train]),
        smoothed_track(results, results.truth.positions[:, train]),
    )
    return TrajectoryMetrics(
        model=results.model.value,
        stokes_drift=tuple(float(d) for d in estimation.drift),
        drift_noise=(
            config.trajectory.drift_noise * float(np.exp(estimation.log_noise[2]))
            if mean
            else np.nan
        ),
        reference_track_rmse=track_rmse if mean else np.nan,
    )


def compute_metrics(results: Results) -> Metrics:
    return Metrics(
        coverage_level=LEVEL,
        trajectory=trajectory_metrics(results),
        data=data_metrics(results),
        known=wave_metrics(results, results.known),
        estimated=wave_metrics(results, results.estimated),
        current=current_metrics(results),
    )

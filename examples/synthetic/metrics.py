from dataclasses import dataclass

import jax.numpy as jnp
import numpy as np
from jax.scipy.special import gammaincc
from jax.scipy.stats import norm

from buoybayesianinference.model import current_field
from examples.synthetic.configs import parameter_names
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


@dataclass(frozen=True)
class Parameter:
    name: str
    truth: float
    estimate: float
    se: float
    z: float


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
    parameters: tuple[Parameter, ...]


@dataclass(frozen=True)
class Metrics:
    coverage_level: float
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
    names = parameter_names(config.current_model.order)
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
        parameters=tuple(
            Parameter(name, float(t), float(b), float(s), float(d / s))
            for name, t, b, s, d in zip(names, true_beta, beta, se, difference)
        ),
    )


def compute_metrics(results: Results) -> Metrics:
    return Metrics(
        coverage_level=LEVEL,
        data=data_metrics(results),
        known=wave_metrics(results, results.known),
        estimated=wave_metrics(results, results.estimated),
        current=current_metrics(results),
    )

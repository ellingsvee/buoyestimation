import time
from functools import partial
from dataclasses import dataclass

import jax
import jax.numpy as jnp
import numpy as np
from jax import Array

from buoyestimation.inference import (
    Measurements,
    Noise,
    Problem,
    chord_problem,
    estimate_current,
    fisher_information,
    innovations,
    log_marginal,
    mean_problem,
    reconstruct,
    scaled_noise,
    state_space,
    with_unresolved,
)
from buoyestimation.model import (
    CurrentModel,
    Modes,
    StochasticSponge,
    TimeQuadrature,
    Unresolved,
    band_modes,
    build_dynamics,
    elevation_rows,
    encounter_frequency,
    gauss_legendre,
    gauss_legendre_error,
    known_current,
    mean_stokes_drift,
    sponge_profile,
    stochastic_sponge,
    stokes_drift,
    unresolved,
)
from buoyestimation.model.observations import elevation_operator
from examples.synthetic.configs import Config, Trajectory, load_config
from examples.synthetic.data import (
    Estimation,
    Observations,
    Smoothed,
    Truth,
    load,
    observations_path,
    save,
    truth_path,
)


@dataclass(frozen=True)
class Setting:
    model: Trajectory
    modes: Modes
    sponge: StochasticSponge
    quadrature: TimeQuadrature
    drift: Array
    unresolved: Unresolved


def model_drift(
    config: Config, model: Trajectory, modes: Modes, quadrature: TimeQuadrature
) -> Array:
    vertical = config.waves.vertical_stokes
    match model:
        case Trajectory.CHORD:
            return stokes_drift(
                modes, config.band, config.spectrum, quadrature, config.support, vertical
            )
        case Trajectory.MEAN:
            return mean_stokes_drift(config.spectrum, config.support, vertical)


def build_setting(config: Config, model: Trajectory) -> Setting:
    grid = config.window.grid
    modes = band_modes(grid, config.spectrum, config.band)
    quadrature = gauss_legendre(config.trajectory.time_nodes, config.record.interval)
    return Setting(
        model=model,
        modes=modes,
        sponge=stochastic_sponge(
            modes, sponge_profile(grid, config.sponge, config.spectrum)
        ),
        quadrature=quadrature,
        drift=model_drift(config, model, modes, quadrature),
        unresolved=unresolved(config.band, config.spectrum, config.support),
    )


def training_problem(
    config: Config,
    setting: Setting,
    current: CurrentModel,
    observations: Observations,
) -> Problem:
    train = config.train
    dynamics = build_dynamics(
        setting.modes,
        current,
        setting.sponge,
        config.waves.depth,
        config.record.interval,
    )
    measurements = Measurements(
        elevation=jnp.asarray(observations.elevations[:, train]),
        positions=jnp.asarray(observations.positions[:, train]),
    )
    noise = with_unresolved(
        Noise(
            elevation=jnp.asarray(config.buoys.elevation_noise_std**2),
            position=config.buoys.position_noise_std**2 * jnp.eye(2),
            drift=jnp.asarray(config.trajectory.drift_noise),
        ),
        setting.unresolved,
    )
    match setting.model:
        case Trajectory.CHORD:
            return chord_problem(
                setting.modes,
                dynamics,
                current,
                measurements,
                noise,
                setting.quadrature,
                setting.drift,
            )
        case Trajectory.MEAN:
            return mean_problem(
                setting.modes,
                dynamics,
                current,
                measurements,
                noise,
                config.track_bandwidth,
                setting.drift,
            )


@jax.jit
def standardized_innovations(problem: Problem, beta: Array) -> Array:
    _, rest = innovations(state_space(problem, beta))
    return rest.residual / jnp.sqrt(jnp.diagonal(rest.cov, axis1=-2, axis2=-1))


def as_vectors(stacked: np.ndarray, n_buoys: int) -> np.ndarray:
    return np.swapaxes(stacked.reshape(stacked.shape[0], 2, n_buoys), 1, 2)


def smooth(
    config: Config,
    setting: Setting,
    problem: Problem,
    beta: Array,
    observations: Observations,
    log_noise: np.ndarray,
) -> Smoothed:
    grid, n_train = config.window.grid, config.train.size
    field_rows = elevation_rows(setting.modes, grid.points).astype(jnp.float32)
    heldout_rows = elevation_operator(
        setting.modes, jnp.asarray(observations.positions[:, config.heldout])
    ).astype(jnp.float32)
    start = time.perf_counter()
    result = jax.block_until_ready(reconstruct(problem, beta, field_rows, heldout_rows))
    elapsed = time.perf_counter() - start
    z = np.asarray(standardized_innovations(problem, beta))
    shape = (-1, grid.ny, grid.nx)
    unresolved_variance = float(setting.unresolved.elevation)
    return Smoothed(
        field_mean=np.asarray(result.field.mean).reshape(shape),
        field_variance=np.asarray(result.field.variance).reshape(shape)
        + unresolved_variance,
        heldout_mean=np.asarray(result.points.mean),
        heldout_variance=np.asarray(result.points.variance) + unresolved_variance,
        position_mean=np.asarray(result.positions.mean),
        position_variance=np.asarray(result.positions.variance),
        center_mean=np.asarray(result.centers.mean),
        center_variance=np.asarray(result.centers.variance),
        elevation_innovations=z[:, :n_train],
        position_innovations=as_vectors(z[:, n_train:], n_train),
        log_likelihood=float(result.log_likelihood),
        elapsed=elapsed,
        log_noise=np.asarray(log_noise),
    )


def known_noise(config: Config, problem: Problem) -> np.ndarray:
    estimation = config.estimation
    result = estimate_current(
        problem,
        estimation.method,
        tolerance=estimation.tolerance,
        max_steps=estimation.max_steps,
        noise_scale=estimation.noise_scale,
    )
    return result.log_noise


def report_noise(label: str, log_noise: np.ndarray) -> None:
    print(f"{label}: noise variance factors {np.round(np.exp(log_noise), 3)}")


SILENCED = float(np.log(1e6))


def channel_information(problem: Problem, beta: Array) -> np.ndarray:
    def information(log_factors: tuple[float, float]) -> np.ndarray:
        silenced = scaled_noise(problem, jnp.asarray(log_factors, jnp.float32))
        model = partial(state_space, silenced)
        return np.asarray(fisher_information(model, beta.astype(jnp.float32)))

    return np.stack(
        [information(f) for f in ((0.0, 0.0), (SILENCED, 0.0), (0.0, SILENCED))]
    )


def likelihood_slices(
    config: Config, problem: Problem, beta: np.ndarray, width: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    estimation = config.estimation
    grid = np.linspace(-1.0, 1.0, estimation.slice_points)
    offsets = np.stack(
        [estimation.slice_width * width[i] * grid for i in estimation.slice_parameters]
    )
    values = np.array(
        [
            [
                float(log_marginal(problem, jnp.asarray(beta).at[i].add(float(offset))))
                for offset in row
            ]
            for i, row in zip(estimation.slice_parameters, offsets)
        ]
    )
    return offsets, values


def estimate(
    config: Config, setting: Setting, problem: Problem, current: CurrentModel
) -> Estimation:
    estimation = config.estimation
    start = time.perf_counter()
    result = estimate_current(
        problem,
        estimation.method,
        scale=current.scale,
        tolerance=estimation.tolerance,
        max_steps=estimation.max_steps,
        noise_scale=estimation.noise_scale,
    )
    elapsed = time.perf_counter() - start
    problem = scaled_noise(problem, jnp.asarray(result.log_noise))
    se = np.sqrt(np.abs(np.diag(result.covariance)))
    width = np.where(np.isfinite(se) & (se > 0), se, np.asarray(current.scale))
    offsets, values = likelihood_slices(config, problem, result.beta, width)
    truth = (
        float(log_marginal(problem, jnp.asarray(config.current.coefficients)))
        if config.in_family
        else np.nan
    )
    return Estimation(
        beta=result.beta,
        covariance=result.covariance,
        iterates=result.iterates,
        log_marginals=result.log_marginals,
        gradients=result.gradients,
        improvements=result.improvements,
        converged=result.converged,
        log_marginal_truth=truth,
        log_marginal_zero=float(log_marginal(problem, jnp.zeros(result.beta.size))),
        slice_offsets=offsets,
        slice_values=values,
        elapsed=elapsed,
        log_noise=result.log_noise,
        log_noise_se=result.log_noise_se,
        channel_information=channel_information(problem, jnp.asarray(result.beta)),
        drift=np.asarray(setting.drift),
    )


def report_unresolved(config: Config, setting: Setting) -> None:
    waves = setting.unresolved
    elevation = float(jnp.sqrt(waves.elevation))
    displacement = np.sqrt(np.diag(np.asarray(waves.displacement)))
    print(
        f"unresolved eta std {elevation:.3f} m "
        f"(noise {config.buoys.elevation_noise_std:.3f} m), "
        f"displacement std {displacement[0]:.3f}, {displacement[1]:.3f} m "
        f"(noise {config.buoys.position_noise_std:.3f} m)"
    )
    print(f"Stokes drift {np.asarray(setting.drift)} m/s")


def report_quadrature(config: Config, setting: Setting, positions: np.ndarray) -> None:
    if setting.model != Trajectory.CHORD:
        return
    frequency = encounter_frequency(setting.modes, positions, config.record.interval)
    bound = gauss_legendre_error(
        config.trajectory.time_nodes, frequency * config.record.interval
    )
    print(f"{config.trajectory.time_nodes} time nodes, quadrature error bound {bound:.1e}")


def fit_model(
    config: Config, model: Trajectory, observations: Observations, truth: Truth
) -> None:
    output = config.model_dir(model)
    setting = build_setting(config, model)
    print(f"{config.name} [{model.value}]: {setting.modes.dim} wave states")
    report_unresolved(config, setting)
    report_quadrature(config, setting, observations.positions[:, config.train])

    oracle = known_current(jnp.asarray(truth.ux), jnp.asarray(truth.uy))
    problem = training_problem(config, setting, oracle, observations)
    log_noise = known_noise(config, problem)
    report_noise("known current", log_noise)
    problem = scaled_noise(problem, jnp.asarray(log_noise))
    known = smooth(config, setting, problem, jnp.zeros(0), observations, log_noise)
    save(known, output / "known.npz")
    print(f"known current: smoothed in {known.elapsed:.1f} s")

    basis = config.current_basis()
    problem = training_problem(config, setting, basis, observations)
    estimation = estimate(config, setting, problem, basis)
    save(estimation, output / "estimation.npz")
    print(
        f"{config.estimation.optimizer.value}: {estimation.log_marginals.size} steps "
        f"in {estimation.elapsed:.1f} s, converged {estimation.converged}"
    )
    report_noise("estimated current", estimation.log_noise)
    problem = scaled_noise(problem, jnp.asarray(estimation.log_noise))
    estimated = smooth(
        config,
        setting,
        problem,
        jnp.asarray(estimation.beta),
        observations,
        estimation.log_noise,
    )
    save(estimated, output / "estimated.npz")
    print(f"estimated current: smoothed in {estimated.elapsed:.1f} s")


def main() -> None:
    config = load_config()
    observations = load(Observations, observations_path(config.output_dir))
    truth = load(Truth, truth_path(config.output_dir))
    for model in config.trajectory.models:
        fit_model(config, model, observations, truth)


if __name__ == "__main__":
    main()

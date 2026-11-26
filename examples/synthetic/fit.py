import time
from dataclasses import dataclass

import jax
import jax.numpy as jnp
import numpy as np
from jax import Array

from buoybayesianinference.inference import (
    Measurements,
    Noise,
    Problem,
    build_problem,
    estimate_current,
    innovations,
    log_marginal,
    reconstruct,
    state_space,
)
from buoybayesianinference.model import (
    CurrentModel,
    Modes,
    StochasticSponge,
    TimeQuadrature,
    band_modes,
    build_dynamics,
    elevation_rows,
    encounter_frequency,
    gauss_legendre,
    gauss_legendre_error,
    known_current,
    sponge_profile,
    stochastic_sponge,
    stokes_drift,
)
from buoybayesianinference.model.observations import elevation_operator
from examples.synthetic.configs import Config, load_config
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
    modes: Modes
    sponge: StochasticSponge
    quadrature: TimeQuadrature
    drift: Array


def build_setting(config: Config) -> Setting:
    grid = config.window.grid
    modes = band_modes(grid, config.spectrum, config.band)
    quadrature = gauss_legendre(config.model.time_nodes, config.record.interval)
    return Setting(
        modes=modes,
        sponge=stochastic_sponge(
            modes, sponge_profile(grid, config.sponge, config.spectrum)
        ),
        quadrature=quadrature,
        drift=stokes_drift(
            modes, config.band, config.spectrum, quadrature, config.support
        ),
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
    noise = Noise(
        elevation=jnp.asarray(config.buoys.elevation_noise_std**2),
        position=config.buoys.position_noise_std**2 * jnp.eye(2),
    )
    return build_problem(
        setting.modes,
        dynamics,
        current,
        measurements,
        noise,
        setting.quadrature,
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
    return Smoothed(
        field_mean=np.asarray(result.field.mean).reshape(shape),
        field_variance=np.asarray(result.field.variance).reshape(shape),
        heldout_mean=np.asarray(result.points.mean),
        heldout_variance=np.asarray(result.points.variance),
        position_mean=np.asarray(result.positions.mean),
        position_variance=np.asarray(result.positions.variance),
        elevation_innovations=z[:, :n_train],
        position_innovations=as_vectors(z[:, n_train:], n_train),
        log_likelihood=float(result.log_likelihood),
        elapsed=elapsed,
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


def estimate(config: Config, problem: Problem, current: CurrentModel) -> Estimation:
    estimation = config.estimation
    start = time.perf_counter()
    result = estimate_current(
        problem,
        estimation.method,
        scale=current.scale,
        tolerance=estimation.tolerance,
        max_steps=estimation.max_steps,
    )
    elapsed = time.perf_counter() - start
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
    )


def report_quadrature(config: Config, setting: Setting, positions: np.ndarray) -> None:
    frequency = encounter_frequency(setting.modes, positions, config.record.interval)
    bound = gauss_legendre_error(
        config.model.time_nodes, frequency * config.record.interval
    )
    print(f"{config.model.time_nodes} time nodes, quadrature error bound {bound:.1e}")


def main() -> None:
    config = load_config()
    output = config.output_dir
    observations = load(Observations, observations_path(output))
    setting = build_setting(config)
    print(f"{config.name}: {setting.modes.dim} wave states")
    report_quadrature(config, setting, observations.positions[:, config.train])

    truth = load(Truth, truth_path(output))
    oracle = known_current(jnp.asarray(truth.ux), jnp.asarray(truth.uy))
    problem = training_problem(config, setting, oracle, observations)
    known = smooth(config, setting, problem, jnp.zeros(0), observations)
    save(known, output / "known.npz")
    print(f"known current: smoothed in {known.elapsed:.1f} s")

    basis = config.current_basis()
    problem = training_problem(config, setting, basis, observations)
    estimation = estimate(config, problem, basis)
    save(estimation, output / "estimation.npz")
    print(
        f"{config.estimation.optimizer.value}: {estimation.log_marginals.size} steps "
        f"in {estimation.elapsed:.1f} s, converged {estimation.converged}"
    )
    estimated = smooth(
        config, setting, problem, jnp.asarray(estimation.beta), observations
    )
    save(estimated, output / "estimated.npz")
    print(f"estimated current: smoothed in {estimated.elapsed:.1f} s")


if __name__ == "__main__":
    main()

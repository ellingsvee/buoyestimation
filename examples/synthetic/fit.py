import time
from dataclasses import dataclass

import jax
import jax.numpy as jnp
import numpy as np
from jax import Array

from buoyestimation.inference import (
    Problem,
    build_problem,
    estimate_current,
    innovations,
    log_marginal,
    reconstruct,
    scaled_noise,
    state_space,
)
from buoyestimation.model import (
    CurrentModel,
    Modes,
    StochasticSponge,
    band_modes,
    build_dynamics,
    elevation_operator,
    elevation_rows,
    known_current,
    sponge_profile,
    stochastic_sponge,
    unresolved_variance,
)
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
    unresolved: float


def build_setting(config: Config) -> Setting:
    grid = config.window.grid
    modes = band_modes(grid, config.spectrum, config.band)
    return Setting(
        modes=modes,
        sponge=stochastic_sponge(
            modes, sponge_profile(grid, config.sponge, config.spectrum)
        ),
        unresolved=float(
            unresolved_variance(config.band, config.spectrum, config.support)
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
    return build_problem(
        setting.modes,
        dynamics,
        observations.positions[:, train],
        observations.elevations[:, train],
        jnp.asarray(config.buoys.elevation_noise_std**2 + setting.unresolved),
    )


@jax.jit
def standardized_innovations(problem: Problem, beta: Array) -> Array:
    _, rest = innovations(state_space(problem, beta))
    return rest.residual / jnp.sqrt(jnp.diagonal(rest.cov, axis1=-2, axis2=-1))


def smooth(
    config: Config,
    setting: Setting,
    problem: Problem,
    beta: Array,
    observations: Observations,
    log_noise: np.ndarray,
) -> Smoothed:
    grid = config.window.grid
    field_rows = elevation_rows(setting.modes, grid.points).astype(jnp.float32)
    heldout_rows = elevation_operator(
        setting.modes, jnp.asarray(observations.positions[:, config.heldout])
    ).astype(jnp.float32)
    start = time.perf_counter()
    result = jax.block_until_ready(reconstruct(problem, beta, field_rows, heldout_rows))
    elapsed = time.perf_counter() - start
    shape = (-1, grid.ny, grid.nx)
    return Smoothed(
        field_mean=np.asarray(result.field.mean).reshape(shape),
        field_variance=np.asarray(result.field.variance).reshape(shape)
        + setting.unresolved,
        heldout_mean=np.asarray(result.points.mean),
        heldout_variance=np.asarray(result.points.variance) + setting.unresolved,
        innovations=np.asarray(standardized_innovations(problem, beta)),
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
    print(f"{label}: noise variance factor {np.round(np.exp(log_noise), 3)}")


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
    )


def main() -> None:
    config = load_config()
    output = config.output_dir
    observations = load(Observations, observations_path(output))
    truth = load(Truth, truth_path(output))
    setting = build_setting(config)
    print(f"{config.name}: {setting.modes.dim} wave states")
    print(
        f"unresolved eta std {np.sqrt(setting.unresolved):.3f} m "
        f"(noise {config.buoys.elevation_noise_std:.3f} m)"
    )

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
    estimation = estimate(config, problem, basis)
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


if __name__ == "__main__":
    main()

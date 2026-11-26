import time

import jax
import jax.numpy as jnp
import numpy as np

from examples.synthetic.truth import (
    Recording,
    add_noise,
    deploy_swarm,
    sample_initial_condition,
    simulate_truth,
)
from buoyestimation.wacuba import (
    WaveModel,
    build_environment,
    flat_dtn,
    propagate,
)
from examples.synthetic.configs import Config, load_config
from examples.synthetic.data import (
    Observations,
    Truth,
    observations_path,
    save,
    truth_path,
)


def truth_model(config: Config) -> WaveModel:
    grid, depth = config.truth_grid, config.waves.depth
    ux, uy = config.true_current(grid, (0.0, 0.0))
    return WaveModel(
        grid,
        flat_dtn(grid, depth),
        build_environment(grid, depth, ux, uy),
        jnp.zeros((grid.ny, grid.nx)),
    )


def recording(config: Config) -> Recording:
    return Recording(
        dt=config.truth.dt,
        steps_per_record=round(config.record.interval / config.truth.dt),
        n_records=config.record.steps,
        window=config.window.slices,
        vertical_stokes=config.waves.vertical_stokes,
    )


def generate(config: Config) -> tuple[Observations, Truth]:
    truth, window = config.truth, config.window
    initial_key, swarm_key, elevation_key, position_key = jax.random.split(
        jax.random.key(truth.seed), 4
    )
    model = truth_model(config)
    eta, phi = sample_initial_condition(
        config.truth_grid, config.spectrum, initial_key, config.support
    )
    eta, phi = jax.jit(propagate, static_argnums=(1, 2))(
        model, truth.dt, round(truth.spinup / truth.dt), eta, phi
    )
    buoys = deploy_swarm(
        window.center, config.buoys.swarm_radius, config.buoys.count, swarm_key
    )
    record = simulate_truth(model, eta, phi, buoys, recording(config))
    positions = record.positions - jnp.asarray(window.origin)
    ux, uy = config.true_current(window.grid, window.origin)
    observations = Observations(
        times=config.times,
        positions=np.asarray(
            add_noise(positions, config.buoys.position_noise_std, position_key)
        ),
        elevations=np.asarray(
            add_noise(
                record.elevations, config.buoys.elevation_noise_std, elevation_key
            )
        ),
    )
    return observations, Truth(
        eta=np.asarray(record.eta),
        positions=np.asarray(positions),
        elevations=np.asarray(record.elevations),
        ux=np.asarray(ux),
        uy=np.asarray(uy),
    )


def main() -> None:
    config = load_config()
    start = time.perf_counter()
    observations, truth = generate(config)
    save(observations, observations_path(config.output_dir))
    save(truth, truth_path(config.output_dir))
    lower, upper = truth.positions.min(axis=(0, 1)), truth.positions.max(axis=(0, 1))
    print(f"{config.name}: generated in {time.perf_counter() - start:.1f} s")
    print(f"eta std in window {truth.eta.std():.3f} m")
    print(
        f"buoys within x [{lower[0]:.0f}, {upper[0]:.0f}] m, y [{lower[1]:.0f}, {upper[1]:.0f}] m"
    )
    print(f"window {config.window.grid.lx:.0f} m, sponge {config.sponge.width:.0f} m")


if __name__ == "__main__":
    main()

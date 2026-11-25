import time

import jax
import numpy as np

from buoybayesianinference.wacuba import (
    WaveModel,
    build_environment,
    build_sponge,
    energy_density,
    precompute_dtn,
    simulate,
)
from examples.wacuba.setup import RefractionCase, OUTPUT_DIR


def run_jax(case: RefractionCase) -> dict[str, np.ndarray]:
    start = time.perf_counter()
    dtn = jax.block_until_ready(precompute_dtn(case.grid, case.depth, case.k_cutoff))
    precompute_time = time.perf_counter() - start
    model = WaveModel(
        case.grid,
        dtn,
        build_environment(case.grid, case.depth, 0.0, 0.0),
        build_sponge(case.grid, case.sponge_width, case.sigma_max),
    )
    run = jax.jit(simulate, static_argnums=(3, 4, 5))
    jax.block_until_ready(
        run(
            model,
            *case.initial_condition,
            case.dt,
            case.n_snapshots,
            case.steps_per_snapshot,
        )
    )
    start = time.perf_counter()
    etas, phis = jax.block_until_ready(
        run(
            model,
            *case.initial_condition,
            case.dt,
            case.n_snapshots,
            case.steps_per_snapshot,
        )
    )
    simulate_time = time.perf_counter() - start
    energy = jax.vmap(lambda e, p: energy_density(model, e, p))(etas, phis)
    return dict(
        eta=np.asarray(etas),
        phi=np.asarray(phis),
        energy=np.asarray(energy),
        precompute_time=precompute_time,
        simulate_time=simulate_time,
    )


def main() -> None:
    case = RefractionCase()
    results = run_jax(case)

    times = case.dt * case.steps_per_snapshot * np.arange(case.n_snapshots + 1)
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    np.savez(
        OUTPUT_DIR / "simulation.npz",
        times=times,
        **{f"jax_{k}": v for k, v in results.items()},
    )

    print(
        f"precompute {results['precompute_time']:.2f} s, simulate {results['simulate_time']:.2f} s"
    )


if __name__ == "__main__":
    main()

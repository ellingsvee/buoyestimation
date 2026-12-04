from pathlib import Path

import numpy as np

from buoyestimation.plotting import (
    ENERGY_CMAP,
    ERROR_CMAP,
    STD_CMAP,
    WATER_CMAP,
    animate_field,
    animate_tracks,
)
from examples.synthetic.figures import draw_current, draw_sponge, prior_std
from examples.synthetic.metrics import current_fields
from examples.synthetic.configs import load_config
from examples.synthetic.results import Results, load_results

FRAME_STEP = 2


def buoy_paths(results: Results, frames: slice) -> dict:
    config, positions = results.config, results.truth.positions[frames]
    return dict(
        positions=positions[:, config.train],
        heldout=positions[:, config.heldout],
        overlay=lambda ax: draw_sponge(results, ax),
    )


def animate_waves(results: Results, directory: Path, frames: slice) -> None:
    grid = results.config.window.grid
    x, y = np.asarray(grid.x), np.asarray(grid.y)
    times = results.config.times[frames]
    truth = results.truth.eta[frames]
    vmax = float(np.quantile(np.abs(results.truth.eta), 0.995))
    std_max = prior_std(results)
    fields = {("truth", "eta"): (truth, WATER_CMAP, -vmax, vmax, r"$\eta$ [m]")}
    for key, smoothed in results.smoothers:
        mean = smoothed.field_mean[frames]
        variance = smoothed.field_variance[frames]
        fields |= {
            (key, "eta_mean"): (mean, WATER_CMAP, -vmax, vmax, r"$\hat\eta$ [m]"),
            (key, "eta_error"): (
                mean - truth,
                ERROR_CMAP,
                -vmax,
                vmax,
                r"$\hat\eta - \eta$ [m]",
            ),
            (key, "eta_std"): (
                np.sqrt(variance),
                STD_CMAP,
                0.0,
                std_max,
                r"predictive std [m]",
            ),
            (key, "eta_reduction"): (
                1.0 - variance / std_max**2,
                ENERGY_CMAP,
                0.0,
                1.0,
                r"variance reduction $1 - \sigma^2_{\eta\mid y} / \sigma^2_\eta$",
            ),
        }
    buoys = buoy_paths(results, frames)
    for (folder, name), (values, cmap, low, high, label) in fields.items():
        animate_field(
            directory / folder / f"{name}.gif",
            x,
            y,
            values,
            times,
            cmap=cmap,
            vmin=low,
            vmax=high,
            label=label,
            **buoys,
        )


def animate_currents(results: Results, directory: Path, frames: slice) -> None:
    grid = results.config.window.grid
    x, y = np.asarray(grid.x), np.asarray(grid.y)
    truth, estimate, _ = current_fields(results)
    vmax = max(float(np.hypot(*truth).max()), float(np.hypot(*estimate).max()))
    buoys = buoy_paths(results, frames)
    for name, (ux, uy), label in (
        ("truth", truth, r"$|U|$ [m/s]"),
        ("estimated", estimate, r"$|\hat U|$ [m/s]"),
    ):
        animate_tracks(
            directory / name / "current_tracks.gif",
            x,
            y,
            results.config.times[frames],
            lambda ax, ux=ux, uy=uy: draw_current(results, ax, ux, uy, vmax),
            label=label,
            **buoys,
        )


def animate_all(results: Results, directory: Path) -> None:
    frames = slice(0, None, FRAME_STEP)
    animate_waves(results, directory, frames)
    animate_currents(results, directory, frames)


def main() -> None:
    config = load_config()
    for model in config.trajectory.models:
        animate_all(load_results(config, model), config.animation_dir(model))


if __name__ == "__main__":
    main()

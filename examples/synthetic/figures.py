import re
from collections.abc import Callable
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.axes import Axes
from matplotlib.collections import QuadMesh
from matplotlib.patches import Rectangle

from buoybayesianinference.plotting import (
    ERROR_CMAP,
    METHOD_COLORS,
    SPEED_CMAP,
    STD_CMAP,
    TRACE_STYLE,
    WATER_CMAP,
    plot_field,
    plot_lines,
    save_figure,
)
from buoybayesianinference.plotting.palette import BUOY_COLOR, HELDOUT_COLOR, OUTLINE
from buoybayesianinference.prior import spectral_variance
from examples.synthetic.configs import parameter_names
from examples.synthetic.metrics import (
    LEVEL,
    autocorrelation,
    coverage,
    current_fields,
    half_width,
)
from examples.synthetic.data import Smoothed
from examples.synthetic.results import LABELS, Results

TRUTH = "truth"
MEASURED = "measured"
COLORS = {TRUTH: METHOD_COLORS["truth"], MEASURED: METHOD_COLORS["kriging"]} | {
    label: METHOD_COLORS[key] for key, label in LABELS.items()
}
LEVELS = np.linspace(0.05, 0.99, 30)
DISTANCE_BIN = 20.0
ZOOM_STEPS = 30
HISTOGRAM_BINS = 60


def slug(name: str) -> str:
    return re.sub(r"[^A-Za-z0-9]+", "_", name).strip("_")


def window_axes(results: Results, size: float = 7.0) -> tuple[plt.Figure, Axes]:
    length = results.config.window.grid.lx
    fig, ax = plt.subplots(figsize=(size, size), layout="constrained")
    ax.set_aspect("equal")
    ax.set_xlim(0, length)
    ax.set_ylim(0, length)
    ax.set_xlabel(r"$x$ [m]")
    ax.set_ylabel(r"$y$ [m]")
    return fig, ax


def draw_sponge(results: Results, ax: Axes) -> None:
    length, width = results.config.window.grid.lx, results.config.sponge.width
    ax.add_patch(
        Rectangle(
            (width, width),
            length - 2 * width,
            length - 2 * width,
            fill=False,
            linestyle="--",
            edgecolor="black",
            linewidth=1.0,
        )
    )


def plot_data_tracks(results: Results, directory: Path) -> None:
    config, truth = results.config, results.truth
    fig, ax = window_axes(results)
    draw_sponge(results, ax)
    groups = (
        (config.train, BUOY_COLOR, "o", "training"),
        (config.heldout, HELDOUT_COLOR, "^", "held out"),
    )
    for buoys, color, marker, label in groups:
        for track in np.moveaxis(truth.positions[:, buoys], 1, 0):
            ax.plot(track[:, 0], track[:, 1], color="black", linewidth=0.8)
        start = truth.positions[0, buoys]
        ax.scatter(
            start[:, 0], start[:, 1], color=color, marker=marker, label=label, **OUTLINE
        )
    ax.legend(frameon=True, framealpha=0.9, edgecolor="none", fontsize=14)
    save_figure(fig, directory / "tracks.pdf")


def plot_data_track_zoom(results: Results, directory: Path) -> None:
    buoy = results.config.train[results.config.diagnostics.series_buoy]
    steps = slice(0, ZOOM_STEPS)
    true = results.truth.positions[steps, buoy]
    measured = results.observations.positions[steps, buoy]
    fig, ax = plt.subplots(figsize=(7.0, 6.0), layout="constrained")
    ax.plot(
        true[:, 0], true[:, 1], "-o", color=COLORS[TRUTH], markersize=3, label=TRUTH
    )
    ax.plot(
        measured[:, 0],
        measured[:, 1],
        "x",
        color=COLORS[MEASURED],
        markersize=6,
        label=MEASURED,
    )
    ax.set_aspect("equal")
    ax.set_xlabel(r"$x$ [m]")
    ax.set_ylabel(r"$y$ [m]")
    ax.legend(frameon=True, framealpha=0.9, edgecolor="none", fontsize=14)
    save_figure(fig, directory / "track_zoom.pdf")


def series_window(results: Results) -> np.ndarray:
    d, times = results.config.diagnostics, results.config.times
    return (times >= d.series_start) & (times <= d.series_start + d.series_duration)


def plot_data_elevation(results: Results, directory: Path) -> None:
    buoy = results.config.train[results.config.diagnostics.series_buoy]
    window = series_window(results)
    times = results.config.times[window]
    plot_lines(
        directory / "elevation.pdf",
        {
            TRUTH: (times, results.truth.elevations[window, buoy]),
            MEASURED: (times, results.observations.elevations[window, buoy]),
        },
        xlabel=r"$t$ [s]",
        ylabel=r"$\eta$ at buoy [m]",
        colors=COLORS,
        styles={MEASURED: "x"},
        size=(10.0, 4.5),
    )


def plot_data_increments(results: Results, directory: Path) -> None:
    config = results.config
    buoy = config.train[config.diagnostics.series_buoy]
    window = series_window(results)[1:]
    times = config.times[1:][window]
    true = np.diff(results.truth.positions[:, buoy, 0])[window]
    measured = np.diff(results.observations.positions[:, buoy, 0])[window]
    mean = np.full(times.size, results.true_beta[0] * config.record.interval)
    plot_lines(
        directory / "increments.pdf",
        {
            TRUTH: (times, true),
            MEASURED: (times, measured),
            r"$U_x \Delta t$": (times, mean),
        },
        xlabel=r"$t$ [s]",
        ylabel=r"$x$ displacement per step [m]",
        colors=COLORS | {r"$U_x \Delta t$": "grey"},
        styles={MEASURED: "x", r"$U_x \Delta t$": "--"},
        size=(10.0, 4.5),
    )


def optimization_gaps(results: Results) -> tuple[np.ndarray, float, float]:
    estimation = results.estimation
    best = max(float(estimation.log_marginals.max()), estimation.log_marginal_truth)
    floor = 1e-3
    gaps = np.maximum(best - estimation.log_marginals, floor)
    return gaps, max(best - estimation.log_marginal_truth, floor), floor


def plot_optimization_loss(results: Results, directory: Path) -> None:
    gaps, truth_gap, _ = optimization_gaps(results)
    steps = np.arange(gaps.size)
    p = results.estimation.beta.size
    plot_lines(
        directory / "loss.pdf",
        {
            "iterate": (steps, gaps),
            TRUTH: (steps, np.full(steps.size, truth_gap)),
            r"$p/2$": (steps, np.full(steps.size, p / 2)),
        },
        xlabel="iteration",
        ylabel=r"$\max \ell - \ell(\beta)$",
        colors={
            "iterate": METHOD_COLORS["estimated"],
            TRUTH: "black",
            r"$p/2$": "grey",
        },
        styles={"iterate": "-o", TRUTH: "--", r"$p/2$": ":"},
        logy=True,
    )


def plot_optimization_improvement(results: Results, directory: Path) -> None:
    improvements = np.abs(results.estimation.improvements)
    plot_lines(
        directory / "improvement.pdf",
        {
            "predicted": (np.arange(improvements.size), improvements),
            "tolerance": (
                np.arange(improvements.size),
                np.full(improvements.size, results.config.estimation.tolerance),
            ),
        },
        xlabel="iteration",
        ylabel=r"predicted improvement $|\nabla\ell^\top \Delta\beta|$",
        colors={"predicted": METHOD_COLORS["estimated"], "tolerance": "black"},
        styles={"predicted": "-o", "tolerance": "--"},
        logy=True,
    )


def plot_optimization_parameters(results: Results, directory: Path) -> None:
    estimation = results.estimation
    reference = results.true_beta if results.config.in_family else estimation.beta
    z = (estimation.iterates - reference) / estimation.se
    fig, ax = plt.subplots(figsize=(8.0, 4.5), layout="constrained")
    ax.plot(np.arange(z.shape[0]), z, color=METHOD_COLORS["estimated"], alpha=0.6)
    for bound in (-half_width(0.95), half_width(0.95)):
        ax.axhline(bound, color="black", linestyle="--", linewidth=1.0)
    ax.set_yscale("symlog", linthresh=3.0)
    ax.set_xlabel("iteration")
    ax.set_ylabel(r"$(\beta_k - \beta^\ast) / \mathrm{se}$")
    save_figure(fig, directory / "parameters.pdf")


def plot_parameter_estimates(results: Results, directory: Path) -> None:
    estimation = results.estimation
    names = parameter_names(results.config.current_model.order)
    index = np.arange(len(names))
    fig, ax = plt.subplots(figsize=(10.0, 4.5), layout="constrained")
    ax.errorbar(
        index,
        estimation.beta,
        yerr=half_width(0.95) * estimation.se,
        fmt="o",
        color=METHOD_COLORS["estimated"],
        capsize=3,
        label="estimate, 95\\%",
    )
    if results.config.in_family:
        ax.scatter(index, results.true_beta, marker="x", color="black", label=TRUTH)
    ax.axhline(0.0, color="grey", linewidth=0.8)
    ax.set_xticks(index, [slug(n) for n in names], rotation=60, fontsize=11)
    ax.set_ylabel(r"$\beta$ [m/s]")
    ax.legend(frameon=True, framealpha=0.9, edgecolor="none", fontsize=14)
    save_figure(fig, directory / "estimates.pdf")


def plot_parameter_z(results: Results, directory: Path) -> None:
    if not results.config.in_family:
        return
    estimation = results.estimation
    names = parameter_names(results.config.current_model.order)
    z = (estimation.beta - results.true_beta) / estimation.se
    index = np.arange(z.size)
    fig, ax = plt.subplots(figsize=(10.0, 4.5), layout="constrained")
    ax.bar(index, z, color=METHOD_COLORS["estimated"])
    for bound in (-half_width(0.95), half_width(0.95)):
        ax.axhline(bound, color="black", linestyle="--", linewidth=1.0)
    ax.set_xticks(index, [slug(n) for n in names], rotation=60, fontsize=11)
    ax.set_ylabel(r"$(\hat\beta - \beta) / \mathrm{se}$")
    save_figure(fig, directory / "z_scores.pdf")


def plot_parameter_correlation(results: Results, directory: Path) -> None:
    covariance = results.estimation.covariance
    se = np.sqrt(np.diag(covariance))
    correlation = covariance / np.outer(se, se)
    names = [slug(n) for n in parameter_names(results.config.current_model.order)]
    index = np.arange(len(names))
    fig, ax = plt.subplots(figsize=(8.0, 7.0), layout="constrained")
    mesh = ax.imshow(correlation, cmap=ERROR_CMAP, vmin=-1.0, vmax=1.0)
    ax.set_xticks(index, names, rotation=90, fontsize=10)
    ax.set_yticks(index, names, fontsize=10)
    fig.colorbar(mesh, ax=ax, label="correlation", shrink=0.9)
    save_figure(fig, directory / "correlation.pdf")


def plot_likelihood_slices(results: Results, directory: Path) -> None:
    estimation, config = results.estimation, results.config
    names = parameter_names(config.current_model.order)
    information = np.linalg.inv(estimation.covariance)
    rows = zip(
        config.estimation.slice_parameters,
        estimation.slice_offsets,
        estimation.slice_values,
    )
    for i, offsets, values in rows:
        fig, ax = plt.subplots(figsize=(7.0, 4.5), layout="constrained")
        fine = np.linspace(offsets[0], offsets[-1], 200)
        ax.plot(
            fine,
            -0.5 * information[i, i] * fine**2,
            "--",
            color="grey",
            label="quadratic",
        )
        ax.plot(
            offsets,
            values - estimation.log_marginal,
            "o",
            color=METHOD_COLORS["estimated"],
            label="exact",
        )
        if config.in_family:
            ax.axvline(
                results.true_beta[i] - estimation.beta[i],
                color="black",
                linestyle=":",
                label=TRUTH,
            )
        ax.set_xlabel(rf"$\beta_{{{i}}} - \hat\beta_{{{i}}}$ [m/s]")
        ax.set_ylabel(r"$\ell - \hat\ell$")
        ax.legend(frameon=True, framealpha=0.9, edgecolor="none", fontsize=14)
        save_figure(fig, directory / "likelihood_slices" / f"{slug(names[i])}.pdf")


def draw_current(
    results: Results,
    ax: Axes,
    ux: np.ndarray,
    uy: np.ndarray,
    vmax: float,
    streamlines: bool = True,
) -> QuadMesh:
    grid = results.config.window.grid
    x, y = np.asarray(grid.x), np.asarray(grid.y)
    mesh = ax.pcolormesh(
        x,
        y,
        np.hypot(ux, uy),
        cmap=SPEED_CMAP,
        vmin=0.0,
        vmax=vmax,
        shading="auto",
        rasterized=True,
    )
    if streamlines and (np.any(ux) or np.any(uy)):
        ax.streamplot(x, y, ux, uy, color="white", density=1.0, linewidth=0.6)
    return mesh


def plot_current(
    results: Results,
    path: Path,
    ux: np.ndarray,
    uy: np.ndarray,
    vmax: float,
    label: str,
    streamlines: bool = True,
) -> None:
    fig, ax = window_axes(results)
    mesh = draw_current(results, ax, ux, uy, vmax, streamlines)
    for track in np.moveaxis(results.truth.positions[:, results.config.train], 1, 0):
        ax.plot(track[:, 0], track[:, 1], **TRACE_STYLE)
    draw_sponge(results, ax)
    fig.colorbar(mesh, ax=ax, label=label, shrink=0.9)
    save_figure(fig, path)


def plot_currents(results: Results, directory: Path) -> None:
    truth, estimate, std = current_fields(results)
    vmax = max(float(np.hypot(*truth).max()), float(np.hypot(*estimate).max()))
    plot_current(results, directory / "truth.pdf", *truth, vmax, r"$|U|$ [m/s]")
    plot_current(
        results,
        directory / "estimated.pdf",
        *estimate,
        vmax,
        r"$|\hat U|$ [m/s]",
    )
    error = estimate - truth
    plot_current(
        results,
        directory / "error.pdf",
        *error,
        float(np.hypot(*error).max()),
        r"$|\hat U - U|$ [m/s]",
    )
    plot_current(
        results,
        directory / "std.pdf",
        *std,
        float(np.hypot(*std).max()),
        r"$(\sigma_{U_x}^2+\sigma_{U_y}^2)^{1/2}$ [m/s]",
        streamlines=False,
    )


def prior_std(results: Results) -> float:
    config = results.config
    return float(np.sqrt(spectral_variance(config.spectrum, config.support)))


def plot_snapshots(results: Results, directory: Path) -> None:
    config, truth, t = results.config, results.truth, results.snapshot
    grid = config.window.grid
    x, y = np.asarray(grid.x), np.asarray(grid.y)
    vmax = float(np.quantile(np.abs(truth.eta), 0.995))
    buoys = dict(
        positions=truth.positions[t, config.train],
        heldout=truth.positions[t, config.heldout],
        overlay=lambda ax: draw_sponge(results, ax),
    )
    water = dict(cmap=WATER_CMAP, vmin=-vmax, vmax=vmax)
    plot_field(
        directory / "truth.pdf",
        x,
        y,
        truth.eta[t],
        label=r"$\eta$ [m]",
        **water,
        **buoys,
    )
    for key, smoothed in results.smoothers:
        mean = smoothed.field_mean[t]
        plot_field(
            directory / key / "mean.pdf",
            x,
            y,
            mean,
            label=r"$\hat\eta$ [m]",
            **water,
            **buoys,
        )
        plot_field(
            directory / key / "error.pdf",
            x,
            y,
            mean - truth.eta[t],
            cmap=ERROR_CMAP,
            vmin=-vmax,
            vmax=vmax,
            label=r"$\hat\eta - \eta$ [m]",
            **buoys,
        )
        plot_field(
            directory / key / "std.pdf",
            x,
            y,
            np.sqrt(smoothed.field_variance[t]),
            cmap=STD_CMAP,
            vmin=0.0,
            vmax=prior_std(results),
            label=r"predictive std [m]",
            **buoys,
        )


def plot_rmse_time(results: Results, directory: Path) -> None:
    times, truth, region = results.config.times, results.truth.eta, results.region

    def per_step(values: np.ndarray) -> np.ndarray:
        return np.sqrt([np.mean(values[i][region[i]] ** 2) for i in range(times.size)])

    lines = {
        LABELS[key]: (times, per_step(s.field_mean - truth))
        for key, s in results.smoothers
    }
    lines["truth std"] = (times, per_step(truth))
    plot_lines(
        directory / "eta_rmse_time.pdf",
        lines,
        xlabel=r"$t$ [s]",
        ylabel=r"RMSE near buoys [m]",
        colors=COLORS | {"truth std": "black"},
        styles={"truth std": "--"},
        logy=True,
    )


def distance_bins(results: Results) -> tuple[np.ndarray, np.ndarray]:
    edges = np.arange(0.0, results.distance.max() + DISTANCE_BIN, DISTANCE_BIN)
    return 0.5 * (edges[1:] + edges[:-1]), np.digitize(results.distance, edges) - 1


def plot_rmse_distance(results: Results, directory: Path) -> None:
    centers, index = distance_bins(results)
    truth = results.truth.eta
    bins = range(centers.size)

    def binned(values: np.ndarray) -> np.ndarray:
        return np.sqrt([np.mean(values[index == i]) for i in bins])

    lines, styles = {}, {"truth std": "--"}
    for key, s in results.smoothers:
        lines[f"{LABELS[key]} RMSE"] = (centers, binned((s.field_mean - truth) ** 2))
        lines[f"{LABELS[key]} std"] = (centers, binned(s.field_variance))
        styles[f"{LABELS[key]} std"] = ":"
    lines["truth std"] = (centers, binned(truth**2))
    colors = {"truth std": "black"} | {
        f"{LABELS[key]} {kind}": METHOD_COLORS[key]
        for key, _ in results.smoothers
        for kind in ("RMSE", "std")
    }
    plot_lines(
        directory / "eta_rmse_distance.pdf",
        lines,
        xlabel=r"distance to nearest training buoy [m]",
        ylabel=r"[m]",
        colors=colors,
        styles=styles,
    )


def plot_heldout_series(results: Results, directory: Path) -> None:
    config = results.config
    buoy = config.diagnostics.series_buoy % config.heldout.size
    window = series_window(results)
    times = config.times[window]
    lines = {TRUTH: (times, results.truth.elevations[window, config.heldout[buoy]])}
    bands = {}
    for key, s in results.smoothers:
        mean = s.heldout_mean[window, buoy]
        spread = half_width(LEVEL) * np.sqrt(s.heldout_variance[window, buoy])
        lines[LABELS[key]] = (times, mean)
        bands[LABELS[key]] = (times, (mean - spread, mean + spread))
    plot_lines(
        directory / "heldout_series.pdf",
        lines,
        xlabel=r"$t$ [s]",
        ylabel=r"$\eta$ at held-out buoy [m]",
        colors=COLORS,
        bands=bands,
        size=(10.0, 4.5),
    )


def plot_calibration(
    results: Results,
    path: Path,
    pick: Callable[[Smoothed], tuple[np.ndarray, np.ndarray, np.ndarray]],
) -> None:
    lines = {
        LABELS[key]: (
            LEVELS,
            np.array([coverage(*pick(s), level) for level in LEVELS]),
        )
        for key, s in results.smoothers
    }
    lines["ideal"] = (LEVELS, LEVELS)
    plot_lines(
        path,
        lines,
        xlabel=r"nominal level",
        ylabel=r"empirical coverage",
        colors=COLORS | {"ideal": "black"},
        styles={"ideal": "--"},
        size=(6.0, 5.0),
    )


def plot_calibrations(results: Results, directory: Path) -> None:
    heldout = results.truth.elevations[:, results.config.heldout]
    region, eta = results.region, results.truth.eta
    plot_calibration(
        results,
        directory / "heldout.pdf",
        lambda s: (s.heldout_mean, s.heldout_variance, heldout),
    )
    plot_calibration(
        results,
        directory / "field.pdf",
        lambda s: (s.field_mean[region], s.field_variance[region], eta[region]),
    )


def plot_innovation_acf(results: Results, directory: Path) -> None:
    max_lag = results.config.diagnostics.max_lag
    lags = np.arange(max_lag + 1) * results.config.record.interval
    lines, colors, styles = {}, {}, {}
    for key, s in results.smoothers:
        for kind, values, style in (
            ("elevation", s.elevation_innovations, "-"),
            ("position", s.position_innovations, "--"),
        ):
            name = f"{LABELS[key]}, {kind}"
            lines[name] = (lags, autocorrelation(values, max_lag))
            colors[name], styles[name] = METHOD_COLORS[key], style
    plot_lines(
        directory / "acf.pdf",
        lines,
        xlabel=r"lag [s]",
        ylabel=r"autocorrelation",
        colors=colors,
        styles=styles,
    )


def plot_innovation_histogram(results: Results, directory: Path) -> None:
    s = results.estimated
    edges = np.linspace(-5.0, 5.0, HISTOGRAM_BINS + 1)
    fig, ax = plt.subplots(figsize=(7.0, 4.5), layout="constrained")
    for kind, values, color in (
        ("elevation", s.elevation_innovations, METHOD_COLORS["estimated"]),
        ("position", s.position_innovations, METHOD_COLORS["reference"]),
    ):
        ax.hist(
            values.ravel(),
            edges,
            density=True,
            histtype="step",
            color=color,
            linewidth=1.5,
            label=kind,
        )
    grid = np.linspace(edges[0], edges[-1], 400)
    ax.plot(
        grid,
        np.exp(-0.5 * grid**2) / np.sqrt(2 * np.pi),
        "--",
        color="black",
        label=r"$\mathcal{N}(0,1)$",
    )
    ax.set_yscale("log")
    ax.set_xlabel("standardized innovation")
    ax.set_ylabel("density")
    ax.legend(frameon=True, framealpha=0.9, edgecolor="none", fontsize=14)
    save_figure(fig, directory / "histogram.pdf")


def plot_position_rmse(results: Results, directory: Path) -> None:
    config = results.config
    times = config.times
    truth = results.truth.positions[:, config.train]
    measured = results.observations.positions[:, config.train]
    lines = {
        LABELS[key]: (times, np.sqrt(np.mean((s.position_mean - truth) ** 2, (1, 2))))
        for key, s in results.smoothers
    }
    lines[MEASURED] = (times, np.sqrt(np.mean((measured - truth) ** 2, axis=(1, 2))))
    plot_lines(
        directory / "position_rmse.pdf",
        lines,
        xlabel=r"$t$ [s]",
        ylabel=r"position RMSE [m]",
        colors=COLORS,
    )


FIGURES = {
    "data": (
        plot_data_tracks,
        plot_data_track_zoom,
        plot_data_elevation,
        plot_data_increments,
    ),
    "optimization": (
        plot_optimization_loss,
        plot_optimization_improvement,
        plot_optimization_parameters,
    ),
    "parameters": (
        plot_parameter_estimates,
        plot_parameter_z,
        plot_parameter_correlation,
        plot_likelihood_slices,
    ),
    "currents": (plot_currents,),
    "waves": (plot_snapshots,),
    "accuracy": (
        plot_rmse_time,
        plot_rmse_distance,
        plot_heldout_series,
        plot_position_rmse,
    ),
    "calibration": (plot_calibrations,),
    "innovations": (plot_innovation_acf, plot_innovation_histogram),
}


def plot_all(results: Results, directory: Path) -> None:
    for category, plots in FIGURES.items():
        for plot in plots:
            plot(results, directory / category)

import numpy as np

from buoybayesianinference.plotting import (
    ENERGY_CMAP,
    METHOD_COLORS,
    WATER_CMAP,
    animate_field,
    plot_field,
    plot_lines,
)
from buoybayesianinference.wacuba import GRAVITY
from examples.wacuba.setup import OUTPUT_DIR, RefractionCase


def main() -> None:
    case = RefractionCase()
    data = np.load(OUTPUT_DIR / "simulation.npz")
    times, eta, energy = data["times"], data["jax_eta"], data["jax_energy"]
    x, y = np.asarray(case.grid.x), np.asarray(case.grid.y)
    vmax = float(np.abs(eta[0]).max())

    for name, index in (("initial", 0), ("final", len(times) - 1)):
        plot_field(
            OUTPUT_DIR / f"eta_{name}.pdf",
            x,
            y,
            eta[index],
            cmap=WATER_CMAP,
            vmin=-vmax,
            vmax=vmax,
            label=r"$\eta$ [m]",
        )
    plot_field(
        OUTPUT_DIR / "depth.pdf",
        x,
        y,
        np.asarray(case.depth),
        cmap="Blues",
        vmin=4.0,
        vmax=10.0,
        label=r"$b$ [m]",
    )

    cell = case.grid.cell_area
    mask = np.asarray(case.energy_mask)
    energy_right = (energy * mask).sum(axis=(1, 2)) * cell
    energy_expected = GRAVITY / 4 * np.sum(eta[0] ** 2) * cell
    plot_lines(
        OUTPUT_DIR / "energy_subdomain.pdf",
        {
            r"$E_r(t)$": (times[1:], energy_right[1:]),
            r"$E_0$": (times, np.full_like(times, energy_expected)),
        },
        xlabel=r"$t$ [s]",
        ylabel=r"energy [m$^3$ s$^{-2}$]",
        colors={r"$E_r(t)$": METHOD_COLORS["kalman"], r"$E_0$": "black"},
        styles={r"$E_0$": "--"},
    )

    animate_field(
        OUTPUT_DIR / "eta.gif",
        x,
        y,
        eta,
        times,
        cmap=WATER_CMAP,
        vmin=-vmax,
        vmax=vmax,
        label=r"$\eta$ [m]",
        fps=4,
    )
    animate_field(
        OUTPUT_DIR / "energy_density.gif",
        x,
        y,
        energy,
        times,
        cmap=ENERGY_CMAP,
        vmin=0.0,
        vmax=float(np.quantile(energy[1:], 0.999)),
        label=r"$\mathcal{E}$",
        fps=4,
    )
    late = times >= 40
    print(
        f"E_r/E_0 over t >= 40 s: min {energy_right[late].min() / energy_expected:.4f} "
        f"max {energy_right[late].max() / energy_expected:.4f}"
    )


if __name__ == "__main__":
    main()

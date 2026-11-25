from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from buoybayesianinference.plotting.fields import save_figure


def plot_lines(
    path: Path,
    lines: dict[str, tuple[np.ndarray, np.ndarray]],
    *,
    xlabel: str,
    ylabel: str,
    colors: dict[str, str],
    styles: dict[str, str] | None = None,
    logy: bool = False,
    bands: dict[str, tuple[np.ndarray, np.ndarray]] | None = None,
    size: tuple[float, float] = (8.0, 4.5),
) -> Path:
    fig, ax = plt.subplots(figsize=size, layout="constrained")
    for name, (xs, lower_upper) in (bands or {}).items():
        ax.fill_between(xs, *lower_upper, color=colors[name], alpha=0.25, linewidth=0)
    for name, (xs, ys) in lines.items():
        ax.plot(
            xs,
            ys,
            (styles or {}).get(name, "-"),
            color=colors[name],
            label=name,
            linewidth=1.5,
        )
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    if logy:
        ax.set_yscale("log")
    if len(lines) > 1:
        ax.legend(frameon=True, framealpha=0.9, edgecolor="none", fontsize=14)
    return save_figure(fig, path)

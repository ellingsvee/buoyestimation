from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.axes import Axes
from matplotlib.collections import QuadMesh
from matplotlib.figure import Figure

from buoybayesianinference.plotting.palette import BUOY_COLOR, HELDOUT_COLOR, OUTLINE


def save_figure(fig: Figure, path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)
    return path


def field_axes(x: np.ndarray, y: np.ndarray, width: float = 7.0) -> tuple[Figure, Axes]:
    aspect = (y[-1] - y[0]) / (x[-1] - x[0])
    fig, ax = plt.subplots(
        figsize=(width, 0.8 * width * aspect + 0.6), layout="constrained"
    )
    ax.set_aspect("equal")
    ax.set_xlabel(r"$x$ [m]")
    ax.set_ylabel(r"$y$ [m]")
    return fig, ax


def draw_field(
    ax: Axes,
    x: np.ndarray,
    y: np.ndarray,
    values: np.ndarray,
    cmap,
    vmin: float,
    vmax: float,
) -> QuadMesh:
    return ax.pcolormesh(
        x, y, values, shading="auto", cmap=cmap, vmin=vmin, vmax=vmax, rasterized=True
    )


def draw_buoys(
    ax: Axes, positions: np.ndarray | None, heldout: np.ndarray | None
) -> None:
    if positions is not None:
        ax.scatter(
            positions[:, 0],
            positions[:, 1],
            s=18,
            color=BUOY_COLOR,
            marker="o",
            **OUTLINE,
        )
    if heldout is not None:
        ax.scatter(
            heldout[:, 0],
            heldout[:, 1],
            s=30,
            color=HELDOUT_COLOR,
            marker="^",
            **OUTLINE,
        )


def plot_field(
    path: Path,
    x: np.ndarray,
    y: np.ndarray,
    values: np.ndarray,
    *,
    cmap,
    vmin: float,
    vmax: float,
    label: str,
    positions: np.ndarray | None = None,
    heldout: np.ndarray | None = None,
    overlay=None,
) -> Path:
    fig, ax = field_axes(np.asarray(x), np.asarray(y))
    mesh = draw_field(ax, x, y, values, cmap, vmin, vmax)
    if overlay is not None:
        overlay(ax)
    draw_buoys(ax, positions, heldout)
    fig.colorbar(mesh, ax=ax, label=label, shrink=0.9)
    return save_figure(fig, path)

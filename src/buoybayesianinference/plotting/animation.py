from collections.abc import Callable
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.animation import FuncAnimation, PillowWriter
from matplotlib.axes import Axes
from matplotlib.cm import ScalarMappable
from matplotlib.figure import Figure

from buoybayesianinference.plotting.fields import draw_field, field_axes
from buoybayesianinference.plotting.palette import (
    BUOY_COLOR,
    HELDOUT_COLOR,
    OUTLINE,
    TRACE_STYLE,
)

ANIMATION_STYLE = {
    "text.usetex": False,
    "font.family": "DejaVu Serif",
    "mathtext.fontset": "cm",
}


def buoy_groups(
    positions: np.ndarray | None, heldout: np.ndarray | None
) -> list[tuple[np.ndarray, str, str, float]]:
    return [
        (points, color, marker, size)
        for points, color, marker, size in (
            (positions, BUOY_COLOR, "o", 18.0),
            (heldout, HELDOUT_COLOR, "^", 30.0),
        )
        if points is not None
    ]


def save_animation(
    path: Path,
    fig: Figure,
    ax: Axes,
    times: np.ndarray,
    positions: np.ndarray | None,
    heldout: np.ndarray | None,
    update: Callable[[int], None],
    fps: int,
) -> Path:
    clock = ax.text(
        0.02,
        0.96,
        "",
        transform=ax.transAxes,
        va="top",
        fontsize=14,
        bbox=dict(facecolor="white", alpha=0.8, edgecolor="none"),
    )
    groups = [
        (
            points,
            [ax.plot([], [], **TRACE_STYLE)[0] for _ in range(points.shape[1])],
            ax.scatter(
                points[0, :, 0],
                points[0, :, 1],
                s=size,
                color=color,
                marker=marker,
                zorder=3,
                **OUTLINE,
            ),
        )
        for points, color, marker, size in buoy_groups(positions, heldout)
    ]

    def frame(i: int) -> None:
        update(i)
        clock.set_text(rf"$t = {times[i]:.0f}$ s")
        for points, lines, dots in groups:
            for b, line in enumerate(lines):
                line.set_data(points[: i + 1, b, 0], points[: i + 1, b, 1])
            dots.set_offsets(points[i])

    animation = FuncAnimation(fig, frame, frames=len(times), blit=False)
    path.parent.mkdir(parents=True, exist_ok=True)
    animation.save(path, writer=PillowWriter(fps=fps), dpi=90)
    plt.close(fig)
    return path


def animate_field(
    path: Path,
    x: np.ndarray,
    y: np.ndarray,
    frames: np.ndarray,
    times: np.ndarray,
    *,
    cmap,
    vmin: float,
    vmax: float,
    label: str,
    positions: np.ndarray | None = None,
    heldout: np.ndarray | None = None,
    overlay: Callable[[Axes], None] | None = None,
    fps: int = 10,
) -> Path:
    with plt.rc_context(ANIMATION_STYLE):
        fig, ax = field_axes(np.asarray(x), np.asarray(y))
        mesh = draw_field(ax, x, y, frames[0], cmap, vmin, vmax)
        if overlay is not None:
            overlay(ax)
        fig.colorbar(mesh, ax=ax, label=label, shrink=0.9)
        return save_animation(
            path,
            fig,
            ax,
            times,
            positions,
            heldout,
            lambda i: mesh.set_array(np.asarray(frames[i]).ravel()),
            fps,
        )


def animate_tracks(
    path: Path,
    x: np.ndarray,
    y: np.ndarray,
    times: np.ndarray,
    background: Callable[[Axes], ScalarMappable],
    *,
    label: str,
    positions: np.ndarray | None = None,
    heldout: np.ndarray | None = None,
    overlay: Callable[[Axes], None] | None = None,
    fps: int = 10,
) -> Path:
    with plt.rc_context(ANIMATION_STYLE):
        fig, ax = field_axes(np.asarray(x), np.asarray(y))
        fig.colorbar(background(ax), ax=ax, label=label, shrink=0.9)
        if overlay is not None:
            overlay(ax)
        ax.set_xlim(x[0], x[-1])
        ax.set_ylim(y[0], y[-1])
        return save_animation(
            path, fig, ax, times, positions, heldout, lambda i: None, fps
        )

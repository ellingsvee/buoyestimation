from buoyestimation.plotting.animation import animate_field, animate_tracks
from buoyestimation.plotting.fields import plot_field, save_figure
from buoyestimation.plotting.palette import (
    ENERGY_CMAP,
    ERROR_CMAP,
    METHOD_COLORS,
    SPEED_CMAP,
    STD_CMAP,
    TRACE_STYLE,
    WATER_CMAP,
)
from buoyestimation.plotting.series import plot_lines

__all__ = [
    "ENERGY_CMAP",
    "ERROR_CMAP",
    "METHOD_COLORS",
    "SPEED_CMAP",
    "STD_CMAP",
    "TRACE_STYLE",
    "WATER_CMAP",
    "animate_field",
    "animate_tracks",
    "plot_field",
    "plot_lines",
    "save_figure",
]

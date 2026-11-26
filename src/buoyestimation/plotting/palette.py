from matplotlib import colormaps
from matplotlib import patheffects

QUALITATIVE = colormaps["tab10"].colors
WATER_CMAP = "RdBu_r"
ERROR_CMAP = "PuOr_r"
STD_CMAP = "viridis"
ENERGY_CMAP = "inferno"
SPEED_CMAP = "cividis"
METHOD_COLORS = {
    "truth": "black",
    "kalman": QUALITATIVE[1],
    "kriging": QUALITATIVE[2],
    "known": QUALITATIVE[1],
    "estimated": QUALITATIVE[4],
    "reference": QUALITATIVE[0],
}
BUOY_COLOR = "white"
HELDOUT_COLOR = QUALITATIVE[3]
OUTLINE = dict(edgecolors="black", linewidths=0.6)
TRACE_STYLE = dict(
    color="white",
    linewidth=0.8,
    path_effects=[
        patheffects.Stroke(linewidth=1.8, foreground="black"),
        patheffects.Normal(),
    ],
)

from jax import Array

from buoyestimation.inference.chord import (
    CHORD_NOISE_PARAMETERS,
    ChordBuoys,
    chord_position_rows,
    chord_state_space,
)
from buoyestimation.inference.kalman import StateSpace
from buoyestimation.inference.mean_position import (
    MEAN_NOISE_PARAMETERS,
    mean_position_rows,
    mean_state_space,
)
from buoyestimation.inference.problem import Problem


def is_chord(problem: Problem) -> bool:
    return isinstance(problem.buoys, ChordBuoys)


def state_space(problem: Problem, beta: Array) -> StateSpace:
    if is_chord(problem):
        return chord_state_space(problem, beta)
    return mean_state_space(problem, beta)


def position_rows(problem: Problem, k: Array) -> Array:
    if is_chord(problem):
        return chord_position_rows(problem, k)
    return mean_position_rows(problem, k)


def noise_parameters(problem: Problem) -> int:
    return CHORD_NOISE_PARAMETERS if is_chord(problem) else MEAN_NOISE_PARAMETERS

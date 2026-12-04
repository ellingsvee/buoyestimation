import argparse
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from examples.synthetic.configs import OUTPUT_ROOT, Trajectory

METRICS = (
    ("current", "converged"),
    ("current", "steps"),
    ("current", "elapsed"),
    ("current", "current_rmse"),
    ("current", "current_coverage"),
    ("current", "wald"),
    ("current", "wald_p"),
    ("current", "log_marginal_estimate"),
    ("data", "eta_std"),
    ("trajectory", "drift_noise"),
    ("trajectory", "reference_track_rmse"),
    ("known", "elevation_innovation_z2"),
    ("known", "position_innovation_z2"),
    ("known", "heldout_rmse"),
    ("known", "heldout_coverage"),
    ("known", "log_likelihood"),
    ("estimated", "elevation_innovation_z2"),
    ("estimated", "position_innovation_z2"),
    ("estimated", "elevation_innovation_acf_max"),
    ("estimated", "position_innovation_acf_max"),
    ("estimated", "heldout_rmse"),
    ("estimated", "heldout_coverage"),
    ("estimated", "field_rmse"),
    ("estimated", "field_coverage"),
    ("estimated", "position_rmse"),
    ("estimated", "position_coverage"),
    ("estimated", "log_likelihood"),
)


@dataclass(frozen=True)
class Experiment:
    name: str
    seeds: tuple[int, ...]
    values: np.ndarray


def seed_of(path: Path) -> int:
    return int(path.parent.parent.name.removeprefix("seed_"))


def value(record: dict, group: str, key: str) -> float:
    entry = record[group].get(key, np.nan)
    return np.nan if entry is None else float(entry)


def load_experiment(name: str, model: Trajectory) -> Experiment:
    paths = sorted(
        (OUTPUT_ROOT / name).glob(f"seed_*/{model.value}/metrics.json"), key=seed_of
    )
    records = [json.loads(path.read_text()) for path in paths]
    return Experiment(
        name=f"{name}/{model.value}",
        seeds=tuple(seed_of(path) for path in paths),
        values=np.array(
            [[value(record, *metric) for metric in METRICS] for record in records]
        ).reshape(len(records), len(METRICS)),
    )


def cell(values: np.ndarray) -> str:
    return f"{values.mean():.4g} +- {values.std():.2g}"


def table(experiments: list[Experiment]) -> str:
    header = "| metric | " + " | ".join(
        f"{e.name} (n={len(e.seeds)})" for e in experiments
    )
    rule = "|---" * (len(experiments) + 1)
    rows = [
        f"| {group}.{key} | " + " | ".join(cell(e.values[:, i]) for e in experiments)
        for i, (group, key) in enumerate(METRICS)
    ]
    return "\n".join([header + " |", rule + "|", *(row + " |" for row in rows)])


def paired(chord: Experiment, mean: Experiment) -> np.ndarray:
    seeds = sorted(set(chord.seeds) & set(mean.seeds))
    pick = [chord.seeds.index(s) for s in seeds], [mean.seeds.index(s) for s in seeds]
    return mean.values[pick[1]] - chord.values[pick[0]]


def difference_cell(values: np.ndarray) -> str:
    se = values.std(ddof=1) / np.sqrt(values.size) if values.size > 1 else np.nan
    return f"{values.mean():.4g} +- {se:.2g}"


def difference_table(names: list[str], pairs: list[np.ndarray]) -> str:
    header = "| metric (mean - chord, +- se) | " + " | ".join(
        f"{name} (n={d.shape[0]})" for name, d in zip(names, pairs)
    )
    rule = "|---" * (len(names) + 1)
    rows = [
        f"| {group}.{key} | " + " | ".join(difference_cell(d[:, i]) for d in pairs)
        for i, (group, key) in enumerate(METRICS)
    ]
    return "\n".join([header + " |", rule + "|", *(row + " |" for row in rows)])


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("names", nargs="+")
    parser.add_argument("--output", type=Path, default=OUTPUT_ROOT / "summary.md")
    args = parser.parse_args()
    experiments = {
        (name, model): load_experiment(name, model)
        for name in args.names
        for model in Trajectory
    }
    present = [e for e in experiments.values() if e.seeds]
    compared = [
        name
        for name in args.names
        if experiments[name, Trajectory.CHORD].seeds
        and experiments[name, Trajectory.MEAN].seeds
    ]
    sections = [table(present)]
    if compared:
        pairs = [
            paired(experiments[n, Trajectory.CHORD], experiments[n, Trajectory.MEAN])
            for n in compared
        ]
        sections.append(difference_table(compared, pairs))
    summary = "\n\n".join(sections)
    args.output.write_text(summary + "\n")
    print(summary)


if __name__ == "__main__":
    main()

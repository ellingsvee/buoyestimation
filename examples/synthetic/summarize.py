import argparse
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from examples.synthetic.configs import OUTPUT_ROOT

METRICS = (
    ("current", "converged"),
    ("current", "steps"),
    ("current", "elapsed"),
    ("current", "current_rmse"),
    ("current", "current_coverage"),
    ("current", "wald"),
    ("current", "wald_p"),
    ("data", "eta_std"),
    ("known", "elevation_innovation_z2"),
    ("known", "position_innovation_z2"),
    ("known", "heldout_rmse"),
    ("known", "heldout_coverage"),
    ("estimated", "elevation_innovation_z2"),
    ("estimated", "position_innovation_z2"),
    ("estimated", "elevation_innovation_acf_max"),
    ("estimated", "position_innovation_acf_max"),
    ("estimated", "heldout_rmse"),
    ("estimated", "heldout_coverage"),
    ("estimated", "field_rmse"),
    ("estimated", "field_coverage"),
)


@dataclass(frozen=True)
class Experiment:
    name: str
    seeds: tuple[int, ...]
    values: np.ndarray


def load_experiment(name: str) -> Experiment:
    paths = sorted(
        (OUTPUT_ROOT / name).glob("seed_*/metrics.json"),
        key=lambda path: int(path.parent.name.removeprefix("seed_")),
    )
    records = [json.loads(path.read_text()) for path in paths]
    return Experiment(
        name=name,
        seeds=tuple(int(path.parent.name.removeprefix("seed_")) for path in paths),
        values=np.array(
            [
                [float(record[group].get(key, np.nan)) for group, key in METRICS]
                for record in records
            ]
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


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("names", nargs="+")
    parser.add_argument("--output", type=Path, default=OUTPUT_ROOT / "summary.md")
    args = parser.parse_args()
    summary = table([load_experiment(name) for name in args.names])
    args.output.write_text(summary + "\n")
    print(summary)


if __name__ == "__main__":
    main()

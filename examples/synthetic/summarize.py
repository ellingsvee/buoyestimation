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
    ("current", "log_marginal_estimate"),
    ("data", "eta_std"),
    ("known", "innovation_z2"),
    ("known", "heldout_rmse"),
    ("known", "heldout_coverage"),
    ("known", "log_likelihood"),
    ("estimated", "innovation_z2"),
    ("estimated", "innovation_acf_max"),
    ("estimated", "heldout_rmse"),
    ("estimated", "heldout_coverage"),
    ("estimated", "field_rmse"),
    ("estimated", "field_coverage"),
    ("estimated", "log_likelihood"),
)


@dataclass(frozen=True)
class Experiment:
    name: str
    seeds: tuple[int, ...]
    values: np.ndarray


def seed_of(path: Path) -> int:
    return int(path.parent.name.removeprefix("seed_"))


def value(record: dict, group: str, key: str) -> float:
    entry = record[group].get(key, np.nan)
    return np.nan if entry is None else float(entry)


def load_experiment(name: str) -> Experiment:
    paths = sorted((OUTPUT_ROOT / name).glob("seed_*/metrics.json"), key=seed_of)
    records = [json.loads(path.read_text()) for path in paths]
    return Experiment(
        name=name,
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


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("names", nargs="+")
    parser.add_argument("--output", type=Path, default=OUTPUT_ROOT / "summary.md")
    args = parser.parse_args()
    experiments = [load_experiment(name) for name in args.names]
    summary = table([e for e in experiments if e.seeds])
    args.output.write_text(summary + "\n")
    print(summary)


if __name__ == "__main__":
    main()

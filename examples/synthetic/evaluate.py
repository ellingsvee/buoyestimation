import json
from dataclasses import asdict

from examples.synthetic.animations import animate_all
from examples.synthetic.figures import plot_all
from examples.synthetic.metrics import compute_metrics
from examples.synthetic.results import load_results


def main() -> None:
    results = load_results()
    metrics = json.dumps(asdict(compute_metrics(results)), indent=2)
    (results.config.output_dir / "metrics.json").write_text(metrics)
    print(metrics)
    plot_all(results, results.config.figure_dir)
    animate_all(results, results.config.animation_dir)


if __name__ == "__main__":
    main()

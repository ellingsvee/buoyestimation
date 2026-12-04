import json
from dataclasses import asdict

from examples.synthetic.animations import animate_all
from examples.synthetic.configs import load_config
from examples.synthetic.figures import plot_all
from examples.synthetic.metrics import compute_metrics
from examples.synthetic.results import load_results


def main() -> None:
    config = load_config()
    results = load_results(config)
    metrics = json.dumps(asdict(compute_metrics(results)), indent=2)
    (results.directory / "metrics.json").write_text(metrics)
    print(metrics)
    plot_all(results, config.figure_dir)
    animate_all(results, config.animation_dir)


if __name__ == "__main__":
    main()

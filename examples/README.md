# Examples

Run all commands from the repository root. Outputs go to `examples/<example>/output/`, which is not tracked by git.

## WaCuBa

Wave refraction over a shoal.

```bash
uv run python -m examples.wacuba.run
uv run python -m examples.wacuba.plot
```

## Synthetic

Current and wave reconstruction from a simulated buoy swarm. `generate` writes the measurements and the truth to separate files. The fit with the estimated current reads only the measurements.

```bash
uv run python -m examples.synthetic.generate --config examples/synthetic/configs/fourier.toml
uv run python -m examples.synthetic.fit --config examples/synthetic/configs/fourier.toml
uv run python -m examples.synthetic.evaluate --config examples/synthetic/configs/fourier.toml
uv run python -m examples.synthetic.animations --config examples/synthetic/configs/fourier.toml
```

Set `estimation.optimizer` to `fisher` (default), `newton`, `lbfgs` or `adam`.

`--seed N` overrides `truth.seed`; outputs go to `examples/synthetic/output/<config>/seed_<N>/`. To run several configs and seeds on IDUN and summarize them:

```bash
sbatch jobs/synthetic.sh
uv run python -m examples.synthetic.summarize fourier fourier_full_band fourier_full_band_refined
```

#!/bin/bash
#SBATCH --account=share-cgf
#SBATCH --partition=GPUQ
#SBATCH --gres=gpu:1
#SBATCH --constraint="gpu32g|gpu40g|gpu80g|gpu141g"
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=03:00:00
#SBATCH --array=0-14
#SBATCH --output=logs/%x-%A_%a.out

set -euo pipefail
CONFIGS=(${CONFIGS:-fourier fourier_full_band fourier_full_band_refined})
SEEDS=${SEEDS:-5}
CONFIG=examples/synthetic/configs/${CONFIGS[$((SLURM_ARRAY_TASK_ID / SEEDS))]}.toml
SEED=$((SLURM_ARRAY_TASK_ID % SEEDS))
nvidia-smi -L
echo "config $CONFIG seed $SEED"
for STAGE in generate fit evaluate; do
    .venv/bin/python -m examples.synthetic.$STAGE --config "$CONFIG" --seed "$SEED"
done

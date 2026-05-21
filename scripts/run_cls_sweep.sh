#!/usr/bin/env bash
# Run the Phase 1 classification sweep: 4 architectures × 3 seeds.
#
# Usage:
#   bash scripts/run_cls_sweep.sh                  # uses logger=csv
#   LOGGER=wandb bash scripts/run_cls_sweep.sh     # use W&B logger
#
# Requires the [cls] and [log] extras and the Kaggle dataset at $KAGGLE_BRAIN_ROOT
# (or ./dataset by default).

set -euo pipefail

cd "$(dirname "$0")/.."

LOGGER="${LOGGER:-csv}"
SEEDS="${SEEDS:-0,1,2}"

EXPERIMENTS=(
    cls_baseline
    cls_effnet
    cls_vit
    cls_swin
)

for exp in "${EXPERIMENTS[@]}"; do
    echo "[sweep] launching ${exp} across seeds=${SEEDS}"
    python -m src.train -m \
        experiment="${exp}" \
        seed="${SEEDS}" \
        logger="${LOGGER}"
done

echo "[sweep] all experiments completed."

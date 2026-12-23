#!/bin/bash
set -euo pipefail

mkdir -p outs/experiment/kgt_encoder

CFG="configs/experiment/kgt_encoder.yaml"
if [ ! -f "$CFG" ]; then
    echo "Error: config not found: $CFG" >&2
    exit 1
fi

if command -v sbatch >/dev/null 2>&1; then
    echo "Submitting KGT Knowledge Encoder fine-tuning via Slurm..."
    sbatch --job-name "kgt_encoder" \
           -o "outs/experiment/kgt_encoder/train.out" \
           -e "outs/experiment/kgt_encoder/train.out" \
           ./slurms/launch_experiment --parameters="$CFG" --cls KGTEncoderRun --fold 0
else
    echo "Slurm 'sbatch' not found. Executing locally via scripts/experiment/kgt_encoder_local.sh..."
    exec ./scripts/experiment/kgt_encoder_local.sh "$@"
fi

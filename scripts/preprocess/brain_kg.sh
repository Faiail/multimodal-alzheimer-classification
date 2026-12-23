#!/bin/bash
set -euo pipefail

mkdir -p outs/preprocess

if command -v sbatch >/dev/null 2>&1; then
    echo "Submitting BrainKGProcessor via Slurm..."
    sbatch --job-name brain_kg \
           -o outs/preprocess/brain_kg.out \
           -e outs/preprocess/brain_kg.out \
           slurms/launch_cpu preprocess --parameters configs/preprocess/brain_kg.yaml --cls BrainKGProcessor
else
    echo "Slurm 'sbatch' not found. Executing locally via scripts/preprocess/brain_kg_local.sh..."
    exec ./scripts/preprocess/brain_kg_local.sh "$@"
fi

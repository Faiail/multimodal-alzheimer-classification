#!/bin/bash
set -euo pipefail

mkdir -p outs/preprocess

if command -v sbatch >/dev/null 2>&1; then
    sbatch --job-name brain_graphs \
           -o outs/preprocess/brain_graphs.out \
           -e outs/preprocess/brain_graphs.out \
           slurms/launch_cpu preprocess --parameters configs/preprocess/brain_graphs.yaml --cls BrainGNNProcessor
else
    echo "Slurm 'sbatch' not found. Running BrainGNNProcessor locally (16 workers)..."
    if [ -x ".venv/bin/python" ]; then
        .venv/bin/python -u main.py preprocess --parameters configs/preprocess/brain_graphs.yaml --cls BrainGNNProcessor
    else
        uv run main.py preprocess --parameters configs/preprocess/brain_graphs.yaml --cls BrainGNNProcessor
    fi
fi

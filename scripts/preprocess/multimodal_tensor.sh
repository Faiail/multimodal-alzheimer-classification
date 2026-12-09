#!/bin/bash
set -euo pipefail

mkdir -p outs/preprocess

if command -v sbatch >/dev/null 2>&1; then
    sbatch --job-name multimodal_tensor \
           -o outs/preprocess/multimodal_tensor.out \
           -e outs/preprocess/multimodal_tensor.out \
           slurms/launch_cpu preprocess --parameters configs/preprocess/multimodal_tensor.yaml --cls MultimodalTensorProcessor
else
    echo "Slurm 'sbatch' not found. Running MultimodalTensorProcessor locally..."
    if [ -x ".venv/bin/python" ]; then
        .venv/bin/python -u main.py preprocess --parameters configs/preprocess/multimodal_tensor.yaml --cls MultimodalTensorProcessor
    else
        uv run main.py preprocess --parameters configs/preprocess/multimodal_tensor.yaml --cls MultimodalTensorProcessor
    fi
fi

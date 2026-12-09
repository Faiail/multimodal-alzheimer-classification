#!/bin/bash
set -euo pipefail

mkdir -p outs/preprocess

if command -v sbatch >/dev/null 2>&1; then
    sbatch --job-name roi \
           -o outs/preprocess/roi_feature_extraction.out \
           -e outs/preprocess/roi_feature_extraction.out \
           slurms/launch_cpu preprocess --parameters configs/preprocess/roi_feature.yaml --cls ROIFeatureProcessor
else
    echo "Slurm 'sbatch' not found. Running ROIFeatureProcessor locally (16 workers)..."
    if [ -x ".venv/bin/python" ]; then
        .venv/bin/python -u main.py preprocess --parameters configs/preprocess/roi_feature.yaml --cls ROIFeatureProcessor
    else
        uv run main.py preprocess --parameters configs/preprocess/roi_feature.yaml --cls ROIFeatureProcessor
    fi
fi

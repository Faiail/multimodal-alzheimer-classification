#!/bin/bash
set -euo pipefail

if [ -x ".venv/bin/python" ]; then
    PY=(".venv/bin/python" "-u")
else
    PY=("uv" "run" "python" "-u")
fi

mkdir -p /media/BarraCuda/raffaele/multimodal-alzheimer-classification/data/raw/kg \
         /media/BarraCuda/raffaele/multimodal-alzheimer-classification/data/processed/brain_kg
ln -sfn /media/BarraCuda/raffaele/multimodal-alzheimer-classification/data/raw/kg data/raw/kg
ln -sfn /media/BarraCuda/raffaele/multimodal-alzheimer-classification/data/processed/brain_kg data/processed/brain_kg

"${PY[@]}" scripts/preprocess/download_kgt_datasets.py "$@"

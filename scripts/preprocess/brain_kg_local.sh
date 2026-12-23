#!/bin/bash
set -euo pipefail

if [ -x ".venv/bin/python" ]; then
    PY=(".venv/bin/python" "-u")
else
    PY=("uv" "run" "python" "-u")
fi

echo "=========================================================="
echo " Starting KGT Brain Medical KG Construction (BrainKGProcessor)"
echo " Config: configs/preprocess/brain_kg.yaml"
echo " Output: data/processed/brain_kg/brain_kg.parquet"
echo "=========================================================="

"${PY[@]}" main.py preprocess \
    --parameters configs/preprocess/brain_kg.yaml \
    --cls BrainKGProcessor

echo "=========================================================="
echo " BrainKGProcessor completed successfully!"
echo "=========================================================="

#!/bin/bash
set -euo pipefail

export TOKENIZERS_PARALLELISM=false

if [ -x ".venv/bin/python" ]; then
    PY=(".venv/bin/python" "-u")
else
    PY=("uv" "run" "python" "-u")
fi

CONFIG="${1:-configs/experiment/kgt/knowledge_encoder.yaml}"
if [ ! -f "$CONFIG" ]; then
    echo "Error: Configuration file ${CONFIG} not found." >&2
    exit 1
fi

mkdir -p outs/experiment/kgt/knowledge_encoder

echo "=========================================================="
echo " Starting KGT Knowledge Encoder Contrastive Fine-Tuning"
echo " Config: ${CONFIG}"
echo " CUDA_VISIBLE_DEVICES: ${CUDA_VISIBLE_DEVICES:-default}"
echo "=========================================================="

"${PY[@]}" main.py experiment \
    --parameters "$CONFIG" \
    --cls KGTEncoderRun \
    --fold 0

echo ""
echo "=========================================================="
echo " KGT Knowledge Encoder fine-tuning & ROI export completed!"
echo "=========================================================="

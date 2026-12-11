#!/bin/bash
set -euo pipefail

ALL_TASKS=(
    "cn_ad"
    "cn_mci"
    "mci_ad"
    "cn_emci"
    "cn_lmci"
    "emci_lmci"
    "emci_ad"
    "lmci_ad"
    "cn_mci_ad"
)

if [ "$#" -gt 0 ]; then
    TASKS=("$@")
else
    TASKS=("${ALL_TASKS[@]}")
fi

if [ -x ".venv/bin/python" ]; then
    RUNNER=(".venv/bin/python" "-u")
else
    RUNNER=("uv" "run")
fi

echo "=========================================================="
echo " Starting Song et al. (2026) Graph Preprocessing"
echo " Tasks: ${TASKS[*]}"
echo " Output: data/processed/song_graphs/<task>/<fold>/graph.pt"
echo "=========================================================="

for TASK in "${TASKS[@]}"; do
    CFG="configs/preprocess/song_graphs/${TASK}.yaml"
    if [ ! -f "$CFG" ]; then
        echo "Error: Configuration file ${CFG} not found." >&2
        exit 1
    fi
    echo ""
    echo ">>> Preprocessing SongGraphProcessor | Task: ${TASK} (all 5 folds) <<<"
    "${RUNNER[@]}" main.py preprocess --parameters "$CFG" --cls SongGraphProcessor
done

echo ""
echo "=========================================================="
echo " All SongGraphProcessor runs completed successfully!"
echo "=========================================================="

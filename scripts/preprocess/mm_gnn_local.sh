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
FOLDS=(0 1 2 3 4)

if [ -n "${1:-}" ]; then
    TASKS=("$1")
else
    TASKS=("${ALL_TASKS[@]}")
fi

if [ -n "${2:-}" ]; then
    FOLDS=("$2")
fi

if [ -x ".venv/bin/python" ]; then
    RUNNER=(".venv/bin/python" "-u")
else
    RUNNER=("uv" "run")
fi

echo "=========================================================="
echo " Starting MMGNN Preprocessing (MMGraphProcessor)"
echo " Tasks: ${TASKS[*]}"
echo " Folds: ${FOLDS[*]}"
echo "=========================================================="

for TASK in "${TASKS[@]}"; do
    for FOLD in "${FOLDS[@]}"; do
        CONFIG="configs/preprocess/mm_gnn/${TASK}/fold_${FOLD}.yaml"
        if [ ! -f "$CONFIG" ]; then
            echo "Error: Configuration file ${CONFIG} not found." >&2
            exit 1
        fi
        echo ""
        echo ">>> Preprocessing MMGNN | Task: ${TASK} | Fold: ${FOLD} <<<"
        "${RUNNER[@]}" main.py preprocess --parameters "$CONFIG" --cls MMGraphProcessor
    done
done

echo ""
echo "=========================================================="
echo " All MMGNN preprocessing runs completed successfully!"
echo "=========================================================="

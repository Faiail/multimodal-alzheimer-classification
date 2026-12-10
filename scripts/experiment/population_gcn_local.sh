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

# Optional arg 1: specific task (or "all" to run all 9 tasks)
if [ -n "${1:-}" ] && [ "$1" != "all" ]; then
    TASKS=("$1")
else
    TASKS=("${ALL_TASKS[@]}")
fi

# Optional arg 2: specific fold (0..4)
if [ -n "${2:-}" ]; then
    FOLDS=("$2")
fi

if [ -x ".venv/bin/python" ]; then
    PY=(".venv/bin/python" "-u")
else
    PY=("uv" "run")
fi

mkdir -p "outs/experiment/population_gcn"

echo "=========================================================="
echo " Starting Local Execution for PopulationGCN"
echo " CUDA_VISIBLE_DEVICES: ${CUDA_VISIBLE_DEVICES:-default}"
echo " Tasks: ${TASKS[*]}"
echo " Folds: ${FOLDS[*]}"
echo "=========================================================="

for TASK in "${TASKS[@]}"; do
    CONFIG="configs/experiment/population_gcn/${TASK}.yaml"
    if [ ! -f "$CONFIG" ]; then
        echo "Error: Configuration file ${CONFIG} not found." >&2
        exit 1
    fi

    for FOLD in "${FOLDS[@]}"; do
        echo ""
        echo ">>> [PopulationGCN] Task: ${TASK} | Fold: ${FOLD} ($(date +%H:%M:%S)) <<<"
        "${PY[@]}" main.py experiment \
            --parameters "$CONFIG" \
            --cls PopulationRun \
            --fold "$FOLD"
    done
done

echo ""
echo "=========================================================="
echo " All PopulationGCN local runs completed successfully!"
echo "=========================================================="

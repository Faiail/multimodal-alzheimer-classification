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
    RUNNER=(".venv/bin/python")
else
    RUNNER=("uv" "run")
fi

for TASK in "${TASKS[@]}"; do
    CFG="configs/preprocess/splits/${TASK}.yaml"
    if [ ! -f "$CFG" ]; then
        echo "Error: split config not found: $CFG" >&2
        exit 1
    fi
    echo "=== Generating splits for: ${TASK} (${CFG}) ==="
    "${RUNNER[@]}" main.py preprocess --parameters "$CFG" --cls SplitProcessor
done

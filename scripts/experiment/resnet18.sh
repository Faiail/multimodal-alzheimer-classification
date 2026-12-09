#!/bin/bash
set -euo pipefail

mkdir -p outs/experiment/resnet18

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

for TASK in "${TASKS[@]}"; do
    CFG="configs/experiment/resnet18/${TASK}.yaml"
    if [ ! -f "$CFG" ]; then
        echo "Error: config not found: $CFG" >&2
        exit 1
    fi
    echo "Submitting resnet18 | task=${TASK} (folds 0-4)..."
    sbatch --array=0-4 \
           --job-name "r18_${TASK}" \
           -o "outs/experiment/resnet18/${TASK}-%a.out" \
           -e "outs/experiment/resnet18/${TASK}-%a.out" \
           ./slurms/launch_experiment --parameters="$CFG" --cls VisualRun
done

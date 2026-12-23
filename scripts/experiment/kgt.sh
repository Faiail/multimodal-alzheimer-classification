#!/bin/bash
set -euo pipefail

mkdir -p outs/experiment/kgt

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

if command -v sbatch >/dev/null 2>&1; then
    for TASK in "${TASKS[@]}"; do
        CFG="configs/experiment/kgt/classifier/${TASK}.yaml"
        if [ ! -f "$CFG" ]; then
            echo "Error: config not found: $CFG" >&2
            exit 1
        fi
        echo "Submitting kgt/classifier | task=${TASK} (folds 0-4)..."
        sbatch --array=0-4 \
               --job-name "kgt_${TASK}" \
               -o "outs/experiment/kgt/${TASK}-%a.out" \
               -e "outs/experiment/kgt/${TASK}-%a.out" \
               ./slurms/launch_experiment --parameters="$CFG" --cls KGTRun
    done
else
    echo "Slurm 'sbatch' not found. Executing locally via scripts/experiment/kgt_local.sh..."
    exec ./scripts/experiment/kgt_local.sh "$@"
fi

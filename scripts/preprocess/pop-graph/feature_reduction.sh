#!/bin/bash
set -euo pipefail

mkdir -p outs/preprocess/population_feature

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

if [ -n "${1:-}" ]; then
    TASKS=("$1")
else
    TASKS=("${ALL_TASKS[@]}")
fi

SPECIFIC_FOLD="${2:-}"
if [ -n "$SPECIFIC_FOLD" ]; then
    FOLDS=("$SPECIFIC_FOLD")
else
    FOLDS=(0 1 2 3 4)
fi

if [ -x ".venv/bin/python" ]; then
    RUNNER=(".venv/bin/python" "-u")
else
    RUNNER=("uv" "run")
fi

for TASK in "${TASKS[@]}"; do
    if command -v sbatch >/dev/null 2>&1; then
        echo "Submitting feature reduction job for task: ${TASK}..."
        sbatch --job-name "feat_${TASK}" \
               -o "outs/preprocess/population_feature/${TASK}.out" \
               -e "outs/preprocess/population_feature/${TASK}.out" \
               slurms/launch_pop_feature "${TASK}" "${SPECIFIC_FOLD}"
    else
        for FOLD in "${FOLDS[@]}"; do
            CFG="configs/preprocess/population_feature/${TASK}/fold_${FOLD}.yaml"
            echo "=== Running PopulationFeatureProcessor locally: ${TASK} fold ${FOLD} ==="
            "${RUNNER[@]}" main.py preprocess --parameters "$CFG" --cls PopulationFeatureProcessor
        done
    fi
done

#!/bin/bash
set -euo pipefail

mkdir -p outs/preprocess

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

for TASK in "${TASKS[@]}"; do
    CFG="configs/preprocess/population_topology/${TASK}.yaml"
    if [ ! -f "$CFG" ]; then
        echo "Error: config not found: $CFG" >&2
        exit 1
    fi
    if command -v sbatch >/dev/null 2>&1; then
        echo "Submitting population topology for task: ${TASK}"
        sbatch --job-name "top_${TASK}" \
               -o "outs/preprocess/topology_${TASK}.out" \
               -e "outs/preprocess/topology_${TASK}.out" \
               slurms/launch_cpu preprocess --parameters "$CFG" --cls PopulationTopologyProcessor
    else
        echo "=== Running PopulationTopologyProcessor locally for task: ${TASK} ==="
        "${RUNNER[@]}" main.py preprocess --parameters "$CFG" --cls PopulationTopologyProcessor
    fi
done

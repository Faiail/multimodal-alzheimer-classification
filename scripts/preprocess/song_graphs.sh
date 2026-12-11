#!/bin/bash
set -euo pipefail

mkdir -p outs/preprocess/song_graphs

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
        CFG="configs/preprocess/song_graphs/${TASK}.yaml"
        if [ ! -f "$CFG" ]; then
            echo "Error: config not found: $CFG" >&2
            exit 1
        fi
        echo "Submitting SongGraphProcessor for task: ${TASK} (all 5 folds)..."
        sbatch --job-name "song_${TASK}" \
               -o "outs/preprocess/song_graphs/${TASK}.out" \
               -e "outs/preprocess/song_graphs/${TASK}.out" \
               slurms/launch_cpu preprocess --parameters "$CFG" --cls SongGraphProcessor
    done
else
    echo "Slurm 'sbatch' not found. Executing locally via scripts/preprocess/song_graphs_local.sh..."
    exec ./scripts/preprocess/song_graphs_local.sh "$@"
fi

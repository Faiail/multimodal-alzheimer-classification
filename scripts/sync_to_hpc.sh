#!/bin/bash
set -euo pipefail

if [ "$#" -lt 1 ]; then
    echo "Usage: $0 <user>@<hpc_host>:<remote_repo_path>"
    echo "Example: $0 ruser@login.leonardo.cineca.it:/leonardo_work/IscrC_BRIDGEV/multimodal-alzheimer-classification"
    exit 1
fi

REMOTE_REPO="${1%/}"
REMOTE_DATA="${REMOTE_REPO}/data/processed/"

ITEMS=(
    "data/processed/all_features_multimodal.csv"
    "data/processed/multimodal_raw_dataset.csv"
    "data/processed/splits"
    "data/processed/multimodal-tensors"
    "data/processed/roi-features"
    "data/processed/brain_graphs"
    "data/processed/population_topology"
    "data/processed/mm_gnn"
)

if [ -f "data/processed/all_features_multiatlas.csv" ]; then
    ITEMS+=("data/processed/all_features_multiatlas.csv")
fi
if [ -d "data/processed/multi_atlas_safetensors" ] && [ "$(ls -A data/processed/multi_atlas_safetensors 2>/dev/null | wc -l)" -gt 0 ]; then
    ITEMS+=("data/processed/multi_atlas_safetensors")
fi
if [ -d "data/processed/song_graphs" ] && [ "$(ls -A data/processed/song_graphs 2>/dev/null | wc -l)" -gt 0 ]; then
    ITEMS+=("data/processed/song_graphs")
fi

echo "========================================================================"
echo "Syncing preprocessed datasets to HPC: ${REMOTE_DATA}"
echo "Items: ${ITEMS[*]}"
echo "========================================================================"

rsync -avhL --delete --progress "${ITEMS[@]}" "${REMOTE_DATA}"

echo ""
echo "Sync complete! Remember to 'git pull' on the HPC to get all 9-task configs & scripts."

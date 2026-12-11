#!/bin/bash
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$REPO_ROOT"

SKIP_MULTIATLAS=false
for arg in "$@"; do
    if [ "$arg" = "--skip-multiatlas" ]; then
        SKIP_MULTIATLAS=true
    fi
done

LOG_DIR="/media/BarraCuda/raffaele/multimodal-alzheimer-classification/data/adni/logs"
mkdir -p "$LOG_DIR"
LOG_FILE="${LOG_DIR}/downstream_preprocess_$(date +%Y%m%d_%H%M%S).log"

{
  echo "========================================================================"
  echo "FULL DOWNSTREAM PREPROCESSING PIPELINE (ALL 11 MODELS x ALL 9 TASKS)"
  echo "Started : $(date)"
  echo "Log     : ${LOG_FILE}"
  echo "========================================================================"

  echo ""
  echo ">>> STAGE 1/6: AAL3 ROI Feature Extraction (16 workers)..."
  ./scripts/preprocess/pop-graph/roi_feature_extraction.sh

  echo ""
  echo ">>> STAGE 2/6: BrainGNN Graph Construction (16 workers)..."
  ./scripts/preprocess/brain_graphs.sh

  echo ""
  echo ">>> STAGE 3/6: Population Topology (all 9 tasks)..."
  ./scripts/preprocess/pop-graph/topology.sh

  echo ""
  echo ">>> STAGE 4/6: Population Feature Reduction (all 9 tasks x 5 folds)..."
  ./scripts/preprocess/pop-graph/feature_reduction.sh

  echo ""
  echo ">>> STAGE 5/6: MM-GNN Multimodal Graphs (all 9 tasks x 5 folds)..."
  ./scripts/preprocess/mm_gnn_local.sh

  if [ "$SKIP_MULTIATLAS" = false ]; then
      echo ""
      echo ">>> STAGE 6/6: Multi-Atlas SafeTensors (8 atlases, for KGLassoNet)..."
      ./scripts/preprocess/multi_atlas_tensor.sh
  else
      echo ""
      echo ">>> STAGE 6/6: Multi-Atlas SafeTensors SKIPPED (--skip-multiatlas)"
  fi

  if [ -d "models/lassonet" ] && [ "$(find models/lassonet -name top_indices.safetensors 2>/dev/null | wc -l)" -gt 0 ]; then
      echo ""
      echo ">>> STAGE 7/7: Song et al. (2026) Population Graphs (all 9 tasks x 5 folds)..."
      ./scripts/preprocess/song_graphs_local.sh
  else
      echo ""
      echo ">>> STAGE 7/7: Song et al. (2026) Graphs SKIPPED (run KGLassoNet first to generate models/lassonet/<task>/<fold>/top_indices.safetensors)"
  fi

  echo ""
  echo "========================================================================"
  echo "FINAL READINESS AUDIT (READY FOR HPC RSYNC)"
  echo "========================================================================"
  echo "  multimodal-tensors      : $(ls data/processed/multimodal-tensors/*.safetensors 2>/dev/null | wc -l) / 7081"
  echo "  splits (tasks)          : $(ls -d data/processed/splits/*/ 2>/dev/null | wc -l) / 9"
  echo "  roi-features            : $(ls data/processed/roi-features/*.safetensors 2>/dev/null | wc -l) / 7081"
  echo "  brain_graphs            : $(ls data/processed/brain_graphs/*.pt 2>/dev/null | wc -l) / 7081"
  echo "  population_topology     : $(ls -d data/processed/population_topology/*/ 2>/dev/null | wc -l) / 9 tasks"
  echo "  mm_gnn                  : $(ls -d data/processed/mm_gnn/*/ 2>/dev/null | wc -l) / 9 tasks"
  echo "  multi_atlas_safetensors : $(ls data/processed/multi_atlas_safetensors/*.safetensors 2>/dev/null | wc -l) / 7081"
  echo "  song_graphs             : $(find -L data/processed/song_graphs -name graph.pt 2>/dev/null | wc -l) / 45 folds"
  echo ""
  du -shL \
    data/processed/all_features_multimodal.csv \
    data/processed/all_features_multiatlas.csv \
    data/processed/splits \
    data/processed/multimodal-tensors \
    data/processed/roi-features \
    data/processed/brain_graphs \
    data/processed/population_topology \
    data/processed/mm_gnn \
    data/processed/multi_atlas_safetensors \
    data/processed/song_graphs 2>/dev/null || true

  echo ""
  echo "========================================================================"
  echo "ALL DOWNSTREAM PREPROCESSING COMPLETED AT $(date)"
  echo "Next step: ./scripts/sync_to_hpc.sh <user>@<hpc>:<remote_repo_path>"
  echo "========================================================================"
} 2>&1 | tee -a "${LOG_FILE}"

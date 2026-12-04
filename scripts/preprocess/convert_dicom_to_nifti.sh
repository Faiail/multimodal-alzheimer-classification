#!/bin/bash
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
LOG_DIR="/media/BarraCuda/raffaele/multimodal-alzheimer-classification/data/adni/logs"
mkdir -p "$LOG_DIR"

LOG_FILE="${LOG_DIR}/convert_nifti_$(date +%Y%m%d_%H%M%S).log"
WORKERS="${1:-4}"

echo "Starting ADNI DICOM -> NIfTI conversion (workers=${WORKERS})"
echo "Log file: ${LOG_FILE}"

"${REPO_ROOT}/.venv/bin/python" -u "${REPO_ROOT}/scripts/preprocess/convert_dicom_to_nifti.py" \
  --workers "${WORKERS}" \
  2>&1 | tee -a "${LOG_FILE}"

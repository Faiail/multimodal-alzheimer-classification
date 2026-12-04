#!/bin/bash
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$REPO_ROOT"

LOG_DIR="/media/BarraCuda/raffaele/multimodal-alzheimer-classification/data/adni/logs"
mkdir -p "$LOG_DIR"
LOG_FILE="${LOG_DIR}/mri_pet_preprocess_$(date +%Y%m%d_%H%M%S).log"

GPUS="${1:-0,1,2}"
PY="${REPO_ROOT}/.venv/bin/python"

{
  echo "========================================================================"
  echo "LOCAL SOTA MRI + PET PREPROCESSING PIPELINE"
  echo "Started : $(date)"
  echo "GPUs    : ${GPUS}"
  echo "Log     : ${LOG_FILE}"
  echo "========================================================================"

  echo ""
  echo ">>> STAGE 1/4: Multi-GPU HD-BET Skull-Stripping (7,082 sMRIs)..."
  "$PY" -u scripts/preprocess/run_hdbet_multigpu.py --gpus "${GPUS}"

  echo ""
  echo ">>> STAGE 2/4: N4 + ANTsPy Affine sMRI -> MNI152 (24 CPU workers)..."
  "$PY" -u main.py preprocess --parameters configs/preprocess/mri_template_registration.yaml --cls MRIAtlasRegistrationProcessor

  echo ""
  echo ">>> STAGE 3/4: ANTsPy Rigid PET -> visit-matched sMRI (24 CPU workers)..."
  "$PY" -u main.py preprocess --parameters configs/preprocess/pet_coregistration.yaml --cls CoregistrationProcessor

  echo ""
  echo ">>> STAGE 4/4: ANTsPy Single-Interpolation PET -> MNI152 (24 CPU workers)..."
  "$PY" -u main.py preprocess --parameters configs/preprocess/pet_atlas_registration.yaml --cls PETAtlasRegistrationProcessor

  echo ""
  echo ">>> FINAL AUDIT..."
  "$PY" - <<'PY'
import pandas as pd
from pathlib import Path

df = pd.read_csv("data/processed/multimodal_raw_dataset.csv")
mri_dir = Path("data/processed/mri_atlas_registered")
pet_dir = Path("data/processed/pet_atlas_registered")

exp_mri = set(df["mri_file"].dropna().astype(str))
exp_pet = set(df.loc[df["has_pet"], "pet_file"].dropna().astype(str))

got_mri = {p.name for p in mri_dir.glob("*_mni.nii.gz") if p.stat().st_size > 4096}
got_pet = {p.name for p in pet_dir.glob("*_coreg_mni.nii.gz") if p.stat().st_size > 4096}

miss_mri = sorted(exp_mri - got_mri)
miss_pet = sorted(exp_pet - got_pet)

print(f"sMRI MNI ready : {len(exp_mri & got_mri)} / {len(exp_mri)} (missing={len(miss_mri)})")
print(f"PET  MNI ready : {len(exp_pet & got_pet)} / {len(exp_pet)} (missing={len(miss_pet)})")
if miss_mri or miss_pet:
    print("Missing sMRI sample:", miss_mri[:10])
    print("Missing PET  sample:", miss_pet[:10])
    raise SystemExit(1)
print("ALL MRI & PET VOLUMES VERIFIED 100% READY!")
PY

  echo ""
  echo "========================================================================"
  echo "ALL 4 STAGES COMPLETED SUCCESSFULLY at $(date)"
  echo "========================================================================"
} 2>&1 | tee -a "${LOG_FILE}"

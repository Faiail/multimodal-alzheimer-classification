#!/usr/bin/env python3
"""
Consolidates the ADNI 3T sMRI + AV45 PET SOTA dataset CSV against the actual
converted NIfTI volumes in data/raw/nifti/, producing a verified, clean
data/processed/multimodal_raw_dataset.csv ready for downstream preprocessing.

Guarantees:
  1. Drops rows whose raw MRI NIfTI does not exist (e.g. 2D localizers rejected
     during DICOM -> NIfTI conversion).
  2. Quarantines any orphan NIfTI files in data/raw/nifti/ that are no longer
     referenced by any valid row, ensuring an exact 1-to-1 bijection between
     CSV and data/raw/nifti/.
  3. Preserves all 5 original classes ('CN', 'EMCI', 'MCI', 'LMCI', 'AD') and
     their labels {0, 1, 2, 3, 4} without any a-priori merging.
  4. Populates exact 'raw_mri_file', 'raw_pet_file', 'mri_file' (MNI), and
     'pet_file' (coreg+MNI) columns, plus scanner/delta metadata from the
     master CSV.
"""

from __future__ import annotations

import argparse
from pathlib import Path
import shutil

import pandas as pd


CLASS_MAP_5 = {
    "CN": 0,
    "EMCI": 1,
    "MCI": 2,
    "LMCI": 3,
    "AD": 4,
}


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="Consolidate raw ADNI SOTA dataset CSV.")
    ap.add_argument(
        "--sota-csv",
        type=Path,
        default=Path("/media/BarraCuda/raffaele/multimodal-alzheimer-classification/data/adni/all_features_multimodal_SOTA.csv"),
    )
    ap.add_argument(
        "--master-csv",
        type=Path,
        default=Path("/media/BarraCuda/raffaele/multimodal-alzheimer-classification/data/adni/adni_3t_smri_av45_SOTA_master.csv"),
    )
    ap.add_argument(
        "--nifti-dir",
        type=Path,
        default=Path("/media/BarraCuda/raffaele/multimodal-alzheimer-classification/data/raw/nifti"),
    )
    ap.add_argument(
        "--quarantine-dir",
        type=Path,
        default=Path("/media/BarraCuda/raffaele/multimodal-alzheimer-classification/data/raw/nifti_quarantine"),
    )
    ap.add_argument(
        "--out-csv",
        type=Path,
        default=Path("data/processed/multimodal_raw_dataset.csv"),
    )
    return ap.parse_args()


def main() -> int:
    args = parse_args()

    sota = pd.read_csv(args.sota_csv, low_memory=False)
    master = pd.read_csv(args.master_csv, low_memory=False)

    assert len(sota) == len(master), f"Row mismatch: sota={len(sota)} vs master={len(master)}"

    # Attach useful acquisition metadata from master CSV (aligned 1-to-1 by MRI_Image_ID)
    master_meta = master[["MRI_Image_ID", "MRI_Manufacturer", "MRI_Model", "PET_Delta_Days"]].copy()
    master_meta["mri_scan_id"] = "I" + master_meta["MRI_Image_ID"].astype(int).astype(str)
    master_meta = master_meta.drop(columns=["MRI_Image_ID"]).rename(
        columns={
            "MRI_Manufacturer": "mri_manufacturer",
            "MRI_Model": "mri_model",
            "PET_Delta_Days": "pet_delta_days",
        }
    )
    df = sota.merge(master_meta, on="mri_scan_id", how="left", validate="one_to_one")

    # Scan existing .nii.gz files on disk
    disk_niftis = {p.name for p in args.nifti_dir.glob("*.nii.gz")}
    print(f"[Audit] Found {len(disk_niftis)} .nii.gz files in {args.nifti_dir}")

    # Compute exact expected raw filenames
    df["raw_mri_file"] = df.apply(
        lambda r: f"{r['PTID']}_MPRAGE_{r['mri_scan_id']}.nii.gz", axis=1
    )
    df["raw_pet_file"] = df.apply(
        lambda r: f"{r['PTID']}_PET_AV45_{r['pet_scan_id']}.nii.gz"
        if bool(r["has_pet"]) and pd.notna(r["pet_scan_id"]) and str(r["pet_scan_id"]).strip()
        else "",
        axis=1,
    )

    # Filter out rows whose raw MRI does not exist on disk (e.g. rejected 2D localizers)
    mri_present_mask = df["raw_mri_file"].isin(disk_niftis)
    dropped = df[~mri_present_mask].copy()
    df = df[mri_present_mask].copy().reset_index(drop=True)

    # Verify PET files exist for every row claiming has_pet=True
    pet_rows_mask = df["raw_pet_file"] != ""
    missing_pets = df[pet_rows_mask & (~df["raw_pet_file"].isin(disk_niftis))]
    if len(missing_pets) > 0:
        raise RuntimeError(f"Found {len(missing_pets)} rows referencing missing PET NIfTIs!")

    # Re-sync boolean flags strictly from verified raw files
    df["has_mri"] = True
    df["has_pet"] = df["raw_pet_file"] != ""
    df["has_both"] = df["has_mri"] & df["has_pet"]

    # Populate exact expected registered MNI filenames (matching MRI/PET Atlas Registration processors)
    df["mri_file"] = df["raw_mri_file"].str.replace(".nii.gz", "_mni.nii.gz", regex=False)
    df["pet_file"] = df["raw_pet_file"].apply(
        lambda fn: fn.replace(".nii.gz", "_coreg_mni.nii.gz") if fn else ""
    )

    # Preserve all 5 original classes without any a-priori merging
    df["original_class"] = df["original_class"].astype(str).str.strip()
    mapped = df["original_class"].map(CLASS_MAP_5)
    if mapped.isna().any():
        bad = df.loc[mapped.isna(), "original_class"].unique().tolist()
        raise ValueError(f"Unexpected original_class values: {bad}")
    df["label"] = mapped.astype(int)

    # Quarantine any orphan NIfTIs in data/raw/nifti/ not referenced by the consolidated CSV
    referenced_niftis = set(df["raw_mri_file"]) | {f for f in df["raw_pet_file"] if f}
    orphans = sorted(disk_niftis - referenced_niftis)
    if orphans:
        args.quarantine_dir.mkdir(parents=True, exist_ok=True)
        for fn in orphans:
            src = args.nifti_dir / fn
            dst = args.quarantine_dir / fn
            if src.exists():
                shutil.move(str(src), str(dst))
        print(f"[Quarantine] Moved {len(orphans)} orphan NIfTI file(s) to {args.quarantine_dir}: {orphans}")

    # Re-verify strict 1-to-1 bijection between consolidated CSV and data/raw/nifti/
    final_disk_niftis = {p.name for p in args.nifti_dir.glob("*.nii.gz")}
    assert final_disk_niftis == referenced_niftis, (
        f"Mismatch after quarantine! disk={len(final_disk_niftis)} vs csv={len(referenced_niftis)}"
    )

    # Sort deterministically by (PTID, EXAMDATE, scan_id)
    df = df.sort_values(["PTID", "EXAMDATE", "scan_id"]).reset_index(drop=True)

    # Save consolidated CSV
    args.out_csv.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(args.out_csv, index=False)

    # Also save a synced copy alongside the raw ADNI directory on BarraCuda
    barra_copy = args.sota_csv.parent / "multimodal_raw_dataset_SOTA_consolidated.csv"
    df.to_csv(barra_copy, index=False)

    print("\n" + "=" * 72)
    print("CONSOLIDATED RAW DATASET SUMMARY")
    print("=" * 72)
    print(f"  Output CSV          : {args.out_csv} ({len(df)} rows)")
    print(f"  BarraCuda copy      : {barra_copy}")
    print(f"  Dropped rows        : {len(dropped)} ({dropped['mri_scan_id'].tolist()})")
    print(f"  Unique patients     : {df['PTID'].nunique()}")
    print(f"  Unique raw sMRI     : {df['raw_mri_file'].nunique()}")
    print(f"  Unique raw PET AV45 : {df.loc[df['has_pet'], 'raw_pet_file'].nunique()}")
    print(f"  Rows with MRI+PET   : {int(df['has_both'].sum())} ({100.0 * df['has_both'].mean():.1f}%)")
    print(f"  Total NIfTIs on disk: {len(final_disk_niftis)} (exact 1-to-1 match: OK)")
    print("\n  5-class distribution (original_class / label):")
    for (cls, lbl), cnt in df.groupby(["original_class", "label"]).size().sort_index(level=1).items():
        print(f"    {cls:<4} (label={lbl}): {cnt:>5} ({100.0 * cnt / len(df):5.1f}%)")
    print("\n  Scanner field strength:", df["field_strength"].value_counts().to_dict())
    print("  Protocol (COLPROT)    :", df["COLPROT"].value_counts().to_dict())

    return 0


if __name__ == "__main__":
    raise SystemExit(main())

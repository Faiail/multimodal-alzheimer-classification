from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor, as_completed
import os
from pathlib import Path
import re
import time
from typing import Dict, List, Optional, Tuple

from monai.transforms import (
    Compose,
    EnsureChannelFirst,
    EnsureType,
    NormalizeIntensity,
    Resize,
)
import nibabel as nib
import numpy as np
import pandas as pd
from safetensors.torch import save_file
import torch

from src.utils import ParameterKeys


_W_MRI_TRANSFORM = None
_W_PET_TRANSFORM = None


def _init_tensor_worker(target_size: Tuple[int, int, int], normalize_pet: bool) -> None:
    global _W_MRI_TRANSFORM, _W_PET_TRANSFORM
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"
    torch.set_num_threads(1)

    _W_MRI_TRANSFORM = Compose([
        EnsureChannelFirst(channel_dim="no_channel"),
        Resize(spatial_size=target_size, mode="trilinear"),
        NormalizeIntensity(nonzero=True, channel_wise=True),
        EnsureType(data_type="tensor", dtype=torch.float32),
    ])

    pet_transforms = [
        EnsureChannelFirst(channel_dim="no_channel"),
        Resize(spatial_size=target_size, mode="trilinear"),
    ]
    if normalize_pet:
        pet_transforms.append(NormalizeIntensity(nonzero=True, channel_wise=True))
    pet_transforms.append(EnsureType(data_type="tensor", dtype=torch.float32))
    _W_PET_TRANSFORM = Compose(pet_transforms)


def _load_nifti_3d(path: Path) -> np.ndarray:
    img = nib.load(str(path))
    data = np.asanyarray(img.dataobj).astype(np.float32)
    if data.ndim == 4 and data.shape[-1] > 1:
        data = np.mean(data, axis=-1).astype(np.float32)
    elif data.ndim == 4 and data.shape[-1] == 1:
        data = data[..., 0]
    return data


def _build_one_safetensor(
    mri_path_str: Optional[str],
    pet_path_str: Optional[str],
    st_path_str: str,
    skip_existing: bool,
) -> Tuple[str, str]:
    st_path = Path(st_path_str)
    if skip_existing and st_path.exists() and st_path.stat().st_size > 1024:
        return "skipped", ""

    tmp_path = st_path.parent / f".{st_path.name}.tmp.{os.getpid()}"
    try:
        tensors_to_save: Dict[str, torch.Tensor] = {}

        if mri_path_str:
            mri_raw = _load_nifti_3d(Path(mri_path_str))
            tensors_to_save["mri"] = _W_MRI_TRANSFORM(mri_raw).contiguous()

        if pet_path_str:
            pet_raw = _load_nifti_3d(Path(pet_path_str))
            tensors_to_save["pet"] = _W_PET_TRANSFORM(pet_raw).contiguous()

        save_file(tensors_to_save, str(tmp_path))
        os.replace(tmp_path, st_path)
        return "created", ""
    except Exception as exc:
        return "failed", f"{st_path.name}: {exc}"
    finally:
        if tmp_path.exists():
            tmp_path.unlink(missing_ok=True)


def _clean_str(val) -> str:
    if val is None or pd.isna(val):
        return ""
    s = str(val).strip()
    return "" if s.lower() in ("nan", "none", "") else s


def _norm_scan_id(val) -> Optional[str]:
    s = _clean_str(val)
    if not s:
        return None
    try:
        return f"I{int(float(s))}"
    except ValueError:
        return s if s.startswith("I") else f"I{s}"


class MultimodalTensorProcessor:
    """
    Multimodal 3D Tensorial Preprocessing with MONAI and SafeTensors.

    For each row in the dataset:
      - Strictly matches visit-level registered sMRI and PET volumes in MNI152 space
        using explicit filename / scan-ID columns (preventing cross-visit PET leakage).
      - Applies MONAI 3D spatial resizing and nonzero brain Z-score normalization.
      - Atomically serializes the volume(s) into <PTID><scan_id>.safetensors.
      - Updates 'has_mri', 'has_pet', 'has_both', 'mri_file', 'pet_file', and
        'safetensor_file' in-place (never duplicating columns).
    """

    def __init__(self, parameters: dict):
        self.parameters = parameters
        self.init()

    def init(self):
        raw_dataset_path = self.parameters.get(
            ParameterKeys.RAW_DATASET,
            self.parameters.get(ParameterKeys.DATA_ROOT, "data/processed/multimodal_raw_dataset.csv"),
        )
        self.raw_dataset_path = Path(raw_dataset_path)

        mri_dir = self.parameters.get(
            ParameterKeys.MRI_DIR, "data/processed/mri_atlas_registered"
        )
        self.mri_dir = Path(mri_dir)

        pet_dir = self.parameters.get(
            ParameterKeys.PET_DIR, "data/processed/pet_atlas_registered"
        )
        self.pet_dir = Path(pet_dir)

        out_dir = self.parameters.get(
            ParameterKeys.OUT_DIR, "data/processed/multimodal-tensors"
        )
        self.output_dir = Path(out_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)

        out_csv = self.parameters.get(
            ParameterKeys.OUT_CSV,
            str(self.raw_dataset_path.parent / "all_features_multimodal.csv"),
        )
        self.output_csv = Path(out_csv)

        self.skip_existing = bool(self.parameters.get(ParameterKeys.SKIP, True))
        self.target_size = tuple(int(x) for x in self.parameters.get(ParameterKeys.TARGET_SIZE, (128, 128, 128)))
        self.normalize_pet = bool(self.parameters.get(ParameterKeys.NORMALIZE_PET, True))
        self.only_paired = bool(self.parameters.get(ParameterKeys.ONLY_PAIRED, False))
        self.n_workers = int(self.parameters.get("n_workers", min(16, max(1, (os.cpu_count() or 4) // 2))))
        self.limit = self.parameters.get("limit")

    def _extract_id_tokens(self, row: pd.Series) -> Tuple[Optional[str], Optional[str], Optional[str]]:
        """
        Returns (patient_id, mri_scan_id, pet_scan_id) for a dataset row.
        """
        patient_id = _clean_str(row["PTID"]) if "PTID" in row else ""
        if not patient_id:
            for col in ["subject_id", "subject", "image_id", "filename", "ID"]:
                if col in row and pd.notna(row[col]):
                    m_ptid = re.search(r"([0-9]{3}_S_[0-9]{4})", str(row[col]))
                    if m_ptid:
                        patient_id = m_ptid.group(1)
                        break

        mri_scan_id = None
        for col in ["mri_scan_id", "scan_id", "IMAGEUID", "IMAGEUID_bl", "image_uid"]:
            if col in row:
                mri_scan_id = _norm_scan_id(row[col])
                if mri_scan_id:
                    break

        pet_scan_id = _norm_scan_id(row["pet_scan_id"]) if "pet_scan_id" in row else None
        return (patient_id or None), mri_scan_id, pet_scan_id

    def _index_imaging_files(self) -> Tuple[Dict[str, Path], Dict[str, List[Path]], Dict[str, Path], Dict[str, List[Path]]]:
        mri_by_scan: Dict[str, Path] = {}
        mri_by_patient: Dict[str, List[Path]] = {}
        for mri_file in sorted(self.mri_dir.glob("*_mni.nii*")):
            clean = mri_file.name.replace("_mni.nii.gz", "").replace("_mni.nii", "")
            m_ptid = re.search(r"([0-9]{3}_S_[0-9]{4})", clean)
            m_scan = re.search(r"_(I[0-9]+)(?:_|$)", clean)
            if m_ptid:
                mri_by_patient.setdefault(m_ptid.group(1), []).append(mri_file)
            if m_scan:
                mri_by_scan[m_scan.group(1)] = mri_file

        pet_by_scan: Dict[str, Path] = {}
        pet_by_patient: Dict[str, List[Path]] = {}
        for pet_file in sorted(self.pet_dir.glob("*_mni.nii*")):
            clean = pet_file.name.replace("_coreg_mni.nii.gz", "").replace("_coreg_mni.nii", "")
            m_ptid = re.search(r"([0-9]{3}_S_[0-9]{4})", clean)
            m_scan = re.search(r"_(I[0-9]+)(?:_|$)", clean)
            if m_ptid:
                pet_by_patient.setdefault(m_ptid.group(1), []).append(pet_file)
            if m_scan:
                pet_by_scan[m_scan.group(1)] = pet_file

        return mri_by_scan, mri_by_patient, pet_by_scan, pet_by_patient

    def launch(self):
        if not self.raw_dataset_path.exists():
            raise FileNotFoundError(f"Raw dataset CSV not found at: {self.raw_dataset_path}")

        t0 = time.time()
        print("=" * 72, flush=True)
        print("MULTIMODAL 3D SAFETENSOR PROCESSOR (MONAI, strict visit-level pairing)", flush=True)
        print("=" * 72, flush=True)
        print(f"  Raw dataset   : {self.raw_dataset_path}", flush=True)
        print(f"  MRI atlas dir : {self.mri_dir}", flush=True)
        print(f"  PET atlas dir : {self.pet_dir}", flush=True)
        print(f"  Output dir    : {self.output_dir}", flush=True)
        print(f"  Output CSV    : {self.output_csv}", flush=True)
        print(f"  Target size   : {self.target_size} | normalize_pet={self.normalize_pet} | workers={self.n_workers}", flush=True)

        mri_by_scan, mri_by_patient, pet_by_scan, pet_by_patient = self._index_imaging_files()
        print(f"  Indexed MRI   : {len(mri_by_scan)} scans ({len(mri_by_patient)} patients)", flush=True)
        print(f"  Indexed PET   : {len(pet_by_scan)} scans ({len(pet_by_patient)} patients)", flush=True)

        df = pd.read_csv(self.raw_dataset_path, low_memory=False).copy()
        if self.limit is not None and int(self.limit) > 0:
            df = df.iloc[: int(self.limit)].copy().reset_index(drop=True)
        print(f"  Dataset rows  : {len(df)}", flush=True)

        # Strict mode whenever CSV explicitly tracks per-visit PET pairing
        strict_pet_pairing = ("pet_scan_id" in df.columns) or ("pet_file" in df.columns)
        strict_mri_pairing = ("mri_scan_id" in df.columns) or ("mri_file" in df.columns)

        has_mri_list: List[bool] = []
        has_pet_list: List[bool] = []
        has_both_list: List[bool] = []
        mri_file_list: List[str] = []
        pet_file_list: List[str] = []
        safetensor_file_list: List[str] = []
        jobs: List[Tuple[Optional[str], Optional[str], str]] = []

        count_no_files = 0

        for _, row in df.iterrows():
            ptid, mri_scan_id, pet_scan_id = self._extract_id_tokens(row)

            # 1. Strict visit-level MRI lookup
            mri_path: Optional[Path] = None
            explicit_mri = _clean_str(row["mri_file"]) if "mri_file" in row else ""
            if explicit_mri and (self.mri_dir / explicit_mri).exists():
                mri_path = self.mri_dir / explicit_mri
            elif mri_scan_id and mri_scan_id in mri_by_scan:
                mri_path = mri_by_scan[mri_scan_id]
            elif (not strict_mri_pairing) and ptid and ptid in mri_by_patient:
                mri_path = mri_by_patient[ptid][0]

            # 2. Strict visit-level PET lookup (NO cross-visit patient fallback!)
            pet_path: Optional[Path] = None
            if strict_pet_pairing:
                explicit_pet = _clean_str(row["pet_file"]) if "pet_file" in row else ""
                if explicit_pet and (self.pet_dir / explicit_pet).exists():
                    pet_path = self.pet_dir / explicit_pet
                elif pet_scan_id and pet_scan_id in pet_by_scan:
                    pet_path = pet_by_scan[pet_scan_id]
            else:
                if mri_scan_id and mri_scan_id in pet_by_scan:
                    pet_path = pet_by_scan[mri_scan_id]
                elif ptid and ptid in pet_by_patient:
                    pet_path = pet_by_patient[ptid][0]

            has_mri = mri_path is not None
            has_pet = pet_path is not None
            has_both = has_mri and has_pet

            has_mri_list.append(has_mri)
            has_pet_list.append(has_pet)
            has_both_list.append(has_both)
            mri_file_list.append(mri_path.name if mri_path else "")
            pet_file_list.append(pet_path.name if pet_path else "")

            if (self.only_paired and not has_both) or (not has_mri and not has_pet):
                safetensor_file_list.append("")
                count_no_files += 1
                continue

            fname_ptid = ptid if ptid else "UNKNOWN"
            fname_scan = mri_scan_id if mri_scan_id else "I0"
            st_filename = f"{fname_ptid}{fname_scan}.safetensors"
            st_path = self.output_dir / st_filename
            safetensor_file_list.append(st_filename)
            jobs.append((str(mri_path) if mri_path else None, str(pet_path) if pet_path else None, str(st_path)))

        count_created = 0
        count_skipped = 0
        count_failed = 0
        log_every = 1 if len(jobs) <= 20 else 250

        with ProcessPoolExecutor(
            max_workers=self.n_workers,
            initializer=_init_tensor_worker,
            initargs=(self.target_size, self.normalize_pet),
        ) as pool:
            futs = [
                pool.submit(_build_one_safetensor, m_s, p_s, st_s, self.skip_existing)
                for (m_s, p_s, st_s) in jobs
            ]
            processed = 0
            for fut in as_completed(futs):
                status, err = fut.result()
                processed += 1
                if status == "created":
                    count_created += 1
                elif status == "skipped":
                    count_skipped += 1
                else:
                    count_failed += 1
                    print(f"  [FAIL] {err}", flush=True)

                if processed % log_every == 0 or processed == len(jobs):
                    elapsed = max(time.time() - t0, 1e-6)
                    rate = processed / elapsed
                    eta_min = (len(jobs) - processed) / rate / 60.0 if rate > 0 else 0.0
                    print(
                        f"  [SafeTensors {processed:>5}/{len(jobs)}] "
                        f"created={count_created} skip={count_skipped} fail={count_failed} | "
                        f"{rate:.2f} scans/s | ETA {eta_min:.1f} min",
                        flush=True,
                    )

        # In-place column updates (never duplicates existing columns)
        df["has_mri"] = has_mri_list
        df["has_pet"] = has_pet_list
        df["has_both"] = has_both_list
        df["mri_file"] = mri_file_list
        df["pet_file"] = pet_file_list
        df["safetensor_file"] = safetensor_file_list

        self.output_csv.parent.mkdir(parents=True, exist_ok=True)
        df.to_csv(self.output_csv, index=False)

        print("\n[Multimodal Tensor Processor Summary]", flush=True)
        print(f"  Elapsed                : {(time.time() - t0) / 60.0:.2f} min", flush=True)
        print(f"  SafeTensors generated  : {count_created}", flush=True)
        print(f"  SafeTensors skipped    : {count_skipped}", flush=True)
        print(f"  SafeTensors failed     : {count_failed}", flush=True)
        print(f"  Rows with MRI & PET    : {sum(has_both_list)}", flush=True)
        print(f"  Rows with MRI only     : {sum(1 for m, p in zip(has_mri_list, has_pet_list) if m and not p)}", flush=True)
        print(f"  Rows with PET only     : {sum(1 for m, p in zip(has_mri_list, has_pet_list) if p and not m)}", flush=True)
        print(f"  Rows without imaging   : {count_no_files}", flush=True)
        print(f"  SafeTensors saved to   : {self.output_dir}", flush=True)
        print(f"  Updated CSV saved to   : {self.output_csv}", flush=True)

        if count_failed > 0:
            raise RuntimeError(f"MultimodalTensorProcessor had {count_failed} failed scans.")

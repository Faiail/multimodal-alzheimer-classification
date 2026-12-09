from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor, as_completed
import os
from pathlib import Path
import time
from typing import List, Optional, Tuple

import nibabel as nib
import numpy as np
import pandas as pd
from safetensors.torch import save_file
import torch

from src.data.utils import BatchKeys
from src.utils import ParameterKeys


# Worker-local precomputed atlas masks & LUT (initialized once per worker process)
_W_ATLAS_SHAPE = None
_W_NUM_ROIS = None
_W_FG_MASK = None
_W_ROI_IDX_FG = None
_W_ROI_COUNTS = None
_W_REF_MASK_FG = None
_W_MRI_DIR = None
_W_PET_DIR = None
_W_OUT_DIR = None


def _init_roi_worker(
    atlas_path: str,
    reference_labels: List[int],
    mri_dir: str,
    pet_dir: str,
    out_dir: str,
) -> None:
    global _W_ATLAS_SHAPE, _W_NUM_ROIS, _W_FG_MASK, _W_ROI_IDX_FG, _W_ROI_COUNTS, _W_REF_MASK_FG
    global _W_MRI_DIR, _W_PET_DIR, _W_OUT_DIR

    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"
    torch.set_num_threads(1)

    atlas = nib.load(atlas_path).get_fdata()
    atlas_tensor = np.rint(atlas).astype(np.int16)
    if atlas_tensor.ndim == 4:
        atlas_tensor = atlas_tensor[..., 0]

    roi_labels = sorted([int(x) for x in np.unique(atlas_tensor) if x > 0])
    num_rois = len(roi_labels)
    lut = np.zeros(int(atlas_tensor.max()) + 1, dtype=np.int16)
    for idx, label_id in enumerate(roi_labels):
        lut[label_id] = idx + 1

    fg_mask = atlas_tensor > 0
    fg_atlas = atlas_tensor[fg_mask]
    roi_idx_fg = lut[fg_atlas] - 1
    roi_counts = np.maximum(
        np.bincount(roi_idx_fg, minlength=num_rois).astype(np.float32),
        1.0,
    )
    ref_mask_fg = np.isin(fg_atlas, list(reference_labels))

    _W_ATLAS_SHAPE = atlas_tensor.shape
    _W_NUM_ROIS = num_rois
    _W_FG_MASK = fg_mask
    _W_ROI_IDX_FG = roi_idx_fg
    _W_ROI_COUNTS = roi_counts
    _W_REF_MASK_FG = ref_mask_fg
    _W_MRI_DIR = mri_dir
    _W_PET_DIR = pet_dir
    _W_OUT_DIR = out_dir


def _compute_mri_features_worker(mri_pth: str) -> np.ndarray:
    mri = np.asanyarray(nib.load(f"{_W_MRI_DIR}/{mri_pth}").dataobj, dtype=np.float32)
    if mri.ndim == 4:
        mri = mri[..., 0]
    if _W_ATLAS_SHAPE != mri.shape:
        raise ValueError(
            f"Shape mismatch: atlas {_W_ATLAS_SHAPE} vs. MRI {mri.shape}. "
            "Resample the atlas to match the MRI grid first."
        )

    vals = mri[_W_FG_MASK]
    has_negative = bool(np.any(vals < 0.0))
    valid_vals = vals if has_negative else vals[vals > 0.0]
    if valid_vals.size < 100:
        return np.zeros((_W_NUM_ROIS, 3), dtype=np.float32)

    p_low, p_high = np.percentile(valid_vals, [0.5, 99.5])
    clipped = np.clip(valid_vals, p_low, p_high)
    hist, bin_edges = np.histogram(clipped, bins=256)
    bin_centers = 0.5 * (bin_edges[:-1] + bin_edges[1:])
    hist_f = hist.astype(np.float64)
    centers = np.percentile(clipped, [15.0, 50.0, 85.0])
    for _ in range(30):
        distances = np.abs(bin_centers[:, None] - centers[None, :])
        assign = np.argmin(distances, axis=1)
        new_centers = np.array(
            [
                np.sum(bin_centers[assign == k] * hist_f[assign == k])
                / max(np.sum(hist_f[assign == k]), 1e-8)
                for k in range(3)
            ]
        )
        if np.allclose(centers, new_centers, atol=1e-3):
            break
        centers = new_centers
    centers = np.sort(centers)
    t_csf_gm = 0.5 * (centers[0] + centers[1])
    t_gm_wm = 0.5 * (centers[1] + centers[2])

    fg_valid = np.ones_like(vals, dtype=bool) if has_negative else (vals > 0.0)
    csf_mask = fg_valid & (vals <= t_csf_gm)
    gm_mask = fg_valid & (vals > t_csf_gm) & (vals <= t_gm_wm)
    wm_mask = fg_valid & (vals > t_gm_wm)

    gm = np.bincount(_W_ROI_IDX_FG, weights=gm_mask.astype(np.float32), minlength=_W_NUM_ROIS) / _W_ROI_COUNTS
    wm = np.bincount(_W_ROI_IDX_FG, weights=wm_mask.astype(np.float32), minlength=_W_NUM_ROIS) / _W_ROI_COUNTS
    csf = np.bincount(_W_ROI_IDX_FG, weights=csf_mask.astype(np.float32), minlength=_W_NUM_ROIS) / _W_ROI_COUNTS
    return np.stack([gm, wm, csf], axis=1).astype(np.float32)


def _compute_pet_features_worker(pet_pth: Optional[str], has_pet: bool) -> np.ndarray:
    has_pet_flag = bool(has_pet) and not (
        isinstance(has_pet, str) and has_pet.lower() in ("false", "0", "none", "nan")
    )
    pet_str = "" if (pet_pth is None or pd.isna(pet_pth)) else str(pet_pth).strip()
    pet_full = f"{_W_PET_DIR}/{pet_str}" if pet_str else ""
    pet_file_valid = (
        has_pet_flag
        and pet_str.lower() not in ("nan", "none", "")
        and os.path.exists(pet_full)
    )
    if not pet_file_valid:
        return np.zeros((_W_NUM_ROIS, 1), dtype=np.float32)

    pet = np.asanyarray(nib.load(pet_full).dataobj, dtype=np.float32)
    if pet.ndim == 4:
        pet = np.mean(pet, axis=-1).astype(np.float32)
    if _W_ATLAS_SHAPE != pet.shape:
        raise ValueError(
            f"Shape mismatch: atlas {_W_ATLAS_SHAPE} vs. PET {pet.shape}. "
            "Resample the atlas to match the PET grid first."
        )

    fg_pet = pet[_W_FG_MASK]
    ref_vals = fg_pet[_W_REF_MASK_FG]
    ref_valid = ref_vals[ref_vals > 0.0] if np.any(ref_vals > 0.0) else ref_vals
    ref_mean = float(np.mean(ref_valid)) if ref_valid.size > 0 else 0.0
    if ref_mean <= 1e-8:
        return np.zeros((_W_NUM_ROIS, 1), dtype=np.float32)

    valid = fg_pet > 0.0
    if not np.any(valid):
        return np.zeros((_W_NUM_ROIS, 1), dtype=np.float32)

    roi_idx_valid = _W_ROI_IDX_FG[valid]
    roi_sums = np.bincount(roi_idx_valid, weights=fg_pet[valid], minlength=_W_NUM_ROIS).astype(np.float32)
    roi_counts = np.bincount(roi_idx_valid, minlength=_W_NUM_ROIS).astype(np.float32)
    roi_means = np.divide(
        roi_sums,
        roi_counts,
        out=np.zeros(_W_NUM_ROIS, dtype=np.float32),
        where=roi_counts > 0,
    )
    suvr = (roi_means / ref_mean).astype(np.float32)
    return suvr[:, None]


def _process_one_roi(
    mri_file: str,
    pet_file: Optional[str],
    out_fname: str,
    has_pet: bool,
    skip: bool,
) -> Tuple[str, str]:
    out_path = Path(_W_OUT_DIR) / out_fname
    if skip and out_path.exists() and out_path.stat().st_size > 256:
        return "skipped", ""

    tmp_path = out_path.parent / f".{out_fname}.tmp.{os.getpid()}"
    try:
        mri_tensor = _compute_mri_features_worker(mri_file)
        pet_tensor = _compute_pet_features_worker(pet_file, has_pet)
        scan_tensor = torch.cat(
            [torch.from_numpy(mri_tensor), torch.from_numpy(pet_tensor)], dim=-1
        ).float().contiguous()
        save_file({BatchKeys.ROI: scan_tensor}, str(tmp_path))
        os.replace(tmp_path, out_path)
        return "created", ""
    except Exception as exc:
        return "failed", f"{out_fname}: {exc}"
    finally:
        if tmp_path.exists():
            tmp_path.unlink(missing_ok=True)


class ROIFeatureProcessor:
    def __init__(self, parameters: dict):
        self.parameters = parameters
        self.init()

    def init(self):
        data_path = self.parameters.get(
            ParameterKeys.DATA,
            self.parameters.get(ParameterKeys.RAW_DATASET),
        )
        self.raw_dataset = pd.read_csv(data_path, low_memory=False)
        self.out_dir = self.parameters.get(ParameterKeys.OUT_DIR, "./")
        os.makedirs(self.out_dir, exist_ok=True)
        self.atlas_path = self.parameters.get(ParameterKeys.ATLAS)
        self.pbar = bool(self.parameters.get(ParameterKeys.PBAR, False))
        self.skip = bool(self.parameters.get(ParameterKeys.SKIP, True))
        self.mri_dir = self.parameters.get(ParameterKeys.MRI_DIR)
        self.pet_dir = self.parameters.get(ParameterKeys.PET_DIR)
        self.reference_labels = self.parameters.get(ParameterKeys.LABEL) or list(range(95, 113))
        self.n_workers = int(self.parameters.get("n_workers", min(16, max(1, (os.cpu_count() or 4) // 2))))
        self.limit = self.parameters.get("limit")

    def launch(self):
        df = self.raw_dataset
        if self.limit is not None and int(self.limit) > 0:
            df = df.iloc[: int(self.limit)]

        data_list = df[["mri_file", "pet_file", "safetensor_file", "has_pet"]].values.tolist()
        t0 = time.time()

        print("=" * 72, flush=True)
        print("ROI FEATURE PROCESSOR (AAL3 GM/WM/CSF + Cerebellum-Normalized SUVR)", flush=True)
        print("=" * 72, flush=True)
        print(f"  Scans     : {len(data_list)} | workers={self.n_workers} | skip={self.skip}", flush=True)
        print(f"  MRI dir   : {self.mri_dir}", flush=True)
        print(f"  PET dir   : {self.pet_dir}", flush=True)
        print(f"  Atlas     : {self.atlas_path}", flush=True)
        print(f"  Output dir: {self.out_dir}", flush=True)

        count_created = 0
        count_skipped = 0
        count_failed = 0
        log_every = 1 if len(data_list) <= 20 else 250

        with ProcessPoolExecutor(
            max_workers=self.n_workers,
            initializer=_init_roi_worker,
            initargs=(
                str(self.atlas_path),
                list(self.reference_labels),
                str(self.mri_dir),
                str(self.pet_dir),
                str(self.out_dir),
            ),
        ) as pool:
            futs = [
                pool.submit(_process_one_roi, mri_f, pet_f, out_fn, has_p, self.skip)
                for (mri_f, pet_f, out_fn, has_p) in data_list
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

                if processed % log_every == 0 or processed == len(data_list):
                    elapsed = max(time.time() - t0, 1e-6)
                    rate = processed / elapsed
                    eta_min = (len(data_list) - processed) / rate / 60.0 if rate > 0 else 0.0
                    print(
                        f"  [ROI {processed:>5}/{len(data_list)}] "
                        f"created={count_created} skip={count_skipped} fail={count_failed} | "
                        f"{rate:.2f} scans/s | ETA {eta_min:.1f} min",
                        flush=True,
                    )

        print("\n[ROI Feature Processor Summary]", flush=True)
        print(f"  Elapsed   : {(time.time() - t0) / 60.0:.2f} min", flush=True)
        print(f"  Created   : {count_created}", flush=True)
        print(f"  Skipped   : {count_skipped}", flush=True)
        print(f"  Failed    : {count_failed}", flush=True)
        print(f"  Output dir: {self.out_dir}", flush=True)

        if count_failed > 0:
            raise RuntimeError(f"ROIFeatureProcessor had {count_failed} failed scans.")

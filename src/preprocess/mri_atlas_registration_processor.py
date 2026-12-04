from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor, as_completed
import csv
import os
from pathlib import Path
import shutil
import time
from typing import Dict, List, Optional, Tuple

import ants
import nibabel as nib
import numpy as np
import pandas as pd

from src.utils import ParameterKeys


# Worker-local cached template & atlas arrays (loaded once per process)
_W_MNI_ANTS = None
_W_MNI_ARR = None
_W_BRAIN_MASK = None
_W_COORDS_BRAIN = None
_W_COM_MNI = None


def _init_mri_worker(template_path: str, atlas_path: Optional[str]) -> None:
    global _W_MNI_ANTS, _W_MNI_ARR, _W_BRAIN_MASK, _W_COORDS_BRAIN, _W_COM_MNI
    os.environ["ITK_GLOBAL_DEFAULT_NUMBER_OF_THREADS"] = "1"
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"

    _W_MNI_ANTS = ants.image_read(template_path)
    _W_MNI_ARR = _W_MNI_ANTS.numpy().astype(np.float32)

    if atlas_path and Path(atlas_path).exists():
        aal = nib.load(atlas_path).get_fdata()
        _W_BRAIN_MASK = aal > 0
    else:
        _W_BRAIN_MASK = _W_MNI_ARR > 0

    _W_COORDS_BRAIN = np.argwhere(_W_BRAIN_MASK)
    _W_COM_MNI = np.average(
        _W_COORDS_BRAIN, axis=0, weights=np.maximum(_W_MNI_ARR[_W_BRAIN_MASK], 0.0)
    )


def _atomic_write_ants(img, target: Path) -> None:
    tmp_path = target.parent / f".{target.name}.tmp.{os.getpid()}.nii.gz"
    try:
        ants.image_write(img, str(tmp_path))
        os.replace(tmp_path, target)
    finally:
        if tmp_path.exists():
            tmp_path.unlink(missing_ok=True)


def _atomic_copy(src: Path, dst: Path) -> None:
    tmp_path = dst.parent / f".{dst.name}.tmp.{os.getpid()}"
    try:
        shutil.copyfile(src, tmp_path)
        os.replace(tmp_path, dst)
    finally:
        if tmp_path.exists():
            tmp_path.unlink(missing_ok=True)


def _compute_mri_qc(mri_arr: np.ndarray, det_val: float) -> Tuple[float, float, float, float]:
    m1 = mri_arr[_W_BRAIN_MASK]
    m2 = _W_MNI_ARR[_W_BRAIN_MASK]
    ncc_brain = float(np.corrcoef(m1, m2)[0, 1]) if m1.std() > 0 else 0.0
    ncc_full = float(np.corrcoef(mri_arr.ravel(), _W_MNI_ARR.ravel())[0, 1]) if mri_arr.std() > 0 else 0.0
    pos = mri_arr[mri_arr > 0]
    thr = 0.05 * float(np.percentile(pos, 99)) if pos.size > 0 else 1.0
    aal3_cov = float((m1 > thr).mean())
    com_mri = (
        np.average(_W_COORDS_BRAIN, axis=0, weights=np.maximum(m1, 0.0))
        if m1.sum() > 0
        else np.zeros(3)
    )
    com_shift = float(np.linalg.norm(com_mri - _W_COM_MNI))
    return ncc_brain, ncc_full, aal3_cov, com_shift


def _register_single_mri(
    in_mri_str: str,
    mask_str: Optional[str],
    out_mri_str: str,
    out_mat_str: str,
    out_warp_str: Optional[str],
    transform_type: str,
    run_n4: bool,
    skip_existing: bool,
) -> dict:
    in_mri = Path(in_mri_str)
    out_mri = Path(out_mri_str)
    out_mat = Path(out_mat_str)
    out_warp = Path(out_warp_str) if out_warp_str else None
    needs_warp = "SYN" in transform_type.upper()

    if (
        skip_existing
        and out_mri.exists()
        and out_mri.stat().st_size > 4096
        and out_mat.exists()
        and out_mat.stat().st_size > 64
        and (not needs_warp or (out_warp and out_warp.exists() and out_warp.stat().st_size > 4096))
    ):
        return {
            "file": out_mri.name,
            "status": "skipped",
            "ncc_brain": None,
            "ncc_full": None,
            "det_affine": None,
            "aal3_cov": None,
            "com_shift_mm": None,
            "error": "",
        }

    temp_files: List[str] = []
    try:
        img = ants.image_read(str(in_mri))
        if mask_str and Path(mask_str).exists():
            mask = ants.image_read(mask_str)
        else:
            mask = (img > 0).astype("float32")

        if run_n4:
            img_proc = ants.n4_bias_field_correction(
                img,
                mask=mask,
                shrink_factor=4,
                convergence={"iters": [50, 50, 30, 20], "tol": 1e-6},
            )
            img_proc = img_proc * mask
        else:
            img_proc = img

        reg = ants.registration(
            fixed=_W_MNI_ANTS,
            moving=img_proc,
            type_of_transform=transform_type,
            random_seed=42,
            verbose=False,
        )
        temp_files.extend(reg.get("fwdtransforms", []))
        temp_files.extend(reg.get("invtransforms", []))

        warped = reg["warpedmovout"]
        warped_arr = np.maximum(warped.numpy().astype(np.float32), 0.0)
        warped_clean = warped.new_image_like(warped_arr)

        aff_candidates = [t for t in reg["fwdtransforms"] if t.endswith(".mat")]
        if not aff_candidates:
            raise RuntimeError(f"No .mat affine transform produced for {in_mri.name}")
        aff_src = Path(aff_candidates[0])
        tx = ants.read_transform(str(aff_src))
        det_val = float(np.linalg.det(np.asarray(tx.parameters[:9]).reshape(3, 3)))

        _atomic_write_ants(warped_clean, out_mri)
        _atomic_copy(aff_src, out_mat)

        if needs_warp and out_warp is not None:
            warp_candidates = [t for t in reg["fwdtransforms"] if t.endswith(".nii.gz")]
            if warp_candidates:
                _atomic_copy(Path(warp_candidates[0]), out_warp)

        ncc_brain, ncc_full, aal3_cov, com_shift = _compute_mri_qc(warped_arr, det_val)
        return {
            "file": out_mri.name,
            "status": "done",
            "ncc_brain": round(ncc_brain, 4),
            "ncc_full": round(ncc_full, 4),
            "det_affine": round(det_val, 4),
            "aal3_cov": round(aal3_cov, 4),
            "com_shift_mm": round(com_shift, 2),
            "error": "",
        }
    except Exception as exc:
        return {
            "file": out_mri.name,
            "status": "failed",
            "ncc_brain": None,
            "ncc_full": None,
            "det_affine": None,
            "aal3_cov": None,
            "com_shift_mm": None,
            "error": str(exc),
        }
    finally:
        for tf in set(temp_files):
            try:
                p = Path(tf)
                if p.exists():
                    p.unlink(missing_ok=True)
            except Exception:
                pass


class MRIAtlasRegistrationProcessor:
    """
    Registers skull-stripped sMRI (T1 MPRAGE) scans to MNI152_T1_1mm space
    using ANTsPy (N4 Bias Field Correction + Affine or SyNRA registration),
    parallelized across CPU workers with inline quality control metrics.
    """

    def __init__(self, parameters: dict):
        self.parameters = parameters
        self.init()

    def init(self):
        self.nifti_dir = Path(
            self.parameters.get("brain_dir", self.parameters.get(ParameterKeys.IN_DIR, "data/processed/mri_brain"))
        )
        self.output_dir = Path(self.parameters.get(ParameterKeys.OUT_DIR, "data/processed/mri_atlas_registered"))
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.skip_existing = bool(self.parameters.get(ParameterKeys.SKIP, True))

        template_path = self.parameters.get(
            ParameterKeys.TEMPLATE, "data/processed/MNI152_T1_1mm.nii.gz"
        )
        self.template_path = Path(template_path)
        self.atlas_path = Path(
            self.parameters.get("atlas", "data/processed/AAL3v1_1mm_197x233x189.nii.gz")
        )
        self.dataset_csv = self.parameters.get("dataset_csv")
        self.transform_type = str(self.parameters.get("transform_type", "Affine"))
        self.run_n4 = bool(self.parameters.get("run_n4", True))
        self.n_workers = int(self.parameters.get("n_workers", min(24, max(1, (os.cpu_count() or 4) - 4))))
        self.limit = self.parameters.get("limit")

    def _is_mri(self, filename: str) -> bool:
        up = filename.upper()
        return "MPRAGE" in up and not up.endswith("_BET.NII.GZ") and not up.endswith("_MASK.NII.GZ")

    def _discover_mri_files(self) -> List[Path]:
        if self.dataset_csv and Path(self.dataset_csv).exists():
            df = pd.read_csv(self.dataset_csv, usecols=["raw_mri_file"])
            names = sorted(df["raw_mri_file"].dropna().astype(str).unique().tolist())
            files = [self.nifti_dir / fn for fn in names if (self.nifti_dir / fn).exists()]
        else:
            files = sorted(f for f in self.nifti_dir.glob("*.nii*") if self._is_mri(f.name))
        if self.limit is not None and int(self.limit) > 0:
            files = files[: int(self.limit)]
        return files

    def launch(self):
        if not self.template_path.exists():
            raise FileNotFoundError(f"MNI template not found at: {self.template_path}")

        mri_files = self._discover_mri_files()
        needs_warp = "SYN" in self.transform_type.upper()

        print("=" * 72, flush=True)
        print(f"MRI -> MNI152 ATLAS REGISTRATION (ANTsPy {self.transform_type} + N4={self.run_n4})", flush=True)
        print("=" * 72, flush=True)
        print(f"  Input brain dir : {self.nifti_dir}", flush=True)
        print(f"  Output dir      : {self.output_dir}", flush=True)
        print(f"  Template        : {self.template_path}", flush=True)
        print(f"  Total sMRIs     : {len(mri_files)} | workers={self.n_workers} | skip={self.skip_existing}", flush=True)

        tasks = []
        for mri_file in mri_files:
            clean_name = mri_file.name.replace(".nii.gz", "").replace(".nii", "")
            mask_cand = mri_file.parent / f"{clean_name}_bet.nii.gz"
            mask_str = str(mask_cand) if mask_cand.exists() else None
            out_mri = self.output_dir / f"{clean_name}_mni.nii.gz"
            out_mat = self.output_dir / f"{clean_name}_mri2atlas.mat"
            out_warp = (self.output_dir / f"{clean_name}_mri2atlas_warp.nii.gz") if needs_warp else None
            tasks.append((str(mri_file), mask_str, str(out_mri), str(out_mat), str(out_warp) if out_warp else None))

        t0 = time.time()
        count_done = 0
        count_skipped = 0
        count_failed = 0
        qc_rows: List[dict] = []
        log_every = 1 if len(tasks) <= 20 else 100

        with ProcessPoolExecutor(
            max_workers=self.n_workers,
            initializer=_init_mri_worker,
            initargs=(str(self.template_path), str(self.atlas_path)),
        ) as pool:
            futs = [
                pool.submit(
                    _register_single_mri,
                    in_s,
                    mask_s,
                    out_m,
                    out_mat,
                    out_w,
                    self.transform_type,
                    self.run_n4,
                    self.skip_existing,
                )
                for (in_s, mask_s, out_m, out_mat, out_w) in tasks
            ]
            processed = 0
            for fut in as_completed(futs):
                res = fut.result()
                processed += 1
                st = res["status"]
                if st == "done":
                    count_done += 1
                    qc_rows.append(res)
                elif st == "skipped":
                    count_skipped += 1
                else:
                    count_failed += 1
                    qc_rows.append(res)
                    print(f"  [FAIL] {res['file']}: {res['error']}", flush=True)

                if processed % log_every == 0 or processed == len(tasks):
                    elapsed = max(time.time() - t0, 1e-6)
                    rate = processed / elapsed
                    eta_min = (len(tasks) - processed) / rate / 60.0 if rate > 0 else 0.0
                    print(
                        f"  [MRI->MNI {processed:>5}/{len(tasks)}] "
                        f"done={count_done} skip={count_skipped} fail={count_failed} | "
                        f"{rate:.2f} scans/s | ETA {eta_min:.1f} min",
                        flush=True,
                    )

        qc_path = self.output_dir / "mri_registration_qc.csv"
        if qc_rows:
            fieldnames = ["file", "status", "ncc_brain", "ncc_full", "det_affine", "aal3_cov", "com_shift_mm", "error"]
            write_header = not qc_path.exists()
            with open(qc_path, "a" if not write_header else "w", newline="", encoding="utf-8") as f:
                w = csv.DictWriter(f, fieldnames=fieldnames)
                if write_header:
                    w.writeheader()
                w.writerows(qc_rows)

        print("\n[MRI Atlas Registration Summary]", flush=True)
        print(f"  Elapsed             : {(time.time() - t0) / 60.0:.2f} min", flush=True)
        print(f"  Registered          : {count_done}", flush=True)
        print(f"  Skipped (existing)  : {count_skipped}", flush=True)
        print(f"  Failed              : {count_failed}", flush=True)
        if qc_rows:
            ok_rows = [r for r in qc_rows if r["status"] == "done"]
            if ok_rows:
                mean_ncc = np.mean([r["ncc_brain"] for r in ok_rows])
                mean_full = np.mean([r["ncc_full"] for r in ok_rows])
                mean_cov = 100.0 * np.mean([r["aal3_cov"] for r in ok_rows])
                mean_com = np.mean([r["com_shift_mm"] for r in ok_rows])
                low_ncc = sum(1 for r in ok_rows if r["ncc_brain"] < 0.35)
                print(
                    f"  Mean QC             : NCC(brain)={mean_ncc:.3f} | NCC(full)={mean_full:.3f} | "
                    f"AAL3_cov={mean_cov:.1f}% | CoM={mean_com:.1f}mm | outliers(NCC<0.35)={low_ncc}",
                    flush=True,
                )
        print(f"  QC CSV              : {qc_path}", flush=True)

        if count_failed > 0:
            raise RuntimeError(f"MRIAtlasRegistrationProcessor had {count_failed} failed scans.")

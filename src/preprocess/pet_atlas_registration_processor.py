from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor, as_completed
import csv
import json
import os
from pathlib import Path
import time
from typing import Dict, List, Optional, Tuple

import ants
import nibabel as nib
import numpy as np

from src.utils import ParameterKeys


_W_MNI_ANTS = None
_W_MNI_ARR = None
_W_BRAIN_MASK = None
_W_CEREB_MASK = None
_W_HIPP_MASK = None
_W_COORDS_BRAIN = None
_W_COM_MNI = None


def _init_pet_warp_worker(template_path: str, atlas_path: Optional[str]) -> None:
    global _W_MNI_ANTS, _W_MNI_ARR, _W_BRAIN_MASK, _W_CEREB_MASK, _W_HIPP_MASK, _W_COORDS_BRAIN, _W_COM_MNI
    os.environ["ITK_GLOBAL_DEFAULT_NUMBER_OF_THREADS"] = "1"
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"

    _W_MNI_ANTS = ants.image_read(template_path)
    _W_MNI_ARR = _W_MNI_ANTS.numpy().astype(np.float32)

    if atlas_path and Path(atlas_path).exists():
        aal = nib.load(atlas_path).get_fdata().astype(np.int32)
        _W_BRAIN_MASK = aal > 0
        _W_CEREB_MASK = np.isin(aal, list(range(95, 113)))
        _W_HIPP_MASK = np.isin(aal, [41, 42])
    else:
        _W_BRAIN_MASK = _W_MNI_ARR > 0
        _W_CEREB_MASK = None
        _W_HIPP_MASK = None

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


def _load_pet_3d_ants(pet_path: Path):
    nib_img = nib.load(str(pet_path))
    if nib_img.ndim == 4:
        data = nib_img.get_fdata().astype(np.float32)
        data_3d = np.mean(data, axis=-1).astype(np.float32) if data.shape[-1] > 1 else data[..., 0]
        tmp_3d = pet_path.parent / f".tmp3d_{os.getpid()}_{pet_path.name}"
        try:
            nib.save(nib.Nifti1Image(data_3d, nib_img.affine), str(tmp_3d))
            return ants.image_read(str(tmp_3d))
        finally:
            tmp_3d.unlink(missing_ok=True)
    return ants.image_read(str(pet_path))


def _warp_single_pet(
    raw_pet_str: str,
    transform_list: List[str],
    out_pet_str: str,
    skip_existing: bool,
) -> dict:
    raw_pet = Path(raw_pet_str)
    out_pet = Path(out_pet_str)

    if skip_existing and out_pet.exists() and out_pet.stat().st_size > 4096:
        return {
            "file": out_pet.name,
            "status": "skipped",
            "pet_aal3_cov": None,
            "pet_com_shift_mm": None,
            "cereb_mean": None,
            "global_suvr": None,
            "hipp_suvr": None,
            "error": "",
        }

    try:
        moving_pet = _load_pet_3d_ants(raw_pet)
        warped = ants.apply_transforms(
            fixed=_W_MNI_ANTS,
            moving=moving_pet,
            transformlist=transform_list,
            interpolator="linear",
        )
        arr = np.maximum(warped.numpy().astype(np.float32), 0.0)
        warped_clean = warped.new_image_like(arr)
        _atomic_write_ants(warped_clean, out_pet)

        b_vals = arr[_W_BRAIN_MASK]
        aal3_cov = float((b_vals > 0.1).mean())
        com_pet = (
            np.average(_W_COORDS_BRAIN, axis=0, weights=np.maximum(b_vals, 0.0))
            if b_vals.sum() > 0
            else np.zeros(3)
        )
        com_shift = float(np.linalg.norm(com_pet - _W_COM_MNI))

        cereb_mean = None
        global_suvr = None
        hipp_suvr = None
        if _W_CEREB_MASK is not None:
            c_pos = arr[_W_CEREB_MASK]
            c_pos = c_pos[c_pos > 0]
            if c_pos.size > 0:
                cm = float(c_pos.mean())
                cereb_mean = round(cm, 4)
                if cm > 1e-6:
                    b_pos = b_vals[b_vals > 0]
                    if b_pos.size > 0:
                        global_suvr = round(float(b_pos.mean() / cm), 3)
                    h_pos = arr[_W_HIPP_MASK]
                    h_pos = h_pos[h_pos > 0]
                    if h_pos.size > 0:
                        hipp_suvr = round(float(h_pos.mean() / cm), 3)

        return {
            "file": out_pet.name,
            "status": "done",
            "pet_aal3_cov": round(aal3_cov, 4),
            "pet_com_shift_mm": round(com_shift, 2),
            "cereb_mean": cereb_mean,
            "global_suvr": global_suvr,
            "hipp_suvr": hipp_suvr,
            "error": "",
        }
    except Exception as exc:
        return {
            "file": out_pet.name,
            "status": "failed",
            "pet_aal3_cov": None,
            "pet_com_shift_mm": None,
            "cereb_mean": None,
            "global_suvr": None,
            "hipp_suvr": None,
            "error": str(exc),
        }


class PETAtlasRegistrationProcessor:
    """
    Warps raw native PET scans directly into MNI152 space in a SINGLE linear
    interpolation by composing [mri2atlas_warp (optional), mri2atlas.mat, pet2mri.mat]
    using the exact visit-matched pairing recorded by CoregistrationProcessor.
    """

    def __init__(self, parameters: dict):
        self.parameters = parameters
        self.init()

    def init(self):
        self.pet_coreg_dir = Path(
            self.parameters.get("pet_coreg_dir", self.parameters.get(ParameterKeys.IN_DIR, "data/processed/pet_coregistered"))
        )
        self.raw_nifti_dir = Path(self.parameters.get("raw_nifti_dir", "data/raw/nifti"))
        self.mri_mni_dir = Path(self.parameters.get(ParameterKeys.MAPPING, "data/processed/mri_atlas_registered"))
        self.output_dir = Path(self.parameters.get(ParameterKeys.OUT_DIR, "data/processed/pet_atlas_registered"))
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.skip_existing = bool(self.parameters.get(ParameterKeys.SKIP, True))
        self.template_path = Path(
            self.parameters.get(ParameterKeys.TEMPLATE, "data/processed/MNI152_T1_1mm.nii.gz")
        )
        self.atlas_path = Path(
            self.parameters.get("atlas", "data/processed/AAL3v1_1mm_197x233x189.nii.gz")
        )
        self.n_workers = int(self.parameters.get("n_workers", min(24, max(1, (os.cpu_count() or 4) - 4))))
        self.limit = self.parameters.get("limit")

    def _find_raw_pet(self, pet_stem: str) -> Optional[Path]:
        for ext in (".nii.gz", ".nii"):
            cand = self.raw_nifti_dir / f"{pet_stem}{ext}"
            if cand.exists():
                return cand
        return None

    def launch(self):
        if not self.template_path.exists():
            raise FileNotFoundError(f"Reference template not found at: {self.template_path}")

        pairing_json = self.pet_coreg_dir / "pet_to_mri_pairing.json"
        if not pairing_json.exists():
            raise FileNotFoundError(
                f"Pairing manifest not found at {pairing_json}. Run CoregistrationProcessor first."
            )

        pairing_map: Dict[str, str] = json.loads(pairing_json.read_text(encoding="utf-8"))
        items = sorted(pairing_map.items())
        if self.limit is not None and int(self.limit) > 0:
            items = items[: int(self.limit)]

        tasks: List[Tuple[str, List[str], str]] = []
        missing_deps = 0

        for pet_stem, mri_stem in items:
            raw_pet = self._find_raw_pet(pet_stem)
            pet2mri_mat = self.pet_coreg_dir / f"{pet_stem}_pet2mri.mat"
            mri2atlas_mat = self.mri_mni_dir / f"{mri_stem}_mri2atlas.mat"
            mri2atlas_warp = self.mri_mni_dir / f"{mri_stem}_mri2atlas_warp.nii.gz"

            if not (raw_pet and pet2mri_mat.exists() and mri2atlas_mat.exists()):
                missing_deps += 1
                continue

            tx_list: List[str] = []
            if mri2atlas_warp.exists():
                tx_list.append(str(mri2atlas_warp))
            tx_list.append(str(mri2atlas_mat))
            tx_list.append(str(pet2mri_mat))

            out_pet = self.output_dir / f"{pet_stem}_coreg_mni.nii.gz"
            tasks.append((str(raw_pet), tx_list, str(out_pet)))

        print("=" * 72, flush=True)
        print("PET -> MNI152 SINGLE-INTERPOLATION WARP (ANTsPy)", flush=True)
        print("=" * 72, flush=True)
        print(f"  Pairing manifest : {pairing_json} ({len(items)} PETs)", flush=True)
        print(f"  Ready to warp    : {len(tasks)} | missing deps={missing_deps}", flush=True)
        print(f"  Output dir       : {self.output_dir} | workers={self.n_workers}", flush=True)

        t0 = time.time()
        count_done = 0
        count_skipped = 0
        count_failed = 0
        qc_rows: List[dict] = []
        log_every = 1 if len(tasks) <= 20 else 100

        with ProcessPoolExecutor(
            max_workers=self.n_workers,
            initializer=_init_pet_warp_worker,
            initargs=(str(self.template_path), str(self.atlas_path)),
        ) as pool:
            futs = [
                pool.submit(_warp_single_pet, raw_p, tx_l, out_p, self.skip_existing)
                for (raw_p, tx_l, out_p) in tasks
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
                        f"  [PET->MNI {processed:>5}/{len(tasks)}] "
                        f"done={count_done} skip={count_skipped} fail={count_failed} | "
                        f"{rate:.2f} scans/s | ETA {eta_min:.1f} min",
                        flush=True,
                    )

        qc_path = self.output_dir / "pet_registration_qc.csv"
        if qc_rows:
            fieldnames = ["file", "status", "pet_aal3_cov", "pet_com_shift_mm", "cereb_mean", "global_suvr", "hipp_suvr", "error"]
            write_header = not qc_path.exists()
            with open(qc_path, "a" if not write_header else "w", newline="", encoding="utf-8") as f:
                w = csv.DictWriter(f, fieldnames=fieldnames)
                if write_header:
                    w.writeheader()
                w.writerows(qc_rows)

        print("\n[PET Atlas Warp Summary]", flush=True)
        print(f"  Elapsed             : {(time.time() - t0) / 60.0:.2f} min", flush=True)
        print(f"  Warped to MNI       : {count_done}", flush=True)
        print(f"  Skipped (existing)  : {count_skipped}", flush=True)
        print(f"  Missing deps        : {missing_deps}", flush=True)
        print(f"  Failed              : {count_failed}", flush=True)
        if qc_rows:
            ok_rows = [r for r in qc_rows if r["status"] == "done"]
            if ok_rows:
                mean_cov = 100.0 * np.mean([r["pet_aal3_cov"] for r in ok_rows])
                mean_com = np.mean([r["pet_com_shift_mm"] for r in ok_rows])
                suvr_vals = [r["global_suvr"] for r in ok_rows if r["global_suvr"] is not None]
                mean_suvr = float(np.mean(suvr_vals)) if suvr_vals else 0.0
                low_cov = sum(1 for r in ok_rows if r["pet_aal3_cov"] < 0.90)
                print(
                    f"  Mean QC             : AAL3_cov={mean_cov:.1f}% | CoM={mean_com:.1f}mm | "
                    f"Global_SUVR={mean_suvr:.2f} | outliers(cov<90%)={low_cov}",
                    flush=True,
                )
        print(f"  QC CSV              : {qc_path}", flush=True)

        if count_failed > 0 or missing_deps > 0:
            raise RuntimeError(
                f"PETAtlasRegistrationProcessor had failed={count_failed}, missing_deps={missing_deps}."
            )

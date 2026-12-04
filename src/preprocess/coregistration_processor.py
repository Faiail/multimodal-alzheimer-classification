from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor, as_completed
import json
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


def _init_coreg_worker() -> None:
    os.environ["ITK_GLOBAL_DEFAULT_NUMBER_OF_THREADS"] = "1"
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"


def _atomic_copy(src: Path, dst: Path) -> None:
    tmp_path = dst.parent / f".{dst.name}.tmp.{os.getpid()}"
    try:
        shutil.copyfile(src, tmp_path)
        os.replace(tmp_path, dst)
    finally:
        if tmp_path.exists():
            tmp_path.unlink(missing_ok=True)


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


def _coregister_single_pet(
    pet_path_str: str,
    mri_path_str: str,
    out_mat_str: str,
    out_img_str: Optional[str],
    skip_existing: bool,
) -> dict:
    pet_path = Path(pet_path_str)
    mri_path = Path(mri_path_str)
    out_mat = Path(out_mat_str)
    out_img = Path(out_img_str) if out_img_str else None

    if (
        skip_existing
        and out_mat.exists()
        and out_mat.stat().st_size > 64
        and (out_img is None or (out_img.exists() and out_img.stat().st_size > 4096))
    ):
        return {"file": pet_path.name, "status": "skipped", "error": ""}

    temp_files: List[str] = []
    try:
        fixed_mri = ants.image_read(str(mri_path))
        moving_pet = _load_pet_3d_ants(pet_path)

        reg = ants.registration(
            fixed=fixed_mri,
            moving=moving_pet,
            type_of_transform="Rigid",
            random_seed=42,
            verbose=False,
        )
        temp_files.extend(reg.get("fwdtransforms", []))
        temp_files.extend(reg.get("invtransforms", []))

        mat_candidates = [t for t in reg["fwdtransforms"] if t.endswith(".mat")]
        if not mat_candidates:
            raise RuntimeError(f"No rigid .mat produced for {pet_path.name}")
        _atomic_copy(Path(mat_candidates[0]), out_mat)

        if out_img is not None:
            warped = reg["warpedmovout"]
            warped_clean = warped.new_image_like(np.maximum(warped.numpy().astype(np.float32), 0.0))
            _atomic_write_ants(warped_clean, out_img)

        return {"file": pet_path.name, "status": "done", "error": ""}
    except Exception as exc:
        return {"file": pet_path.name, "status": "failed", "error": str(exc)}
    finally:
        for tf in set(temp_files):
            try:
                p = Path(tf)
                if p.exists():
                    p.unlink(missing_ok=True)
            except Exception:
                pass


class CoregistrationProcessor:
    """
    Rigidly co-registers (6-DOF Mutual Information via ANTsPy) each PET volume
    to its visit-matched skull-stripped sMRI.

    Saves <pet_stem>_pet2mri.mat and pet_to_mri_pairing.json so that
    PETAtlasRegistrationProcessor can compose [mri2atlas.mat, pet2mri.mat]
    in a single interpolation directly into MNI152 space.
    """

    def __init__(self, parameters: dict):
        self.parameters = parameters
        self.init()

    def init(self):
        self.nifti_dir = Path(self.parameters.get(ParameterKeys.IN_DIR, "data/raw/nifti"))
        self.mri_dir = Path(self.parameters.get("mri_dir", "data/processed/mri_brain"))
        self.out_dir = Path(self.parameters.get(ParameterKeys.OUT_DIR, "data/processed/pet_coregistered"))
        self.out_dir.mkdir(parents=True, exist_ok=True)
        self.skip_existing = bool(self.parameters.get(ParameterKeys.SKIP, True))
        self.dataset_csv = self.parameters.get("dataset_csv", "data/processed/multimodal_raw_dataset.csv")
        self.save_coreg_image = bool(self.parameters.get("save_coreg_image", False))
        self.n_workers = int(self.parameters.get("n_workers", min(24, max(1, (os.cpu_count() or 4) - 4))))
        self.limit = self.parameters.get("limit")

    def _get_ptid(self, filename: str) -> str:
        parts = filename.split("_")
        return f"{parts[0]}_{parts[1]}_{parts[2]}"

    def _is_mri(self, filename: str) -> bool:
        up = filename.upper()
        return "MPRAGE" in up and not up.endswith("_BET.NII.GZ") and not up.endswith("_MASK.NII.GZ")

    def _is_pet(self, filename: str) -> bool:
        up = filename.upper()
        return "PET" in up or "FDG" in up or "AV45" in up

    def _build_visit_pairs(self) -> Tuple[List[Tuple[Path, Path]], Dict[str, str]]:
        """
        Matches each unique raw PET file to its closest same-visit skull-stripped sMRI
        using dataset_csv (or falls back to PTID matching if CSV is unavailable).
        Returns (list of (pet_path, mri_path), pairing dict {pet_stem: mri_stem}).
        """
        mri_root = self.mri_dir if self.mri_dir.exists() else self.nifti_dir
        pairs: List[Tuple[Path, Path]] = []
        pairing_map: Dict[str, str] = {}

        if self.dataset_csv and Path(self.dataset_csv).exists():
            df = pd.read_csv(self.dataset_csv, low_memory=False)
            pet_df = df[df["has_pet"].astype(bool) & df["raw_pet_file"].notna() & (df["raw_pet_file"].astype(str).str.strip() != "")].copy()
            if "pet_delta_days" in pet_df.columns:
                pet_df["_abs_delta"] = pet_df["pet_delta_days"].abs().fillna(999999)
                pet_df = pet_df.sort_values(["raw_pet_file", "_abs_delta", "raw_mri_file"])
            else:
                pet_df = pet_df.sort_values(["raw_pet_file", "raw_mri_file"])

            pet_df = pet_df.drop_duplicates(subset=["raw_pet_file"], keep="first")

            for _, r in pet_df.iterrows():
                pet_fn = str(r["raw_pet_file"]).strip()
                mri_fn = str(r["raw_mri_file"]).strip()
                pet_path = self.nifti_dir / pet_fn
                mri_path = mri_root / mri_fn
                if pet_path.exists() and mri_path.exists():
                    pairs.append((pet_path, mri_path))
                    pet_stem = pet_fn.replace(".nii.gz", "").replace(".nii", "")
                    mri_stem = mri_fn.replace(".nii.gz", "").replace(".nii", "")
                    pairing_map[pet_stem] = mri_stem
        else:
            mri_by_ptid: Dict[str, Path] = {}
            for f in sorted(mri_root.glob("*.nii*")):
                if self._is_mri(f.name):
                    mri_by_ptid.setdefault(self._get_ptid(f.name), f)
            for pet_path in sorted(self.nifti_dir.glob("*.nii*")):
                if not self._is_pet(pet_path.name):
                    continue
                ptid = self._get_ptid(pet_path.name)
                if ptid in mri_by_ptid:
                    mri_path = mri_by_ptid[ptid]
                    pairs.append((pet_path, mri_path))
                    pet_stem = pet_path.name.replace(".nii.gz", "").replace(".nii", "")
                    mri_stem = mri_path.name.replace(".nii.gz", "").replace(".nii", "")
                    pairing_map[pet_stem] = mri_stem

        if self.limit is not None and int(self.limit) > 0:
            pairs = pairs[: int(self.limit)]
            keep_stems = {p.name.replace(".nii.gz", "").replace(".nii", "") for p, _ in pairs}
            pairing_map = {k: v for k, v in pairing_map.items() if k in keep_stems}

        return pairs, pairing_map

    def launch(self):
        pairs, pairing_map = self._build_visit_pairs()

        print("=" * 72, flush=True)
        print("PET -> sMRI RIGID CO-REGISTRATION (ANTsPy 6-DOF, visit-matched)", flush=True)
        print("=" * 72, flush=True)
        print(f"  Raw PET dir     : {self.nifti_dir}", flush=True)
        print(f"  Brain sMRI dir  : {self.mri_dir}", flush=True)
        print(f"  Output dir      : {self.out_dir}", flush=True)
        print(f"  Paired PETs     : {len(pairs)} | workers={self.n_workers} | save_img={self.save_coreg_image}", flush=True)

        pairing_json = self.out_dir / "pet_to_mri_pairing.json"
        pairing_json.write_text(json.dumps(pairing_map, indent=2), encoding="utf-8")

        tasks = []
        for pet_path, mri_path in pairs:
            pet_stem = pet_path.name.replace(".nii.gz", "").replace(".nii", "")
            out_mat = self.out_dir / f"{pet_stem}_pet2mri.mat"
            out_img = (self.out_dir / f"{pet_stem}_coreg.nii.gz") if self.save_coreg_image else None
            tasks.append((str(pet_path), str(mri_path), str(out_mat), str(out_img) if out_img else None))

        t0 = time.time()
        count_done = 0
        count_skipped = 0
        count_failed = 0
        log_every = 1 if len(tasks) <= 20 else 100

        with ProcessPoolExecutor(
            max_workers=self.n_workers,
            initializer=_init_coreg_worker,
        ) as pool:
            futs = [
                pool.submit(_coregister_single_pet, p_s, m_s, o_m, o_i, self.skip_existing)
                for (p_s, m_s, o_m, o_i) in tasks
            ]
            processed = 0
            for fut in as_completed(futs):
                res = fut.result()
                processed += 1
                if res["status"] == "done":
                    count_done += 1
                elif res["status"] == "skipped":
                    count_skipped += 1
                else:
                    count_failed += 1
                    print(f"  [FAIL] {res['file']}: {res['error']}", flush=True)

                if processed % log_every == 0 or processed == len(tasks):
                    elapsed = max(time.time() - t0, 1e-6)
                    rate = processed / elapsed
                    eta_min = (len(tasks) - processed) / rate / 60.0 if rate > 0 else 0.0
                    print(
                        f"  [PET->MRI {processed:>5}/{len(tasks)}] "
                        f"done={count_done} skip={count_skipped} fail={count_failed} | "
                        f"{rate:.2f} scans/s | ETA {eta_min:.1f} min",
                        flush=True,
                    )

        print("\n[PET Co-registration Summary]", flush=True)
        print(f"  Elapsed             : {(time.time() - t0) / 60.0:.2f} min", flush=True)
        print(f"  Completed           : {count_done}", flush=True)
        print(f"  Skipped (existing)  : {count_skipped}", flush=True)
        print(f"  Failed              : {count_failed}", flush=True)
        print(f"  Pairing manifest    : {pairing_json}", flush=True)

        if count_failed > 0:
            raise RuntimeError(f"CoregistrationProcessor had {count_failed} failed scans.")

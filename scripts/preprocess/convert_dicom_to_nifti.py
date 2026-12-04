#!/usr/bin/env python3
"""
Parallel, resumable DICOM -> NIfTI (.nii.gz) converter for the ADNI SOTA
(3T sMRI + AV45 PET) dataset.

Reads expected (Subject_ID, MRI_Image_ID, PET_Image_ID) from the master CSV,
indexes extracted I<ImageID> scan folders in a single fast pruned os.walk pass,
converts every unique scan with dcm2niix (with automatic SimpleITK fallback),
validates the NIfTI header with nibabel, and atomically writes the result into
a single unified raw NIfTI directory using the exact naming convention expected
by downstream preprocessing:

  sMRI: <PTID>_MPRAGE_I<MRI_Image_ID>.nii.gz
  PET:  <PTID>_PET_AV45_I<PET_Image_ID>.nii.gz
"""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import csv
from dataclasses import dataclass
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile
import time
from typing import Dict, List, Optional, Tuple

import nibabel as nib


IMAGE_DIR_RE = re.compile(r"^I(\d+)$")
IMAGE_FILE_RE = re.compile(r"(?:^|[\\/_-])I(\d+)(?:$|[\\/_.-])")


@dataclass(frozen=True)
class ScanJob:
    modality: str  # "sMRI" or "PET"
    ptid: str
    image_id: str  # numeric string, e.g. "238628"
    source_path: str  # directory of DICOMs (or existing .nii/.nii.gz file)
    target_path: str  # final .nii.gz path in out_dir


def resolve_dcm2niix(explicit_path: Optional[str]) -> str:
    if explicit_path:
        return explicit_path
    venv_bin = Path(sys.executable).parent / "dcm2niix"
    if venv_bin.exists():
        return str(venv_bin)
    found = shutil.which("dcm2niix")
    if found:
        return found
    raise FileNotFoundError(
        "dcm2niix executable not found. Install it with 'uv pip install dcm2niix'."
    )


def index_scan_sources(scan_root: Path) -> Dict[str, Path]:
    """
    Fast single-pass indexer: walks scan_root and immediately prunes recursion
    once an I<ImageID> directory is reached, avoiding stat() on >1M .dcm files.
    """
    mapping: Dict[str, Path] = {}
    if not scan_root.exists():
        return mapping

    for root, dirs, files in os.walk(scan_root):
        keep_dirs: List[str] = []
        for d in dirs:
            m = IMAGE_DIR_RE.match(d)
            if m:
                img_id = m.group(1)
                mapping[img_id] = Path(root) / d
            else:
                keep_dirs.append(d)
        # Prune matched I<id> directories so we never walk inside their DICOM files
        dirs[:] = keep_dirs

        # Also catch any loose .nii / .nii.gz files outside I<id> folders
        for fn in files:
            if fn.endswith((".nii", ".nii.gz")):
                m = IMAGE_FILE_RE.search(fn)
                if m and m.group(1) not in mapping:
                    mapping[m.group(1)] = Path(root) / fn

    return mapping


def load_unique_jobs(
    master_csv: Path,
    smri_index: Dict[str, Path],
    pet_index: Dict[str, Path],
    out_dir: Path,
    limit: Optional[int] = None,
) -> Tuple[List[ScanJob], List[Tuple[str, str, str]]]:
    """
    Builds deduplicated conversion jobs from master CSV.
    Returns (jobs, missing_sources) where missing_sources lists (modality, ptid, image_id).
    """
    smri_seen: Dict[str, str] = {}  # image_id -> ptid
    pet_seen: Dict[str, str] = {}   # image_id -> ptid

    with open(master_csv, newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            ptid = row["Subject_ID"].strip()
            mri_id = row.get("MRI_Image_ID", "").strip()
            if mri_id and mri_id not in smri_seen:
                smri_seen[mri_id] = ptid

            has_pet = row.get("Has_AV45_PET", "").strip() == "1"
            pet_id = row.get("PET_Image_ID", "").strip()
            if has_pet and pet_id and pet_id not in pet_seen:
                pet_seen[pet_id] = ptid

    jobs: List[ScanJob] = []
    missing: List[Tuple[str, str, str]] = []

    smri_items = sorted(smri_seen.items(), key=lambda kv: (kv[1], int(kv[0])))
    pet_items = sorted(pet_seen.items(), key=lambda kv: (kv[1], int(kv[0])))

    if limit is not None and limit > 0:
        smri_items = smri_items[:limit]
        pet_items = pet_items[:limit]

    for img_id, ptid in smri_items:
        src = smri_index.get(img_id)
        if src is None:
            missing.append(("sMRI", ptid, img_id))
            continue
        target = out_dir / f"{ptid}_MPRAGE_I{img_id}.nii.gz"
        jobs.append(ScanJob("sMRI", ptid, img_id, str(src), str(target)))

    for img_id, ptid in pet_items:
        src = pet_index.get(img_id)
        if src is None:
            missing.append(("PET", ptid, img_id))
            continue
        target = out_dir / f"{ptid}_PET_AV45_I{img_id}.nii.gz"
        jobs.append(ScanJob("PET", ptid, img_id, str(src), str(target)))

    return jobs, missing


def validate_nifti(path: Path) -> Tuple[bool, str, Optional[Tuple[int, ...]]]:
    try:
        if not path.exists() or path.stat().st_size < 4096:
            return False, "file missing or < 4KB", None
        img = nib.load(str(path))
        shape = tuple(int(s) for s in img.shape)
        if len(shape) not in (3, 4):
            return False, f"unexpected ndim={len(shape)} shape={shape}", shape
        if any(dim < 16 for dim in shape[:3]):
            return False, f"degenerate spatial shape={shape}", shape
        return True, "ok", shape
    except Exception as exc:
        return False, f"nibabel error: {exc}", None


def select_primary_nifti(candidates: List[Path]) -> Path:
    """
    If dcm2niix produces more than one .nii.gz in the temp folder (e.g. multi-echo
    or secondary reconstruction), prefer non-cropped/non-Eq files and pick largest.
    """
    if len(candidates) == 1:
        return candidates[0]
    preferred = [
        p for p in candidates
        if "_Crop" not in p.name and "_Eq" not in p.name and "_Tilt" not in p.name
    ]
    pool = preferred if preferred else candidates
    return max(pool, key=lambda p: p.stat().st_size)


def convert_with_simpleitk(src_dir: Path, dst_nii_gz: Path) -> Tuple[bool, str]:
    import SimpleITK as sitk

    try:
        reader = sitk.ImageSeriesReader()
        series_ids = reader.GetGDCMSeriesIDs(str(src_dir))
        if not series_ids:
            return False, "SimpleITK found no GDCM series"
        best_files: Tuple[str, ...] = ()
        for sid in series_ids:
            files = reader.GetGDCMSeriesFileNames(str(src_dir), sid)
            if len(files) > len(best_files):
                best_files = files
        if not best_files:
            return False, "SimpleITK empty file list"
        reader.SetFileNames(best_files)
        image = reader.Execute()
        sitk.WriteImage(image, str(dst_nii_gz), True)
        return True, "simpleitk"
    except Exception as exc:
        return False, f"SimpleITK error: {exc}"


def atomic_copy_to_target(src_file: Path, target_file: Path) -> None:
    tmp_target = target_file.with_suffix(target_file.suffix + f".tmp.{os.getpid()}")
    try:
        shutil.copyfile(src_file, tmp_target)
        os.replace(tmp_target, target_file)
    finally:
        if tmp_target.exists():
            tmp_target.unlink(missing_ok=True)


def convert_one_job(
    job: ScanJob,
    dcm2niix_bin: str,
    skip_existing: bool,
) -> dict:
    target = Path(job.target_path)
    src = Path(job.source_path)

    if skip_existing and target.exists():
        ok, msg, shape = validate_nifti(target)
        if ok:
            return {
                "modality": job.modality,
                "ptid": job.ptid,
                "image_id": job.image_id,
                "status": "skipped",
                "method": "existing",
                "shape": shape,
                "target": target.name,
                "note": "",
            }
        # Remove corrupted partial file and reconvert
        target.unlink(missing_ok=True)

    # Edge case: source is already a NIfTI file
    if src.is_file():
        with tempfile.TemporaryDirectory(prefix=f"nii_I{job.image_id}_") as tmpdir:
            out_tmp = Path(tmpdir) / "out.nii.gz"
            if src.name.endswith(".nii.gz"):
                shutil.copyfile(src, out_tmp)
            else:
                img = nib.load(str(src))
                nib.save(img, str(out_tmp))
            ok, msg, shape = validate_nifti(out_tmp)
            if not ok:
                return {
                    "modality": job.modality,
                    "ptid": job.ptid,
                    "image_id": job.image_id,
                    "status": "failed",
                    "method": "copy_nifti",
                    "shape": shape,
                    "target": target.name,
                    "note": msg,
                }
            atomic_copy_to_target(out_tmp, target)
            return {
                "modality": job.modality,
                "ptid": job.ptid,
                "image_id": job.image_id,
                "status": "converted",
                "method": "copy_nifti",
                "shape": shape,
                "target": target.name,
                "note": "",
            }

    # Standard case: DICOM directory -> dcm2niix in fast /tmp -> atomic move to BarraCuda
    with tempfile.TemporaryDirectory(prefix=f"dcm_I{job.image_id}_") as tmpdir:
        tmp_path = Path(tmpdir)
        cmd = [
            dcm2niix_bin,
            "-z", "y",
            "-b", "n",
            "-x", "n",
            "-m", "2",
            "-v", "0",
            "-f", "out",
            "-o", str(tmp_path),
            str(src),
        ]
        proc = subprocess.run(
            cmd,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            timeout=300,
        )
        candidates = sorted(tmp_path.glob("*.nii.gz"))
        method = "dcm2niix"
        note = ""

        # Retry with forced merge (-m y) if nothing produced or >1 slice-split files
        if not candidates:
            cmd_retry = [
                dcm2niix_bin,
                "-z", "y",
                "-b", "n",
                "-x", "n",
                "-m", "y",
                "-v", "0",
                "-f", "out",
                "-o", str(tmp_path),
                str(src),
            ]
            proc = subprocess.run(
                cmd_retry,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
                timeout=300,
            )
            candidates = sorted(tmp_path.glob("*.nii.gz"))
            if candidates:
                method = "dcm2niix_merge"

        chosen: Optional[Path] = None
        if candidates:
            if len(candidates) > 1:
                note = f"multi_output={len(candidates)}"
            chosen = select_primary_nifti(candidates)
            ok, vmsg, shape = validate_nifti(chosen)
            if not ok:
                chosen = None
                note = f"dcm2niix invalid ({vmsg}); trying SimpleITK"

        # Fallback to SimpleITK if dcm2niix failed or yielded invalid output
        if chosen is None:
            sitk_out = tmp_path / "sitk_out.nii.gz"
            s_ok, s_msg = convert_with_simpleitk(src, sitk_out)
            if s_ok:
                ok, vmsg, shape = validate_nifti(sitk_out)
                if ok:
                    chosen = sitk_out
                    method = "simpleitk_fallback"
                else:
                    note = f"dcm2niix rc={proc.returncode}; SimpleITK invalid: {vmsg}"
            else:
                stderr_snip = (proc.stderr or proc.stdout or "").strip().splitlines()
                err_tail = stderr_snip[-1] if stderr_snip else f"rc={proc.returncode}"
                note = f"dcm2niix failed ({err_tail}); {s_msg}"

        if chosen is None:
            return {
                "modality": job.modality,
                "ptid": job.ptid,
                "image_id": job.image_id,
                "status": "failed",
                "method": method,
                "shape": None,
                "target": target.name,
                "note": note,
            }

        atomic_copy_to_target(chosen, target)
        ok, vmsg, shape = validate_nifti(target)
        return {
            "modality": job.modality,
            "ptid": job.ptid,
            "image_id": job.image_id,
            "status": "converted" if ok else "failed",
            "method": method,
            "shape": shape,
            "target": target.name,
            "note": note if ok else f"post-copy verify failed: {vmsg}",
        }


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(
        description="Convert ADNI 3T sMRI and AV45 PET DICOMs into unified data/raw/nifti/."
    )
    ap.add_argument(
        "--master",
        type=Path,
        default=Path("/media/BarraCuda/raffaele/multimodal-alzheimer-classification/data/adni/adni_3t_smri_av45_SOTA_master.csv"),
    )
    ap.add_argument(
        "--smri-dir",
        type=Path,
        default=Path("/media/BarraCuda/raffaele/multimodal-alzheimer-classification/data/adni/sMRI_3T/extracted"),
    )
    ap.add_argument(
        "--pet-dir",
        type=Path,
        default=Path("/media/BarraCuda/raffaele/multimodal-alzheimer-classification/data/adni/PET_AV45/extracted"),
    )
    ap.add_argument(
        "--out-dir",
        type=Path,
        default=Path("/media/BarraCuda/raffaele/multimodal-alzheimer-classification/data/raw/nifti"),
    )
    ap.add_argument(
        "--report-dir",
        type=Path,
        default=Path("/media/BarraCuda/raffaele/multimodal-alzheimer-classification/data/adni/logs"),
    )
    ap.add_argument("--workers", type=int, default=4, help="Parallel worker processes (4 recommended for HDD).")
    ap.add_argument("--limit", type=int, default=None, help="Convert at most N sMRI and N PET scans (smoke test).")
    ap.add_argument("--no-skip", action="store_true", help="Reconvert even if valid output .nii.gz already exists.")
    ap.add_argument("--dcm2niix", type=str, default=None, help="Explicit path to dcm2niix binary.")
    return ap.parse_args()


def main() -> int:
    args = parse_args()
    t0 = time.time()

    dcm2niix_bin = resolve_dcm2niix(args.dcm2niix)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    args.report_dir.mkdir(parents=True, exist_ok=True)
    skip_existing = not args.no_skip

    print("=" * 72, flush=True)
    print("ADNI DICOM -> NIfTI CONVERTER (3T sMRI + AV45 PET)", flush=True)
    print("=" * 72, flush=True)
    print(f"  dcm2niix   : {dcm2niix_bin}", flush=True)
    print(f"  Master CSV : {args.master}", flush=True)
    print(f"  sMRI dir   : {args.smri_dir}", flush=True)
    print(f"  PET dir    : {args.pet_dir}", flush=True)
    print(f"  Output dir : {args.out_dir}", flush=True)
    print(f"  Workers    : {args.workers} | skip_existing={skip_existing} | limit={args.limit}", flush=True)

    t_idx = time.time()
    print("\n[1/3] Indexing extracted scan folders (pruned os.walk)...", flush=True)
    smri_index = index_scan_sources(args.smri_dir)
    pet_index = index_scan_sources(args.pet_dir)
    print(
        f"  Indexed {len(smri_index)} sMRI folders and {len(pet_index)} PET folders "
        f"in {time.time() - t_idx:.1f}s.",
        flush=True,
    )

    jobs, missing = load_unique_jobs(
        args.master, smri_index, pet_index, args.out_dir, limit=args.limit
    )
    n_smri = sum(1 for j in jobs if j.modality == "sMRI")
    n_pet = sum(1 for j in jobs if j.modality == "PET")
    print(
        f"[2/3] Planned {len(jobs)} unique conversions (sMRI={n_smri}, PET={n_pet}); "
        f"missing source folders={len(missing)}.",
        flush=True,
    )
    if missing:
        print(f"  WARNING: Missing sources (first 10): {missing[:10]}", flush=True)

    print(f"\n[3/3] Converting with {args.workers} worker(s)...", flush=True)
    counts = {
        "converted": 0,
        "skipped": 0,
        "failed": 0,
        "dcm2niix": 0,
        "dcm2niix_merge": 0,
        "simpleitk_fallback": 0,
        "copy_nifti": 0,
        "multi_output": 0,
    }
    modality_counts = {
        "sMRI": {"converted": 0, "skipped": 0, "failed": 0},
        "PET": {"converted": 0, "skipped": 0, "failed": 0},
    }
    failures: List[dict] = []
    sample_shapes: Dict[str, List[dict]] = {"sMRI": [], "PET": []}

    done = 0
    total = len(jobs)
    t_conv = time.time()
    log_every = 1 if total <= 20 else 100

    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        future_map = {
            pool.submit(convert_one_job, job, dcm2niix_bin, skip_existing): job
            for job in jobs
        }
        for fut in as_completed(future_map):
            job = future_map[fut]
            try:
                res = fut.result()
            except Exception as exc:
                res = {
                    "modality": job.modality,
                    "ptid": job.ptid,
                    "image_id": job.image_id,
                    "status": "failed",
                    "method": "exception",
                    "shape": None,
                    "target": Path(job.target_path).name,
                    "note": str(exc),
                }

            done += 1
            status = res["status"]
            method = res["method"]
            mod = res["modality"]

            counts[status] = counts.get(status, 0) + 1
            modality_counts[mod][status] = modality_counts[mod].get(status, 0) + 1
            if method in counts:
                counts[method] += 1
            if "multi_output=" in res.get("note", ""):
                counts["multi_output"] += 1

            if status == "failed":
                failures.append(res)
                print(
                    f"  [FAIL] {mod} {res['ptid']} I{res['image_id']}: {res['note']}",
                    flush=True,
                )
            elif len(sample_shapes[mod]) < 5:
                sample_shapes[mod].append({"file": res["target"], "shape": res["shape"], "method": method})

            if done % log_every == 0 or done == total:
                elapsed = max(time.time() - t_conv, 1e-6)
                rate = done / elapsed
                eta_min = (total - done) / rate / 60.0 if rate > 0 else 0.0
                print(
                    f"  [{done:>5}/{total}] "
                    f"conv={counts['converted']} skip={counts['skipped']} fail={counts['failed']} "
                    f"sitk_fb={counts['simpleitk_fallback']} | "
                    f"{rate:.2f} scans/s | ETA {eta_min:.1f} min",
                    flush=True,
                )

    elapsed_total = time.time() - t0
    report = {
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
        "elapsed_seconds": round(elapsed_total, 2),
        "out_dir": str(args.out_dir),
        "planned_total": total,
        "missing_sources": len(missing),
        "counts": counts,
        "modality_counts": modality_counts,
        "sample_shapes": sample_shapes,
        "failures": failures,
    }

    report_path = args.report_dir / "nifti_conversion_report.json"
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")

    fail_csv = args.report_dir / "nifti_conversion_failures.csv"
    with open(fail_csv, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(
            f, fieldnames=["modality", "ptid", "image_id", "target", "method", "note"]
        )
        writer.writeheader()
        for row in failures:
            writer.writerow({k: row.get(k, "") for k in writer.fieldnames})

    print("\n" + "=" * 72, flush=True)
    print("CONVERSION SUMMARY", flush=True)
    print("=" * 72, flush=True)
    print(f"  Elapsed           : {elapsed_total / 60.0:.2f} min", flush=True)
    print(f"  sMRI              : {modality_counts['sMRI']}", flush=True)
    print(f"  PET (AV45)        : {modality_counts['PET']}", flush=True)
    print(f"  SimpleITK fallback: {counts['simpleitk_fallback']}", flush=True)
    print(f"  Multi-output picks: {counts['multi_output']}", flush=True)
    print(f"  Missing sources   : {len(missing)}", flush=True)
    print(f"  Report saved to   : {report_path}", flush=True)

    return 1 if (failures or missing) else 0


if __name__ == "__main__":
    raise SystemExit(main())

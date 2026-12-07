#!/usr/bin/env python3
"""
Multi-GPU, batch-resumable HD-BET skull-stripping orchestrator for ADNI 3T sMRIs.

Each GPU worker runs in its own isolated output shard directory on the same
filesystem (avoiding nnU-Net's shared dataset.json race condition) and processes
scans in resumable batches (default: 200 scans/batch per GPU). Completed
(brain.nii.gz, *_bet.nii.gz) pairs are atomically renamed into out_dir after
each batch so interrupted runs never lose more than a few minutes of work.
"""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import gzip
import os
from pathlib import Path
import shutil
import struct
import subprocess
import sys
import tempfile
import threading
import time
from typing import List, Tuple

import nibabel as nib
import numpy as np
import pandas as pd


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="Multi-GPU HD-BET skull-stripping for ADNI sMRIs.")
    ap.add_argument(
        "--dataset-csv",
        type=Path,
        default=Path("data/processed/multimodal_raw_dataset.csv"),
    )
    ap.add_argument(
        "--raw-dir",
        type=Path,
        default=Path("data/raw/nifti"),
    )
    ap.add_argument(
        "--out-dir",
        type=Path,
        default=Path("data/processed/mri_brain"),
    )
    ap.add_argument(
        "--log-dir",
        type=Path,
        default=Path("/media/BarraCuda/raffaele/multimodal-alzheimer-classification/data/adni/logs"),
    )
    ap.add_argument(
        "--gpus",
        type=str,
        default="0,1,2",
        help="Comma-separated CUDA device IDs to use in parallel.",
    )
    ap.add_argument(
        "--batch-size",
        type=int,
        default=200,
        help="Number of scans per hd-bet batch per GPU (for frequent atomic checkpoints).",
    )
    ap.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Optional cap on total sMRIs to process (smoke test).",
    )
    return ap.parse_args()


def is_done(out_dir: Path, filename: str) -> bool:
    brain_path = out_dir / filename
    mask_path = out_dir / filename.replace(".nii.gz", "_bet.nii.gz")
    return (
        brain_path.exists()
        and mask_path.exists()
        and brain_path.stat().st_size > 4096
        and mask_path.stat().st_size > 1024
    )


def load_target_mris(dataset_csv: Path, raw_dir: Path, limit: int | None) -> List[str]:
    if dataset_csv.exists():
        df = pd.read_csv(dataset_csv, usecols=["raw_mri_file"])
        files = sorted(df["raw_mri_file"].dropna().astype(str).unique().tolist())
    else:
        files = sorted(p.name for p in raw_dir.glob("*_MPRAGE_*.nii.gz"))
    if limit is not None and limit > 0:
        files = files[:limit]
    return files


def _nifti_ndim(path: Path) -> int:
    """Fast 348-byte NIfTI-1 header read to check ndim without loading pixel data."""
    try:
        with gzip.open(path, "rb") as f:
            hdr = f.read(56)
        if len(hdr) >= 56:
            dim0 = struct.unpack("<h", hdr[40:42])[0]
            if 1 <= dim0 <= 7:
                return int(dim0)
            dim0_be = struct.unpack(">h", hdr[40:42])[0]
            if 1 <= dim0_be <= 7:
                return int(dim0_be)
    except Exception:
        pass
    return len(nib.load(str(path)).shape)


def _stage_input_3d(src: Path, dst: Path) -> None:
    """Symlinks 3D NIfTI directly; converts any 4D sMRI to 3D (frame 0) for hd-bet."""
    if _nifti_ndim(src) == 3:
        os.symlink(src, dst)
        return
    img = nib.load(str(src))
    data = np.asanyarray(img.dataobj)
    if data.ndim == 4:
        data_3d = np.asarray(data[..., 0], dtype=np.float32)
        print(f"  [4D->3D] {src.name}: shape={img.shape} -> {data_3d.shape} (frame 0)", flush=True)
        nib.save(nib.Nifti1Image(data_3d, img.affine), str(dst))
    else:
        os.symlink(src, dst)


def run_gpu_worker(
    gid: str,
    shard_files: List[str],
    hd_bet_bin: Path,
    raw_dir: Path,
    out_dir: Path,
    log_dir: Path,
    batch_size: int,
    progress_state: dict,
    lock: threading.Lock,
) -> Tuple[str, int]:
    shard_out = out_dir / f".shard_gpu{gid}"
    log_path = log_dir / f"hdbet_gpu{gid}.log"

    env = os.environ.copy()
    env["CUDA_VISIBLE_DEVICES"] = gid
    env["OMP_NUM_THREADS"] = "4"
    env["OPENBLAS_NUM_THREADS"] = "4"
    env["MKL_NUM_THREADS"] = "4"
    env["ITK_GLOBAL_DEFAULT_NUMBER_OF_THREADS"] = "4"

    batches = [
        shard_files[i : i + batch_size]
        for i in range(0, len(shard_files), batch_size)
    ]

    with open(log_path, "w", encoding="utf-8") as lf:
        for b_idx, batch in enumerate(batches, start=1):
            shutil.rmtree(shard_out, ignore_errors=True)
            shard_out.mkdir(parents=True, exist_ok=True)
            tmp_in = Path(tempfile.mkdtemp(prefix=f"hdbet_gpu{gid}_b{b_idx}_"))
            try:
                for fn in batch:
                    src = raw_dir / fn
                    if not src.exists():
                        raise FileNotFoundError(f"Missing raw sMRI: {src}")
                    _stage_input_3d(src, tmp_in / fn)

                lf.write(f"\n=== [GPU {gid}] Batch {b_idx}/{len(batches)} ({len(batch)} scans) ===\n")
                lf.flush()

                cmd = [
                    str(hd_bet_bin),
                    "-i", str(tmp_in),
                    "-o", str(shard_out),
                    "-device", "cuda",
                    "--disable_tta",
                    "--save_bet_mask",
                ]
                proc = subprocess.run(cmd, stdout=lf, stderr=subprocess.STDOUT, env=env)
                if proc.returncode != 0:
                    print(
                        f"  [ERROR] GPU {gid} failed on batch {b_idx}/{len(batches)} (rc={proc.returncode}). "
                        f"Check {log_path}",
                        flush=True,
                    )
                    return gid, proc.returncode

                moved = 0
                for fn in batch:
                    mask_fn = fn.replace(".nii.gz", "_bet.nii.gz")
                    b_src = shard_out / fn
                    m_src = shard_out / mask_fn
                    if b_src.exists() and m_src.exists() and b_src.stat().st_size > 4096:
                        os.replace(b_src, out_dir / fn)
                        os.replace(m_src, out_dir / mask_fn)
                        moved += 1

                with lock:
                    progress_state["done"] += moved
                    done_now = progress_state["done"]
                    total_pending = progress_state["pending"]
                    already = progress_state["already"]
                    total_all = progress_state["total"]
                    elapsed = max(time.time() - progress_state["t_start"], 1e-6)
                    rate = done_now / elapsed
                    eta_min = (total_pending - done_now) / rate / 60.0 if rate > 0 else 0.0
                    print(
                        f"  [HD-BET GPU {gid} b{b_idx}/{len(batches)}] "
                        f"{already + done_now:>5}/{total_all} (+{done_now}/{total_pending}) | "
                        f"{rate:.2f} scans/s | ETA {eta_min:.1f} min",
                        flush=True,
                    )
            finally:
                shutil.rmtree(tmp_in, ignore_errors=True)
                shutil.rmtree(shard_out, ignore_errors=True)

    return gid, 0


def main() -> int:
    args = parse_args()
    t0 = time.time()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    args.log_dir.mkdir(parents=True, exist_ok=True)

    hd_bet_bin = Path(sys.executable).parent / "hd-bet"
    if not hd_bet_bin.exists():
        found = shutil.which("hd-bet")
        if not found:
            raise FileNotFoundError("hd-bet binary not found in venv or PATH.")
        hd_bet_bin = Path(found)

    raw_resolved = args.raw_dir.resolve()
    out_resolved = args.out_dir.resolve()

    all_mris = load_target_mris(args.dataset_csv, raw_resolved, args.limit)
    pending = [fn for fn in all_mris if not is_done(out_resolved, fn)]
    already_done = len(all_mris) - len(pending)

    gpu_ids = [g.strip() for g in args.gpus.split(",") if g.strip()]
    if not gpu_ids:
        raise ValueError("At least one GPU ID must be specified.")

    print("=" * 72, flush=True)
    print("MULTI-GPU HD-BET SKULL-STRIPPING (isolated shard dirs + batch checkpoints)", flush=True)
    print("=" * 72, flush=True)
    print(f"  hd-bet binary : {hd_bet_bin}", flush=True)
    print(f"  Raw NIfTI dir : {raw_resolved}", flush=True)
    print(f"  Output dir    : {out_resolved}", flush=True)
    print(f"  Total sMRIs   : {len(all_mris)} (already done={already_done}, pending={len(pending)})", flush=True)
    print(f"  GPUs          : {gpu_ids} | batch_size={args.batch_size}", flush=True)

    if not pending:
        print("All sMRI scans are already skull-stripped. Nothing to do!", flush=True)
        return 0

    active_gpus = gpu_ids[: min(len(gpu_ids), len(pending))]
    shards: List[List[str]] = [[] for _ in active_gpus]
    for idx, fn in enumerate(pending):
        shards[idx % len(active_gpus)].append(fn)

    for gid, sf in zip(active_gpus, shards):
        print(f"  [GPU {gid}] Assigned {len(sf)} scans", flush=True)

    progress_state = {
        "done": 0,
        "pending": len(pending),
        "already": already_done,
        "total": len(all_mris),
        "t_start": time.time(),
    }
    lock = threading.Lock()

    rc_any = 0
    with ThreadPoolExecutor(max_workers=len(active_gpus)) as pool:
        futs = [
            pool.submit(
                run_gpu_worker,
                gid,
                sf,
                hd_bet_bin,
                raw_resolved,
                out_resolved,
                args.log_dir,
                args.batch_size,
                progress_state,
                lock,
            )
            for gid, sf in zip(active_gpus, shards)
        ]
        for fut in futs:
            gid, rc = fut.result()
            if rc != 0:
                rc_any = rc

    final_missing = [fn for fn in all_mris if not is_done(out_resolved, fn)]
    print("\n" + "=" * 72, flush=True)
    print("HD-BET SUMMARY", flush=True)
    print("=" * 72, flush=True)
    print(f"  Elapsed        : {(time.time() - t0) / 60.0:.2f} min", flush=True)
    print(f"  Completed      : {len(all_mris) - len(final_missing)} / {len(all_mris)}", flush=True)
    print(f"  Missing/Failed : {len(final_missing)}", flush=True)
    if final_missing:
        print(f"  Missing sample : {final_missing[:10]}", flush=True)
        return 1
    return rc_any


if __name__ == "__main__":
    raise SystemExit(main())

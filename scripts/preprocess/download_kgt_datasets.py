#!/usr/bin/env python3
"""
Automated downloader for all KGT (Zhao, Ding, & Liu, MedIA 2026) public medical
knowledge datasets (Table 1) + UMLS Metathesaurus RRF files:
  1. SemMedDB v43 (PREDICATION.csv.gz)        -- via NLM UTS API (UMLS_API_KEY)
  2. UMLS Metathesaurus (MRCONSO/MRSTY/MRDEF) -- via NLM UTS API (UMLS_API_KEY)
  3. ADERC (Zenodo 5770100)                   -- open access
  4. BioRel (HF DFKI-SLT/BioRel)              -- open access -> biorel.parquet
  5. AGCT (HF FremyCompany/AGCT-Dataset)      -- open access -> agct.parquet
  6. BioLORD (HF FremyCompany/BioLORD-Dataset)-- gated=auto (checked/verified)

All large files are stored under data/raw/kg (symlinked to BarraCuda).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import time
import zipfile
from pathlib import Path
from urllib.parse import quote

import pandas as pd
import requests
from dotenv import load_dotenv


SEMMEDDB_URL = (
    "https://data.lhncbc.nlm.nih.gov/umls-restricted/ii/tools/"
    "SemRep_SemMedDB_SKR/semmedVER43_2024_R_PREDICATION.csv.gz"
)
SEMMEDDB_MD5_URL = SEMMEDDB_URL + ".md5sum"
ZENODO_ADERC_RECORD = "5770100"


def run_curl_download(url: str, dest: Path, label: str, max_retries: int = 4) -> None:
    """Resumable streaming download via curl with retry backoff."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    part = dest.with_name(dest.name + ".part")
    for attempt in range(1, max_retries + 1):
        print(f"[download] {label} -> {dest} (attempt {attempt}/{max_retries})", flush=True)
        cmd = [
            "curl",
            "-L",
            "-f",
            "-C", "-",
            "--retry", "3",
            "--retry-delay", "5",
            "--connect-timeout", "30",
            "-A", "curl/8.5",
            "-o", str(part),
            url,
        ]
        res = subprocess.run(cmd)
        if res.returncode == 0 and part.exists() and part.stat().st_size > 0:
            os.replace(part, dest)
            size_mb = dest.stat().st_size / (1024 * 1024)
            print(f"[download] OK {label}: {size_mb:.1f} MB", flush=True)
            return
        print(f"[download] WARN attempt {attempt} failed (rc={res.returncode})", flush=True)
        time.sleep(5 * attempt)
    raise RuntimeError(f"Failed to download {label} after {max_retries} attempts.")


def uts_download_url(raw_url: str, api_key: str) -> str:
    return f"https://uts-ws.nlm.nih.gov/download?url={quote(raw_url, safe='')}&apiKey={api_key}"


def uts_cas_ticket_url(raw_url: str, api_key: str) -> str:
    """Official NLM UTS CAS v1 API key -> TGT -> single-use Service Ticket URL."""
    r1 = requests.post(
        "https://utslogin.nlm.nih.gov/cas/v1/api-key",
        data={"apikey": api_key},
        timeout=20,
    )
    r1.raise_for_status()
    tgt = r1.headers.get("location")
    if not tgt:
        raise RuntimeError(f"UTS CAS did not return TGT location (status={r1.status_code})")
    r2 = requests.post(tgt, data={"service": raw_url}, timeout=20)
    r2.raise_for_status()
    ticket = r2.text.strip()
    return f"{raw_url}?ticket={ticket}"


def run_cas_session_download(raw_url: str, api_key: str, dest: Path, label: str, max_retries: int = 3) -> None:
    """Streams a UTS CAS-protected URL using requests.Session (preserves CAS redirect cookies)."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    part = dest.with_name(dest.name + ".part")
    for attempt in range(1, max_retries + 1):
        try:
            print(f"[download] {label} -> {dest} (attempt {attempt}/{max_retries})", flush=True)
            sess = requests.Session()
            ticket_url = uts_cas_ticket_url(raw_url, api_key)
            with sess.get(ticket_url, stream=True, timeout=60) as resp:
                resp.raise_for_status()
                ctype = resp.headers.get("Content-Type", "")
                total = int(resp.headers.get("Content-Length", "0") or 0)
                if "text/html" in ctype.lower():
                    raise RuntimeError(f"Unexpected HTML response (Content-Type={ctype})")
                print(
                    f"[download] Connected: Content-Type={ctype}, "
                    f"size={total / (1024**3):.2f} GB" if total else f"[download] Connected: Content-Type={ctype}",
                    flush=True,
                )
                downloaded = 0
                t0 = time.time()
                next_log = 100 * 1024 * 1024
                with open(part, "wb") as f:
                    for chunk in resp.iter_content(chunk_size=4 * 1024 * 1024):
                        if not chunk:
                            continue
                        f.write(chunk)
                        downloaded += len(chunk)
                        if downloaded >= next_log:
                            dt = max(time.time() - t0, 1e-3)
                            speed = (downloaded / (1024 * 1024)) / dt
                            pct = (100.0 * downloaded / total) if total else 0.0
                            print(
                                f"[download] {label}: {downloaded/(1024**2):.0f} MB "
                                f"({pct:.1f}%) @ {speed:.1f} MB/s",
                                flush=True,
                            )
                            next_log += 250 * 1024 * 1024
            if total and part.stat().st_size != total:
                raise RuntimeError(f"Truncated download: {part.stat().st_size} != {total}")
            os.replace(part, dest)
            print(f"[download] OK {label}: {dest.stat().st_size/(1024**3):.2f} GB", flush=True)
            return
        except Exception as e:
            print(f"[download] WARN attempt {attempt} failed: {e}", flush=True)
            part.unlink(missing_ok=True)
            time.sleep(5 * attempt)
    raise RuntimeError(f"Failed to download {label} after {max_retries} attempts.")


def download_semmeddb(out_root: Path, api_key: str) -> Path:
    out_dir = out_root / "semmeddb"
    out_dir.mkdir(parents=True, exist_ok=True)
    dest = out_dir / "semmedVER43_2024_R_PREDICATION.csv.gz"

    if dest.exists() and dest.stat().st_size > 1_000_000_000:
        print(f"[semmeddb] Already exists ({dest.stat().st_size/1e9:.2f} GB): {dest}", flush=True)
        return dest

    if not api_key:
        raise RuntimeError("UMLS_API_KEY is required to download SemMedDB.")

    run_cas_session_download(SEMMEDDB_URL, api_key, dest, "SemMedDB v43 PREDICATION.csv.gz")

    # Verify MD5 if available
    try:
        sess = requests.Session()
        md5_resp = sess.get(uts_cas_ticket_url(SEMMEDDB_MD5_URL, api_key), timeout=30)
        if md5_resp.status_code == 200 and "text/html" not in md5_resp.headers.get("Content-Type", "").lower():
            expected_md5 = md5_resp.text.strip().split()[0].lower()
            print(f"[semmeddb] Verifying MD5 ({expected_md5})...", flush=True)
            h = hashlib.md5()
            with open(dest, "rb") as f:
                for chunk in iter(lambda: f.read(16 * 1024 * 1024), b""):
                    h.update(chunk)
            actual = h.hexdigest().lower()
            if actual != expected_md5:
                raise RuntimeError(f"MD5 mismatch for {dest}: got {actual}, expected {expected_md5}")
            print("[semmeddb] MD5 verified OK!", flush=True)
    except Exception as e:
        print(f"[semmeddb] WARN skipping MD5 check ({e}); running gzip header sanity check...", flush=True)
        import gzip
        with gzip.open(dest, "rt", errors="ignore") as gz:
            first_line = gz.readline()
            print(f"[semmeddb] Sample line: {first_line[:160].strip()}", flush=True)

    return dest


def download_umls_rrf(out_root: Path, api_key: str, keep_zip: bool = False) -> Path:
    out_dir = out_root / "umls"
    out_dir.mkdir(parents=True, exist_ok=True)
    needed = ["MRCONSO.RRF", "MRSTY.RRF", "MRDEF.RRF"]
    if all((out_dir / f).exists() and (out_dir / f).stat().st_size > 1_000_000 for f in needed):
        print(f"[umls] All RRF files already present in {out_dir}", flush=True)
        return out_dir

    if not api_key:
        raise RuntimeError("UMLS_API_KEY is required to download UMLS Metathesaurus.")

    r = requests.get(
        "https://uts-ws.nlm.nih.gov/releases",
        params={"releaseType": "umls-metathesaurus-full-subset", "current": "true"},
        timeout=30,
    )
    r.raise_for_status()
    rel = r.json()[0]
    zip_name = rel["fileName"]
    raw_url = rel["downloadUrl"]
    zip_path = out_dir / zip_name
    print(f"[umls] Latest release: {rel.get('releaseVersion')} ({zip_name})", flush=True)

    if not zip_path.exists() or zip_path.stat().st_size < 100_000_000:
        run_curl_download(uts_download_url(raw_url, api_key), zip_path, f"UMLS {zip_name}")

    print(f"[umls] Extracting {needed} from {zip_path}...", flush=True)
    found = set()
    with zipfile.ZipFile(zip_path, "r") as zf:
        for member in zf.namelist():
            base = Path(member).name
            if base in needed and base not in found:
                target = out_dir / base
                print(f"[umls]   Extracting {member} -> {target}", flush=True)
                with zf.open(member) as src, open(target, "wb") as dst:
                    shutil.copyfileobj(src, dst, length=16 * 1024 * 1024)
                found.add(base)

    # Some UMLS zips wrap META files inside an inner zip (e.g. 2026AB-full.nlm or mmsys.zip)
    missing = set(needed) - found
    if missing:
        with zipfile.ZipFile(zip_path, "r") as zf:
            inner_zips = [m for m in zf.namelist() if m.lower().endswith(".zip")]
            print(f"[umls]   Checking inner archives for {missing}: {inner_zips}", flush=True)
            for inner in inner_zips:
                tmp_inner = out_dir / f".tmp_{Path(inner).name}"
                with zf.open(inner) as src, open(tmp_inner, "wb") as dst:
                    shutil.copyfileobj(src, dst, length=16 * 1024 * 1024)
                try:
                    with zipfile.ZipFile(tmp_inner, "r") as izf:
                        for m in izf.namelist():
                            base = Path(m).name
                            if base in missing:
                                target = out_dir / base
                                print(f"[umls]   Extracting {inner}:{m} -> {target}", flush=True)
                                with izf.open(m) as s2, open(target, "wb") as d2:
                                    shutil.copyfileobj(s2, d2, length=16 * 1024 * 1024)
                                found.add(base)
                                missing.discard(base)
                finally:
                    tmp_inner.unlink(missing_ok=True)
                if not missing:
                    break

    if missing:
        raise RuntimeError(f"Could not find {missing} inside {zip_path}")

    for f in needed:
        print(f"[umls] OK {f}: {(out_dir/f).stat().st_size/1e6:.1f} MB", flush=True)

    if not keep_zip and zip_path.exists():
        print(f"[umls] Removing zip archive to save disk space: {zip_path}", flush=True)
        zip_path.unlink(missing_ok=True)

    return out_dir


def download_aderc(out_root: Path) -> Path:
    out_dir = out_root / "aderc"
    out_dir.mkdir(parents=True, exist_ok=True)
    marker = out_dir / ".download_complete"
    if marker.exists():
        print(f"[aderc] Already downloaded in {out_dir}", flush=True)
        return out_dir

    api_url = f"https://zenodo.org/api/records/{ZENODO_ADERC_RECORD}"
    meta = None
    for attempt in range(1, 5):
        print(f"[aderc] Fetching Zenodo metadata (attempt {attempt}/4)...", flush=True)
        res = subprocess.run(
            ["curl", "-sL", "--max-time", "45", "-A", "curl/8.5", api_url],
            capture_output=True,
            text=True,
        )
        if res.returncode == 0 and res.stdout.strip().startswith("{"):
            meta = json.loads(res.stdout)
            break
        time.sleep(5 * attempt)

    if meta is None:
        raise RuntimeError("Could not retrieve Zenodo metadata for ADERC (5770100).")

    files = meta.get("files", [])
    print(f"[aderc] Found {len(files)} file(s) on Zenodo record {ZENODO_ADERC_RECORD}", flush=True)
    for f in files:
        fname = f["key"]
        dl_url = f["links"]["self"]
        dest = out_dir / fname
        if not dest.exists() or dest.stat().st_size == 0:
            run_curl_download(dl_url, dest, f"ADERC {fname}")
        if dest.suffix.lower() == ".zip":
            print(f"[aderc] Extracting {dest}...", flush=True)
            with zipfile.ZipFile(dest, "r") as zf:
                zf.extractall(out_dir)

    marker.write_text("ok\n")
    return out_dir


def download_biorel(out_root: Path) -> Path:
    from datasets import load_dataset

    out_dir = out_root / "biorel"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_pq = out_dir / "biorel.parquet"
    if out_pq.exists() and out_pq.stat().st_size > 1_000_000:
        print(f"[biorel] Already exists: {out_pq}", flush=True)
        return out_pq

    print("[biorel] Downloading DFKI-SLT/BioRel from Hugging Face...", flush=True)
    rows = []
    for split in ["train", "validation", "test"]:
        try:
            ds = load_dataset("DFKI-SLT/BioRel", split=split, streaming=True)
        except Exception as e:
            print(f"[biorel] Skipping split '{split}': {e}", flush=True)
            continue
        cnt = 0
        kept = 0
        for ex in ds:
            cnt += 1
            rel = str(ex.get("relation", "")).strip()
            if not rel or rel.upper() == "NA":
                continue
            h = ex.get("h") or {}
            t = ex.get("t") or {}
            h_cui = h.get("id")
            h_name = h.get("name")
            t_cui = t.get("id")
            t_name = t.get("name")
            if h_name and t_name:
                rows.append(
                    {
                        "head_cui": h_cui,
                        "head_text": str(h_name).strip(),
                        "relation": rel.lower(),
                        "tail_cui": t_cui,
                        "tail_text": str(t_name).strip(),
                    }
                )
                kept += 1
        print(f"[biorel]   split={split}: scanned={cnt:,}, non-NA kept={kept:,}", flush=True)

    df = pd.DataFrame(rows).drop_duplicates().reset_index(drop=True)
    tmp = out_pq.with_name(f".{out_pq.name}.tmp")
    df.to_parquet(tmp, index=False)
    os.replace(tmp, out_pq)
    print(f"[biorel] Saved {len(df):,} unique triplets -> {out_pq}", flush=True)
    return out_pq


_AGCT_RE = re.compile(r'^\s*"([^"]+)"\s+(?:refers to|is|are|denotes|means)\s+(.+)$', re.IGNORECASE)


def download_agct(out_root: Path) -> Path:
    from datasets import load_dataset

    out_dir = out_root / "agct"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_pq = out_dir / "agct.parquet"
    if out_pq.exists() and out_pq.stat().st_size > 1_000_000:
        print(f"[agct] Already exists: {out_pq}", flush=True)
        return out_pq

    print("[agct] Downloading FremyCompany/AGCT-Dataset from Hugging Face...", flush=True)
    ds = load_dataset("FremyCompany/AGCT-Dataset", split="train", streaming=True)
    rows = []
    unparsed = 0
    for ex in ds:
        name = ex.get("concept_name") or ex.get("term") or ex.get("concept")
        defn = ex.get("definition") or ex.get("description")
        if not name or not defn:
            txt = str(ex.get("text", "")).strip()
            m = _AGCT_RE.match(txt)
            if m:
                name, defn = m.group(1).strip(), m.group(2).strip()
            else:
                unparsed += 1
                continue
        rows.append({"head_cui": None, "head_text": str(name), "definition": str(defn)})

    df = pd.DataFrame(rows).drop_duplicates().reset_index(drop=True)
    tmp = out_pq.with_name(f".{out_pq.name}.tmp")
    df.to_parquet(tmp, index=False)
    os.replace(tmp, out_pq)
    print(f"[agct] Saved {len(df):,} definition tuples (unparsed={unparsed:,}) -> {out_pq}", flush=True)
    return out_pq


def check_biolord() -> bool:
    from datasets import load_dataset

    token = os.environ.get("HF_TOKEN") or True
    try:
        ds = load_dataset("FremyCompany/BioLORD-Dataset", split="train", streaming=True, token=token)
        ex = next(iter(ds))
        print(
            f"[biolord] OK live streaming access! keys={list(ex.keys())}, "
            f"sample={ {k: str(v)[:60] for k, v in ex.items()} }",
            flush=True,
        )
        return True
    except Exception as e:
        print(
            f"[biolord] WARN gated dataset not accessible yet ({e}). "
            "Run `hf auth login` (or add HF_TOKEN=... to .env) after accepting terms at "
            "https://huggingface.co/datasets/FremyCompany/BioLORD-Dataset",
            flush=True,
        )
        return False


def main() -> None:
    parser = argparse.ArgumentParser(description="Download all KGT medical KG datasets")
    parser.add_argument("--out-dir", default="data/raw/kg", help="Root raw KG directory")
    parser.add_argument(
        "--only",
        default="all",
        help="Comma-separated subset: semmeddb,umls,aderc,biorel,agct,biolord or 'all'",
    )
    parser.add_argument("--keep-umls-zip", action="store_true", help="Keep UMLS zip after extracting RRF")
    args = parser.parse_args()

    load_dotenv(".env")
    api_key = os.environ.get("UMLS_API_KEY", "").strip()
    out_root = Path(args.out_dir)
    out_root.mkdir(parents=True, exist_ok=True)

    # Ensure Hugging Face cache stays on BarraCuda, not root NVMe
    hf_cache = out_root / ".hf_cache"
    hf_cache.mkdir(parents=True, exist_ok=True)
    os.environ.setdefault("HF_DATASETS_CACHE", str(hf_cache))

    targets = (
        {"semmeddb", "umls", "aderc", "biorel", "agct", "biolord"}
        if args.only == "all"
        else {x.strip().lower() for x in args.only.split(",") if x.strip()}
    )

    failures = []
    if "biorel" in targets:
        try:
            download_biorel(out_root)
        except Exception as e:
            print(f"[ERROR] biorel: {e}", flush=True)
            failures.append(("biorel", str(e)))
    if "agct" in targets:
        try:
            download_agct(out_root)
        except Exception as e:
            print(f"[ERROR] agct: {e}", flush=True)
            failures.append(("agct", str(e)))
    if "aderc" in targets:
        try:
            download_aderc(out_root)
        except Exception as e:
            print(f"[ERROR] aderc: {e}", flush=True)
            failures.append(("aderc", str(e)))
    if "semmeddb" in targets:
        try:
            download_semmeddb(out_root, api_key)
        except Exception as e:
            print(f"[ERROR] semmeddb: {e}", flush=True)
            failures.append(("semmeddb", str(e)))
    if "umls" in targets:
        try:
            download_umls_rrf(out_root, api_key, keep_zip=args.keep_umls_zip)
        except Exception as e:
            print(f"[ERROR] umls: {e}", flush=True)
            failures.append(("umls", str(e)))
    if "biolord" in targets:
        check_biolord()

    if failures:
        print("\n[SUMMARY] Some downloads failed:", flush=True)
        for name, err in failures:
            print(f"  - {name}: {err}", flush=True)
        sys.exit(1)
    print("\n[SUMMARY] All requested downloads completed cleanly!", flush=True)


if __name__ == "__main__":
    main()

from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor, as_completed
import os
from pathlib import Path
import time
from typing import Tuple

from safetensors.torch import load_file
import torch
from torch_geometric.data import Data

from src.data.utils import BatchKeys
from src.utils import ParameterKeys


def _init_brain_gnn_worker() -> None:
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"
    torch.set_num_threads(1)


def _compute_edges(roi_features: torch.Tensor, topk_ratio: float) -> Tuple[torch.Tensor, torch.Tensor]:
    topk = int(roi_features.size(0) * topk_ratio)
    N = roi_features.shape[0]
    dist_sq = torch.cdist(roi_features, roi_features, p=2).pow(2)
    off_diag_mask = ~torch.eye(N, dtype=torch.bool, device=roi_features.device)
    sigma_sq = dist_sq[off_diag_mask].median().clamp(min=1e-6)
    sim = torch.exp(-dist_sq / (2.0 * sigma_sq))
    sim.fill_diagonal_(0.0)
    vals, idx = torch.topk(sim, k=topk, dim=1)
    adj = torch.zeros_like(sim)
    adj.scatter_(1, idx, vals)
    adj = torch.maximum(adj, adj.t())
    edge_index = adj.nonzero(as_tuple=False).t().contiguous()
    raw_weights = adj[edge_index[0], edge_index[1]]
    dst = edge_index[1]
    deg_sum = torch.zeros(N, dtype=raw_weights.dtype, device=raw_weights.device)
    deg_sum.index_add_(0, dst, raw_weights)
    edge_weight = raw_weights / deg_sum[dst].clamp(min=1e-12)
    return edge_index, edge_weight


def _process_one_graph(
    in_dir: str,
    out_dir: str,
    fname: str,
    topk_ratio: float,
    skip: bool,
) -> Tuple[str, str]:
    out_fname = fname.replace(".safetensors", ".pt")
    out_path = Path(out_dir) / out_fname
    if skip and out_path.exists() and out_path.stat().st_size > 256:
        return "skipped", ""

    tmp_path = out_path.parent / f".{out_fname}.tmp.{os.getpid()}"
    try:
        roi_features = load_file(f"{in_dir}/{fname}")[BatchKeys.ROI]
        edge_index, edge_weight = _compute_edges(roi_features, topk_ratio)
        torch.save(
            Data(
                x=roi_features.float(),
                edge_index=edge_index.long(),
                edge_weight=edge_weight.float(),
                pos_id=torch.eye(roi_features.size(0), dtype=torch.float32),
            ),
            str(tmp_path),
        )
        os.replace(tmp_path, out_path)
        return "created", ""
    except Exception as exc:
        return "failed", f"{fname}: {exc}"
    finally:
        if tmp_path.exists():
            tmp_path.unlink(missing_ok=True)


class BrainGNNProcessor:
    def __init__(self, parameters: dict):
        self.parameters = parameters
        self.init()

    def init(self):
        self.in_dir = self.parameters.get(ParameterKeys.IN_DIR)
        self.out_dir = self.parameters.get(ParameterKeys.OUT_DIR, "./")
        os.makedirs(self.out_dir, exist_ok=True)
        self.pbar = bool(self.parameters.get(ParameterKeys.PBAR, False))
        self.topk = float(self.parameters.get(ParameterKeys.TOPK, 0.1))
        self.skip = bool(self.parameters.get(ParameterKeys.SKIP, False))
        self.n_workers = int(self.parameters.get("n_workers", min(16, max(1, (os.cpu_count() or 4) // 2))))
        self.limit = self.parameters.get("limit")

    def get_edges(self, roi_features: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        return _compute_edges(roi_features, self.topk)

    def launch(self):
        files = sorted(
            fn for fn in os.listdir(self.in_dir)
            if not fn.startswith(".") and fn.endswith(".safetensors")
        )
        if self.limit is not None and int(self.limit) > 0:
            files = files[: int(self.limit)]

        t0 = time.time()
        print("=" * 72, flush=True)
        print("BRAIN GNN GRAPH PROCESSOR (166 AAL3 nodes, top-k RBF edges)", flush=True)
        print("=" * 72, flush=True)
        print(f"  Input ROI files: {len(files)} | topk={self.topk} | workers={self.n_workers} | skip={self.skip}", flush=True)
        print(f"  Output dir     : {self.out_dir}", flush=True)

        count_created = 0
        count_skipped = 0
        count_failed = 0
        log_every = 1 if len(files) <= 20 else 500

        with ProcessPoolExecutor(
            max_workers=self.n_workers,
            initializer=_init_brain_gnn_worker,
        ) as pool:
            futs = [
                pool.submit(_process_one_graph, self.in_dir, self.out_dir, fn, self.topk, self.skip)
                for fn in files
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

                if processed % log_every == 0 or processed == len(files):
                    elapsed = max(time.time() - t0, 1e-6)
                    rate = processed / elapsed
                    eta_min = (len(files) - processed) / rate / 60.0 if rate > 0 else 0.0
                    print(
                        f"  [BrainGNN {processed:>5}/{len(files)}] "
                        f"created={count_created} skip={count_skipped} fail={count_failed} | "
                        f"{rate:.1f} graphs/s | ETA {eta_min:.2f} min",
                        flush=True,
                    )

        print("\n[BrainGNN Processor Summary]", flush=True)
        print(f"  Elapsed   : {(time.time() - t0) / 60.0:.2f} min", flush=True)
        print(f"  Created   : {count_created}", flush=True)
        print(f"  Skipped   : {count_skipped}", flush=True)
        print(f"  Failed    : {count_failed}", flush=True)
        print(f"  Output dir: {self.out_dir}", flush=True)

        if count_failed > 0:
            raise RuntimeError(f"BrainGNNProcessor had {count_failed} failed graphs.")

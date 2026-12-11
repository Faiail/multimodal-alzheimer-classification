import os
from pathlib import Path

import numpy as np
import pandas as pd
from safetensors.torch import load_file
from sklearn.preprocessing import StandardScaler
import torch
import torch.nn.functional as F
from torch_geometric.data import Data
from tqdm import tqdm

from src.data.utils import BatchKeys
from src.utils import ParameterKeys


class SongGraphProcessor:
    """
    Constructs self-contained per-fold PyTorch Geometric Data objects (<out_dir>/<fold>/graph.pt)
    for the Graph Attention Learning Network of Song et al.
    (Medical Image Analysis, 2026, Section 2.2.3).

    Supports a single config per task (n_splits=5 by default) — loading the task's
    N x 1976 multi-atlas matrix ONCE from disk and generating all folds in RAM:
      1. Loads each fold's 144 selected ROI indices from <topk>/<fold>/top_indices.safetensors.
      2. Fits StandardScaler strictly on that fold's train.csv (zero leakage) and transforms all N nodes.
      3. Builds a sparse symmetric top-k cosine similarity graph purely from the scaled imaging
         features (no demographic/phenotypic features, per Section 2.2.3).
      4. Atomically saves Data(x, edge_index, edge_weight, y, train_mask, val_mask, test_mask,
         top_indices) to <out_dir>/<fold>/graph.pt.
    """

    def __init__(self, parameters: dict) -> None:
        self.parameters = parameters
        self.init()

    def init(self):
        print("Init general...")
        self._init_general()
        print("Done!")
        print("Init dataset...")
        self._init_dataset()
        print("Done!")

    def _init_general(self):
        general_parameters = self.parameters.get(ParameterKeys.GENERAL, {})
        self.out_dir = general_parameters.get(ParameterKeys.OUT_DIR, "./")
        os.makedirs(self.out_dir, exist_ok=True)
        self.pbar = bool(general_parameters.get(ParameterKeys.PBAR, False))
        self.split_idx = general_parameters.get(ParameterKeys.FOLD, None)
        self.n_splits = int(general_parameters.get(ParameterKeys.N_SPLITS, 5))
        self.folds = (
            [int(self.split_idx)]
            if self.split_idx is not None
            else list(range(self.n_splits))
        )
        self.knn = int(general_parameters.get(ParameterKeys.KNN, 20))
        self.skip = bool(general_parameters.get(ParameterKeys.SKIP, False))

    def _init_dataset(self):
        dataset_parameters = self.parameters.get(ParameterKeys.DATA, {})
        self.topk_root = Path(dataset_parameters.get(ParameterKeys.TOPK))
        self.split_root = Path(dataset_parameters.get(ParameterKeys.DATA_ROOT))
        self.features_dir = dataset_parameters.get(
            ParameterKeys.FEATURES, "data/processed/multi_atlas_safetensors"
        )

        dataset_path = dataset_parameters.get(ParameterKeys.NAME)
        self.dataset = pd.read_csv(dataset_path)
        if "node_id" in self.dataset.columns:
            self.dataset = self.dataset.sort_values("node_id", ascending=True).reset_index(drop=True)
        else:
            self.dataset = self.dataset.reset_index(drop=True)
            self.dataset["node_id"] = np.arange(len(self.dataset), dtype=np.int64)

    def _resolve_topk_path(self, fold: int) -> Path:
        if self.topk_root.is_file():
            return self.topk_root
        cand = self.topk_root / str(fold) / "top_indices.safetensors"
        if cand.exists():
            return cand
        raise FileNotFoundError(f"top_indices.safetensors not found at {cand}")

    def _resolve_split_paths(self, fold: int) -> tuple[Path, Path, Path]:
        cand_fold = self.split_root / "folds" / str(fold)
        if (cand_fold / "train.csv").exists():
            return cand_fold / "train.csv", cand_fold / "val.csv", self.split_root / "test.csv"
        cand_direct = self.split_root / str(fold)
        if (cand_direct / "train.csv").exists():
            return cand_direct / "train.csv", cand_direct / "val.csv", self.split_root.parent / "test.csv"
        raise FileNotFoundError(
            f"Could not locate train/val/test split CSVs under '{self.split_root}' for fold {fold}."
        )

    def _resolve_fold_out_path(self, fold: int) -> Path:
        base = Path(self.out_dir)
        # If single-fold mode and out_dir already ends with /<fold>, avoid nesting /<fold>/<fold>
        if self.split_idx is not None and base.name == str(fold):
            fold_dir = base
        else:
            fold_dir = base / str(fold)
        fold_dir.mkdir(parents=True, exist_ok=True)
        return fold_dir / "graph.pt"

    def _load_full_features(self, files: list[str]) -> np.ndarray:
        """Loads full (N, 1976) multi-atlas [sMRI(988), PET(988)] matrix ONCE per task."""
        iterator = tqdm(files, desc="Loading multi-atlas features") if self.pbar else files
        rows = []
        for fname in iterator:
            data = load_file(f"{self.features_dir}/{fname}")
            mri = data[BatchKeys.SMRI]
            pet = data.get(BatchKeys.PET, torch.zeros_like(mri))
            rows.append(torch.cat([mri, pet], dim=0).numpy())
        X = np.asarray(rows, dtype=np.float32)
        return np.nan_to_num(X, nan=0.0, posinf=0.0, neginf=0.0)

    def _build_imaging_graph(
        self, x_scaled: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """
        Builds a sparse symmetric top-k cosine similarity graph purely from the
        scaled imaging features (Song et al., MedIA 2026, Section 2.2.3).
        """
        n_nodes = x_scaled.size(0)
        k = min(self.knn, max(1, n_nodes - 1))

        x_norm = F.normalize(x_scaled, p=2, dim=1)
        sim = (x_norm @ x_norm.T).clamp(min=0.0)
        sim.fill_diagonal_(0.0)

        vals, idx = torch.topk(sim, k=k, dim=1)
        adj = torch.zeros_like(sim)
        adj.scatter_(1, idx, vals)
        adj = torch.maximum(adj, adj.T)

        edge_index = adj.nonzero(as_tuple=False).t().contiguous().long()
        edge_weight = adj[edge_index[0], edge_index[1]].contiguous().float()
        return edge_index, edge_weight

    def launch(self):
        pending_folds = []
        for fold in self.folds:
            gp = self._resolve_fold_out_path(fold)
            if self.skip and gp.exists() and gp.stat().st_size > 1024:
                print(f"[SongGraphProcessor] Skipping existing fold {fold}: {gp}")
            else:
                pending_folds.append((fold, gp))

        if not pending_folds:
            print(f"[SongGraphProcessor] All folds already exist in {self.out_dir}.")
            return

        # 1. Load full (N, 1976) matrix ONCE for all pending folds
        files = self.dataset[BatchKeys.SAFETENSOR_PTH].astype(str).tolist()
        X_full = self._load_full_features(files)
        file_series = self.dataset[BatchKeys.SAFETENSOR_PTH].astype(str)
        y_tensor = torch.tensor(self.dataset[BatchKeys.LABEL].to_numpy(), dtype=torch.long)

        # 2. Build each fold's scaled feature matrix and imaging-similarity graph
        for fold, graph_path in pending_folds:
            top_indices = load_file(str(self._resolve_topk_path(fold))).get(BatchKeys.ROI).long()
            X_raw = X_full[:, top_indices.numpy()]

            train_csv, val_csv, test_csv = self._resolve_split_paths(fold)
            train_set = pd.read_csv(train_csv)
            val_set = pd.read_csv(val_csv)
            test_set = pd.read_csv(test_csv)

            train_mask_np = file_series.isin(set(train_set[BatchKeys.SAFETENSOR_PTH].astype(str))).to_numpy()
            val_mask_np = file_series.isin(set(val_set[BatchKeys.SAFETENSOR_PTH].astype(str))).to_numpy()
            test_mask_np = file_series.isin(set(test_set[BatchKeys.SAFETENSOR_PTH].astype(str))).to_numpy()

            if not np.any(train_mask_np):
                raise RuntimeError(f"No training nodes matched for fold {fold}.")
            if (
                np.any(train_mask_np & val_mask_np)
                or np.any(train_mask_np & test_mask_np)
                or np.any(val_mask_np & test_mask_np)
            ):
                raise RuntimeError(f"Overlap detected between train/val/test masks on fold {fold}!")

            scaler = StandardScaler()
            scaler.fit(X_raw[train_mask_np])
            X_scaled = scaler.transform(X_raw).astype(np.float32)
            X_scaled = np.nan_to_num(X_scaled, nan=0.0, posinf=0.0, neginf=0.0)
            x_tensor = torch.from_numpy(X_scaled).contiguous().float()

            edge_index, edge_weight = self._build_imaging_graph(x_tensor)

            data_obj = Data(
                x=x_tensor,
                edge_index=edge_index,
                edge_weight=edge_weight,
                y=y_tensor.clone(),
                train_mask=torch.tensor(train_mask_np, dtype=torch.bool),
                val_mask=torch.tensor(val_mask_np, dtype=torch.bool),
                test_mask=torch.tensor(test_mask_np, dtype=torch.bool),
                top_indices=top_indices.clone(),
            )

            tmp_path = graph_path.parent / f".{graph_path.name}.tmp.{os.getpid()}"
            try:
                torch.save(data_obj, str(tmp_path))
                os.replace(tmp_path, graph_path)
            finally:
                if tmp_path.exists():
                    tmp_path.unlink(missing_ok=True)

            avg_deg = edge_index.size(1) / max(len(self.dataset), 1)
            print(
                f"[SongGraphProcessor] Fold {fold} -> {graph_path} | "
                f"N={x_tensor.size(0)} (tr={int(train_mask_np.sum())}, va={int(val_mask_np.sum())}, te={int(test_mask_np.sum())}) | "
                f"feats={x_tensor.size(1)} | edges={edge_index.size(1)} (avg_deg={avg_deg:.1f})"
            )

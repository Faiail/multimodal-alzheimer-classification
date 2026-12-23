import os
import nibabel as nib
import numpy as np
import pandas as pd
from safetensors.torch import load_file
import torch
import torch.nn.functional as F
from torch.utils.data import Dataset
from torch_geometric.data import Data
from torch_geometric.loader.dataloader import Collater
from .utils import BatchKeys


class KGTGraphCollater(Collater):
    def __init__(self, dataset=None, follow_batch=None, exclude_keys=None):
        super().__init__(
            dataset=dataset,
            follow_batch=follow_batch,
            exclude_keys=exclude_keys,
        )

    def __call__(self, batch: list[dict]) -> dict:
        graphs = [item.get(BatchKeys.GRAPH) for item in batch]
        collated_graphs = super().__call__(graphs)
        gts = torch.as_tensor(
            [item.get(BatchKeys.GT) for item in batch], dtype=torch.long
        )
        return {BatchKeys.GRAPH: collated_graphs, BatchKeys.GT: gts}


class KGTDataset(Dataset):
    """
    Constructs KGT Hybrid Brain Graphs (Zhao, Ding, & Liu, MedIA 2026, Section 3.3, Eq. 4-7):
      - Nodes (90 AAL-90 ROIs):
          x     : (90, 128) ROI image features extracted from trained CAE
          k_emb : (90, 768) ROI knowledge embeddings from fine-tuned SBERT
      - Edges (E_Whole = E_F ∪ E_S ∪ E_K, each top-K=8 symmetric binary adjacency):
          E_S : static spatial proximity (Euclidean distance between AAL-90 centroids in 1mm MNI)
          E_K : static semantic similarity (cosine similarity between 768-dim knowledge embeddings)
          E_F : subject-specific visual similarity (cosine similarity between ROI image features)
    """

    def __init__(
        self,
        image_root: str,
        feature_file: str,
        fold_root: str,
        atlas_path: str,
        split: str = "train",
        fold_id: int | None = None,
        knn: int = 8,
    ):
        super().__init__()
        self.knn = int(knn)

        # Resolve per-fold CAE feature folder if image_root is the task parent dir
        if fold_id is not None and os.path.isdir(os.path.join(image_root, str(fold_id))):
            self.image_root = os.path.join(image_root, str(fold_id))
        else:
            self.image_root = image_root

        # Resolve split CSV cleanly
        if fold_id is not None and split != "test":
            csv_path = os.path.join(fold_root, "folds", str(fold_id), f"{split}.csv")
        else:
            csv_path = os.path.join(fold_root, f"{split}.csv")
        self.dataset = pd.read_csv(csv_path)
        self.files = self.dataset[BatchKeys.SAFETENSOR_PTH].astype(str).tolist()
        self.labels = self.dataset[BatchKeys.LABEL].astype(int).tolist()

        # 1. Load static ROI knowledge embeddings K_ROI (90, 768) and knowledge edges E_K
        kg = load_file(feature_file)
        self.kg_embeddings = kg[BatchKeys.EMBEDDINGS].float().contiguous()
        self.num_rois = int(self.kg_embeddings.size(0))

        adj_k_key = f"adj_k{self.knn}"
        if adj_k_key in kg:
            self.adj_k = (kg[adj_k_key] > 0).bool()
        else:
            self.adj_k = self._topk_cosine_adj(self.kg_embeddings, self.knn)
        self.adj_k.fill_diagonal_(False)

        # 2. Precompute static spatial proximity edges E_S from AAL-90 centroids (Eq. 6)
        self.adj_s = self._build_spatial_adj(atlas_path, self.num_rois, self.knn)

        # Combine static edge masks once: E_S ∪ E_K
        self.adj_sk = (self.adj_s | self.adj_k).contiguous()
        self._collater = KGTGraphCollater()

    @staticmethod
    def _topk_cosine_adj(feats: torch.Tensor, k: int) -> torch.Tensor:
        """Builds a symmetric binary top-k cosine similarity adjacency matrix [N, N]."""
        n = feats.size(0)
        k_eff = min(k, max(1, n - 1))
        normed = F.normalize(feats, p=2, dim=-1)
        sim = normed @ normed.T
        sim.fill_diagonal_(-1e9)
        top_idx = sim.topk(k=k_eff, dim=-1).indices
        adj = torch.zeros((n, n), dtype=torch.bool)
        adj.scatter_(1, top_idx, True)
        adj = adj | adj.T
        adj.fill_diagonal_(False)
        return adj

    @staticmethod
    def _build_spatial_adj(atlas_path: str, num_rois: int, k: int) -> torch.Tensor:
        """
        Computes Euclidean distances D_ij between ROI centroids in native 1mm MNI space
        and connects each ROI to its k spatially nearest neighbors (symmetric binary [N, N]).
        """
        img = nib.load(atlas_path)
        aal = np.asarray(img.dataobj).astype(np.int64)
        zooms = np.asarray(img.header.get_zooms()[:3], dtype=np.float32)

        centroids = np.zeros((num_rois, 3), dtype=np.float32)
        for r in range(1, num_rois + 1):
            coords = np.argwhere(aal == r)
            if len(coords) == 0:
                raise RuntimeError(f"ROI label {r} not found in atlas '{atlas_path}'.")
            centroids[r - 1] = coords.mean(axis=0) * zooms

        c_tensor = torch.from_numpy(centroids)
        dist = torch.cdist(c_tensor, c_tensor, p=2)  # (N, N) in mm
        dist.fill_diagonal_(float("inf"))

        k_eff = min(k, max(1, num_rois - 1))
        nn_idx = (-dist).topk(k=k_eff, dim=-1).indices
        adj = torch.zeros((num_rois, num_rois), dtype=torch.bool)
        adj.scatter_(1, nn_idx, True)
        adj = adj | adj.T
        adj.fill_diagonal_(False)
        return adj

    def __len__(self) -> int:
        return len(self.files)

    def __getitem__(self, index: int) -> dict:
        file_pth = os.path.join(self.image_root, self.files[index])
        label = self.labels[index]
        image_rois = load_file(file_pth)[BatchKeys.ROI].float().contiguous()  # (90, 128)

        # 3. Subject-specific visual/feature similarity edges E_F (Eq. 4 & 6)
        adj_f = self._topk_cosine_adj(image_rois, self.knn)

        # 4. Element-wise union of all 3 connectivity matrices: E_Whole = E_F ∪ E_S ∪ E_K (Eq. 7)
        adj_whole = adj_f | self.adj_sk
        adj_whole.fill_diagonal_(False)
        edge_index = adj_whole.nonzero(as_tuple=False).t().contiguous().long()

        graph = Data(
            x=image_rois,
            k_emb=self.kg_embeddings.clone(),
            edge_index=edge_index,
            num_nodes=self.num_rois,
        )
        return {BatchKeys.GRAPH: graph, BatchKeys.GT: label}

    def collate_fn(self, batch: list[dict]) -> dict:
        return self._collater(batch)

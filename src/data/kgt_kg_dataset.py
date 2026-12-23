"""
PyTorch Dataset & Collate for KGT Contrastive Knowledge Encoder Fine-Tuning
(Zhao, Ding, & Liu, MedIA 2026, Section 3.2.2 & Fig. 2).

Reads `train.parquet` / `val.parquet` produced by `BrainKGProcessor` + `split_brain_kg.py`
with columns: head_cui, head_text, tail_cui, right_text, kind, is_roi.
"""

from __future__ import annotations

import os
from typing import Any

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset
from transformers import AutoTokenizer


class KGTKnowledgeDataset(Dataset):
    """
    Fast in-memory dataset over brain_kg parquet splits.

    Each item yields:
      - head_text  (str): entity surface name n_i (e.g., "Hippocampus")
      - right_text (str): linearized relation+tail (r + n_j) or concept definition d_i
      - head_id    (int): stable integer ID for head_cui
      - tail_id    (int): stable integer ID for tail_cui (unique DEF_* for definitions)
      - is_roi    (bool): whether the record involves an AAL-90 brain ROI
    """

    def __init__(
        self,
        parquet_path: str,
        model_name: str = "sentence-transformers/all-mpnet-base-v2",
        max_head_length: int = 32,
        max_right_length: int = 96,
        cui_vocab: dict[str, int] | None = None,
        fold_id: int | None = None,  # kept for Run._init_dataset signature compatibility
    ) -> None:
        super().__init__()
        os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

        self.parquet_path = parquet_path
        self.model_name = model_name
        self.max_head_length = int(max_head_length)
        self.max_right_length = int(max_right_length)
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)

        df = pd.read_parquet(
            parquet_path,
            columns=["head_cui", "head_text", "tail_cui", "right_text", "is_roi"],
        )
        self.head_texts: list[str] = df["head_text"].astype(str).tolist()
        self.right_texts: list[str] = df["right_text"].astype(str).tolist()
        self.is_roi: np.ndarray = df["is_roi"].astype(bool).to_numpy()

        head_cuis = df["head_cui"].astype(str).tolist()
        tail_cuis = df["tail_cui"].astype(str).tolist()

        if cui_vocab is None:
            cui_vocab = {}
        self.cui_vocab = cui_vocab

        head_ids = np.empty(len(df), dtype=np.int64)
        tail_ids = np.empty(len(df), dtype=np.int64)
        for i, (hc, tc) in enumerate(zip(head_cuis, tail_cuis)):
            hid = self.cui_vocab.get(hc)
            if hid is None:
                hid = len(self.cui_vocab)
                self.cui_vocab[hc] = hid
            tid = self.cui_vocab.get(tc)
            if tid is None:
                tid = len(self.cui_vocab)
                self.cui_vocab[tc] = tid
            head_ids[i] = hid
            tail_ids[i] = tid

        self.head_ids = head_ids
        self.tail_ids = tail_ids

    def __len__(self) -> int:
        return len(self.head_texts)

    def __getitem__(self, idx: int) -> tuple[str, str, int, int, bool]:
        return (
            self.head_texts[idx],
            self.right_texts[idx],
            int(self.head_ids[idx]),
            int(self.tail_ids[idx]),
            bool(self.is_roi[idx]),
        )

    def get_sample_weights(self, roi_weight: float = 1.0) -> torch.Tensor:
        """Returns per-sample weights for WeightedRandomSampler (e.g. upsampling is_roi rows)."""
        weights = np.ones(len(self.is_roi), dtype=np.float64)
        if roi_weight > 1.0:
            weights[self.is_roi] = float(roi_weight)
        return torch.from_numpy(weights)

    def collate_fn(self, batch: list[tuple[str, str, int, int, bool]]) -> dict[str, Any]:
        heads, rights, h_ids, t_ids, rois = zip(*batch)

        head_enc = self.tokenizer(
            list(heads),
            padding=True,
            truncation=True,
            max_length=self.max_head_length,
            return_tensors="pt",
        )
        right_enc = self.tokenizer(
            list(rights),
            padding=True,
            truncation=True,
            max_length=self.max_right_length,
            return_tensors="pt",
        )

        return {
            "head_input_ids": head_enc["input_ids"],
            "head_attention_mask": head_enc["attention_mask"],
            "right_input_ids": right_enc["input_ids"],
            "right_attention_mask": right_enc["attention_mask"],
            "head_cui_id": torch.tensor(h_ids, dtype=torch.long),
            "tail_cui_id": torch.tensor(t_ids, dtype=torch.long),
            "is_roi": torch.tensor(rois, dtype=torch.bool),
        }

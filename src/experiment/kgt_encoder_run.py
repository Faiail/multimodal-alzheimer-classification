"""
Experiment runner for KGT Contrastive Knowledge Encoder Fine-Tuning
(Zhao, Ding, & Liu, MedIA 2026, Section 3.2.2, Section 4.2, and Section 3.3).

Trains `KGTKnowledgeEncoder` (`all-mpnet-base-v2`) with `KGTContrastiveLoss`
(Eq. 2), monitors 95/5 train/val contrastive loss and in-batch Recall@1/Recall@5
(overall + ROI subset) with EarlyStopping, and exports the final 90x768 AAL-90
ROI knowledge embeddings + top-K=8 semantic graph (E_K) upon completion.
"""

from __future__ import annotations

import os
from copy import deepcopy
from pathlib import Path

import pandas as pd
from safetensors.torch import save_file
import torch
from torch.utils.data import DataLoader, WeightedRandomSampler
from transformers import AutoTokenizer

import src.data as datasets
from src.utils import ParameterKeys
from src.utils.general import save_json
from .run import Run


class KGTEncoderRun(Run):
    def _init_general(self):
        super()._init_general()
        general_parameters = self.parameters.get(ParameterKeys.GENERAL, {})
        self.use_amp = bool(general_parameters.get("use_amp", True)) and str(self.device).startswith("cuda")
        self.grad_clip = float(general_parameters.get("grad_clip", 1.0))
        self.roi_sample_weight = float(general_parameters.get("roi_sample_weight", 5.0))
        self.roi_cuis_csv = general_parameters.get(ParameterKeys.ROI_CUIS, None)
        self.embedding_out_dir = general_parameters.get("embedding_out_dir", "data/processed/brain_kg")
        self.knn = int(general_parameters.get(ParameterKeys.KNN, 8))

    def _init_loaders(self):
        dataset_parameters = self.parameters.get(ParameterKeys.DATA, {})
        train_params = dataset_parameters.get(ParameterKeys.TRAIN, {})
        val_params = dataset_parameters.get(ParameterKeys.VAL, {})

        train_cls = datasets.__dict__[train_params.get(ParameterKeys.NAME)]
        val_cls = datasets.__dict__[val_params.get(ParameterKeys.NAME)]

        train_cfg = deepcopy(train_params.get(ParameterKeys.CFG, {}))
        val_cfg = deepcopy(val_params.get(ParameterKeys.CFG, {}))

        self.train_dataset = train_cls(**train_cfg)
        val_cfg.setdefault("cui_vocab", self.train_dataset.cui_vocab)
        self.val_dataset = val_cls(**val_cfg)

        loader_params = deepcopy(self.parameters.get(ParameterKeys.LOADER, {}))
        val_loader_params = deepcopy(loader_params)
        val_loader_params["shuffle"] = False
        val_loader_params["drop_last"] = False

        if self.roi_sample_weight > 1.0:
            weights = self.train_dataset.get_sample_weights(roi_weight=self.roi_sample_weight)
            sampler = WeightedRandomSampler(
                weights=weights,
                num_samples=len(self.train_dataset),
                replacement=True,
            )
            loader_params["shuffle"] = False
            self.train_loader = DataLoader(
                dataset=self.train_dataset,
                sampler=sampler,
                collate_fn=self.train_dataset.collate_fn,
                **loader_params,
            )
        else:
            self.train_loader = DataLoader(
                dataset=self.train_dataset,
                collate_fn=self.train_dataset.collate_fn,
                **loader_params,
            )

        self.val_loader = DataLoader(
            dataset=self.val_dataset,
            collate_fn=self.val_dataset.collate_fn,
            **val_loader_params,
        )
        self.test_loader = self.val_loader

        print(
            f"[KGTEncoderRun] train={len(self.train_dataset):,} ({len(self.train_loader):,} batches) | "
            f"val={len(self.val_dataset):,} ({len(self.val_loader):,} batches) | "
            f"roi_sample_weight={self.roi_sample_weight}"
        )

    def _init_metrics(self):
        # Retrieval metrics (recall@1, recall@5, roi_recall@1) are computed directly per batch.
        self.metrics = None

    @staticmethod
    def _batch_retrieval_hits(
        u: torch.Tensor,
        v: torch.Tensor,
        head_cui_id: torch.Tensor,
        tail_cui_id: torch.Tensor,
        is_roi: torch.Tensor,
    ) -> tuple[float, float, int, float, int]:
        """Computes CUI-aware in-batch Recall@1, Recall@5, and ROI-only Recall@1."""
        sim = u.float() @ v.float().T  # [B, B]
        bsz = sim.size(0)
        k5 = min(5, bsz)

        same_head = head_cui_id.unsqueeze(1) == head_cui_id.unsqueeze(0)
        same_tail = tail_cui_id.unsqueeze(1) == tail_cui_id.unsqueeze(0)
        valid_pos = torch.eye(bsz, dtype=torch.bool, device=sim.device) | same_head | same_tail

        top5_idx = sim.topk(k=k5, dim=1).indices  # [B, k5]
        top5_hits = valid_pos.gather(1, top5_idx)  # [B, k5]
        r1_vec = top5_hits[:, 0]
        r5_vec = top5_hits.any(dim=1)

        r1_sum = float(r1_vec.sum().item())
        r5_sum = float(r5_vec.sum().item())
        roi_n = int(is_roi.sum().item())
        roi_r1_sum = float(r1_vec[is_roi].sum().item()) if roi_n > 0 else 0.0
        return r1_sum, r5_sum, bsz, roi_r1_sum, roi_n

    def train_epoch(self, epoch: int):
        self.model.train()
        total_loss = 0.0
        n_batches = 0

        bar = self.get_bar(self.train_loader, desc=f"Train Epoch {epoch}/{self.num_epochs}")
        for batch in bar:
            h_ids = batch["head_input_ids"].to(self.device, non_blocking=True)
            h_mask = batch["head_attention_mask"].to(self.device, non_blocking=True)
            r_ids = batch["right_input_ids"].to(self.device, non_blocking=True)
            r_mask = batch["right_attention_mask"].to(self.device, non_blocking=True)
            head_cui = batch["head_cui_id"].to(self.device, non_blocking=True)
            tail_cui = batch["tail_cui_id"].to(self.device, non_blocking=True)

            self.optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast(
                device_type="cuda",
                dtype=torch.bfloat16,
                enabled=self.use_amp,
            ):
                u = self.model(h_ids, h_mask)
                v = self.model(r_ids, r_mask)
                loss = self.criterion(u, v, head_cui, tail_cui)

            loss.backward()
            if self.grad_clip > 0:
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.grad_clip)
            self.optimizer.step()
            self.schedule(phase=ParameterKeys.TRAIN)

            loss_val = float(loss.detach().cpu().item())
            total_loss += loss_val
            n_batches += 1
            self.update_bar(bar, f"{loss_val:.4f}")

        avg_loss = total_loss / max(n_batches, 1)
        lr_now = self.optimizer.param_groups[0]["lr"]
        print(f"Epoch {epoch}/{self.num_epochs}: train loss: {avg_loss:.4f} | lr: {lr_now:.2e}")

    @torch.no_grad()
    def _eval_loader(self, loader: DataLoader, desc: str) -> tuple[float, dict[str, float]]:
        self.model.eval()
        total_loss = 0.0
        n_batches = 0
        r1_sum = 0.0
        r5_sum = 0.0
        n_total = 0
        roi_r1_sum = 0.0
        roi_total = 0

        bar = self.get_bar(loader, desc=desc)
        for batch in bar:
            h_ids = batch["head_input_ids"].to(self.device, non_blocking=True)
            h_mask = batch["head_attention_mask"].to(self.device, non_blocking=True)
            r_ids = batch["right_input_ids"].to(self.device, non_blocking=True)
            r_mask = batch["right_attention_mask"].to(self.device, non_blocking=True)
            head_cui = batch["head_cui_id"].to(self.device, non_blocking=True)
            tail_cui = batch["tail_cui_id"].to(self.device, non_blocking=True)
            is_roi = batch["is_roi"].to(self.device, non_blocking=True)

            with torch.amp.autocast(
                device_type="cuda",
                dtype=torch.bfloat16,
                enabled=self.use_amp,
            ):
                u = self.model(h_ids, h_mask)
                v = self.model(r_ids, r_mask)
                loss = self.criterion(u, v, head_cui, tail_cui)

            total_loss += float(loss.detach().cpu().item())
            n_batches += 1

            b_r1, b_r5, b_n, b_roi_r1, b_roi_n = self._batch_retrieval_hits(
                u, v, head_cui, tail_cui, is_roi
            )
            r1_sum += b_r1
            r5_sum += b_r5
            n_total += b_n
            roi_r1_sum += b_roi_r1
            roi_total += b_roi_n

        avg_loss = total_loss / max(n_batches, 1)
        metrics = {
            "recall@1": r1_sum / max(n_total, 1),
            "recall@5": r5_sum / max(n_total, 1),
            "roi_recall@1": roi_r1_sum / max(roi_total, 1) if roi_total > 0 else 0.0,
        }
        return avg_loss, metrics

    @torch.no_grad()
    def validate_epoch(self, epoch: int):
        val_loss, metrics = self._eval_loader(
            self.val_loader, desc=f"Val Epoch {epoch}/{self.num_epochs}"
        )
        self.schedule(phase=ParameterKeys.VAL, loss=val_loss)
        self.trigger = self.early_stop_callback(monitored_value=val_loss)
        print(
            f"Epoch {epoch}/{self.num_epochs}: val loss: {val_loss:.4f} | "
            f"val recall@1: {metrics['recall@1']:.4f} | "
            f"val recall@5: {metrics['recall@5']:.4f} | "
            f"val roi_recall@1: {metrics['roi_recall@1']:.4f}"
        )

    @torch.no_grad()
    def _export_roi_knowledge_embeddings(self) -> None:
        """
        Extracts 90 x 768 ROI knowledge embeddings K_ROI and top-K=8 semantic graph E_K
        (KGT Section 3.3, Eq. 5-6) using the fine-tuned knowledge encoder.
        """
        if not self.roi_cuis_csv or not Path(self.roi_cuis_csv).exists():
            return

        roi_df = pd.read_csv(self.roi_cuis_csv).sort_values("roi_id").reset_index(drop=True)
        # Encode clean anatomical names (consistent with KGT Fig. 2 & Section 3.3)
        texts = roi_df["anatomical_name"].astype(str).tolist()
        tokenizer = AutoTokenizer.from_pretrained(self.model.model_name)
        embs = self.model.encode_texts(texts, tokenizer=tokenizer, batch_size=64, device=self.device)  # [90, 768]

        # Pairwise cosine similarity S_K (Eq. 5) & top-K=8 binary adjacency E_K (Eq. 6)
        sim = (embs @ embs.T).clamp(-1.0, 1.0)
        sim_no_diag = sim.clone()
        sim_no_diag.fill_diagonal_(-1e9)
        k = min(self.knn, embs.size(0) - 1)
        topk_vals, topk_idx = torch.topk(sim_no_diag, k=k, dim=1)

        adj = torch.zeros((embs.size(0), embs.size(0)), dtype=torch.float32)
        adj.scatter_(1, topk_idx, 1.0)
        # Symmetrize union (undirected semantic connectivity)
        adj_sym = torch.maximum(adj, adj.T)
        edge_index = adj_sym.nonzero(as_tuple=False).t().contiguous().long()
        edge_weight = sim[edge_index[0], edge_index[1]].contiguous().float()

        out_dir = Path(self.embedding_out_dir)
        out_dir.mkdir(parents=True, exist_ok=True)

        st_path = out_dir / "aal90_knowledge_embeddings.safetensors"
        pt_path = out_dir / "aal90_knowledge_embeddings.pt"
        rep_path = out_dir / "aal90_semantic_neighbors_report.csv"

        save_file(
            {
                "embeddings": embs.contiguous(),
                "sim_matrix": sim.contiguous(),
                "adj_k8": adj_sym.contiguous(),
                "edge_index_k8": edge_index.contiguous(),
                "edge_weight_k8": edge_weight.contiguous(),
            },
            str(st_path),
        )
        torch.save(
            {
                "embeddings": embs,
                "sim_matrix": sim,
                "adj_k8": adj_sym,
                "edge_index_k8": edge_index,
                "edge_weight_k8": edge_weight,
                "roi_ids": roi_df["roi_id"].tolist(),
                "aal_names": roi_df["aal_name"].tolist(),
                "anatomical_names": texts,
                "cuis": roi_df["cui"].astype(str).tolist(),
            },
            str(pt_path),
        )

        # Save human-readable semantic neighbors report for clinical sanity checking
        aal_names = roi_df["aal_name"].tolist()
        rep_rows = []
        for i in range(len(aal_names)):
            nbrs = [
                f"{aal_names[j]} ({sim[i, j].item():.3f})"
                for j in topk_idx[i].tolist()
            ]
            rep_rows.append(
                {
                    "roi_id": int(roi_df.loc[i, "roi_id"]),
                    "aal_name": aal_names[i],
                    "anatomical_name": texts[i],
                    "cui": str(roi_df.loc[i, "cui"]),
                    f"top_{k}_semantic_neighbors": "; ".join(nbrs),
                }
            )
        pd.DataFrame(rep_rows).to_csv(rep_path, index=False)
        print(
            f"[KGTEncoderRun] Exported AAL-90 knowledge embeddings {tuple(embs.shape)} & "
            f"top-{k} semantic graph ({edge_index.size(1)} directed edges) -> {out_dir}"
        )

    @torch.no_grad()
    def test(self):
        ckpt_path = f"{self.out_dir}/{self.early_stop.path}" if self.early_stop is not None else None
        if ckpt_path and os.path.exists(ckpt_path):
            self.model.load_state_dict(
                torch.load(ckpt_path, map_location=self.device, weights_only=True)
            )
        self.model = self.model.to(self.device)

        # Save HuggingFace-compatible best encoder directory alongside model.pt
        hf_dir = Path(self.out_dir) / "best_encoder"
        hf_dir.mkdir(parents=True, exist_ok=True)
        self.model.save_pretrained(str(hf_dir))
        AutoTokenizer.from_pretrained(self.model.model_name).save_pretrained(str(hf_dir))

        test_loss, metrics = self._eval_loader(self.test_loader, desc="Final Val/Test Eval")
        out_metrics = {k: round(float(v), 6) for k, v in metrics.items()}
        out_metrics["loss"] = f"{test_loss:.4f}"
        print(f"[KGTEncoderRun] Final metrics: {out_metrics}")
        save_json(f"{self.out_dir}/test_metrics.json", out_metrics)

        self._export_roi_knowledge_embeddings()
        return out_metrics

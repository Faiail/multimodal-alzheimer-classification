"""
KGT Knowledge Encoder (Section 3.2.2 & Section 4.2 of Zhao, Ding, & Liu, MedIA 2026).

Wraps pretrained SBERT (`sentence-transformers/all-mpnet-base-v2`) with
attention-masked mean pooling and L2 normalization, producing 768-dim
unit-normalized embeddings for medical KG concepts and AAL-90 brain ROIs.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoModel, AutoTokenizer


class KGTKnowledgeEncoder(nn.Module):
    def __init__(
        self,
        model_name: str = "sentence-transformers/all-mpnet-base-v2",
        gradient_checkpointing: bool = False,
    ) -> None:
        super().__init__()
        self.model_name = model_name
        self.encoder = AutoModel.from_pretrained(model_name, use_safetensors=True)
        if gradient_checkpointing and hasattr(self.encoder, "gradient_checkpointing_enable"):
            self.encoder.gradient_checkpointing_enable()
        self.embedding_dim = int(self.encoder.config.hidden_size)

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
    ) -> torch.Tensor:
        out = self.encoder(input_ids=input_ids, attention_mask=attention_mask)
        token_embeddings = out.last_hidden_state
        mask = attention_mask.unsqueeze(-1).type_as(token_embeddings)
        summed = (token_embeddings * mask).sum(dim=1)
        counts = mask.sum(dim=1).clamp(min=1e-9)
        pooled = summed / counts
        return F.normalize(pooled, p=2, dim=-1)

    @torch.no_grad()
    def encode_texts(
        self,
        texts: list[str],
        tokenizer: AutoTokenizer | None = None,
        batch_size: int = 128,
        max_length: int = 64,
        device: str | torch.device | None = None,
    ) -> torch.Tensor:
        """Encodes a list of strings into unit-normalized float32 embeddings [N, 768]."""
        if tokenizer is None:
            tokenizer = AutoTokenizer.from_pretrained(self.model_name)
        if device is None:
            device = next(self.parameters()).device

        was_training = self.training
        self.eval()
        embs = []
        for i in range(0, len(texts), batch_size):
            chunk = texts[i : i + batch_size]
            enc = tokenizer(
                chunk,
                padding=True,
                truncation=True,
                max_length=max_length,
                return_tensors="pt",
            ).to(device)
            with torch.amp.autocast(
                device_type=torch.device(device).type,
                dtype=torch.bfloat16,
                enabled=(torch.device(device).type == "cuda"),
            ):
                vec = self.forward(enc["input_ids"], enc["attention_mask"])
            embs.append(vec.float().cpu())
        if was_training:
            self.train()
        return torch.cat(embs, dim=0)

    def save_pretrained(self, out_dir: str) -> None:
        self.encoder.save_pretrained(out_dir)

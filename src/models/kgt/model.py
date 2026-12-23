"""
KGT: Knowledge-Guided Graph Transformer Network
(Zhao, Ding, & Liu, Medical Image Analysis 113, 2026, Section 3.3, Fig. 1c & Section 4.2).

Architecture:
  1. Knowledge-guided ROI feature modulation (Eq. 3):
       K_bar = Linear(768 -> 128)(K_ROI)
       V     = Img_ROI * K_bar
  2. 3 hierarchical blocks of [TransformerConv(heads=4) -> LayerNorm -> ReLU -> SAGPooling(ratio)]:
       After each block l in {1, 2, 3}, compute multi-scale readout:
         r_l = Concat(global_mean_pool(x_l, b_l), global_max_pool(x_l, b_l))  in R^{B x 2H}
  3. Multi-scale skip summation (Fig. 1c ⊕):
       r = r_1 + r_2 + r_3  in R^{B x 2H}
  4. Fully-connected classifier -> logits in R^{B x num_classes}.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.data import Batch, Data
from torch_geometric.nn import (
    SAGPooling,
    TransformerConv,
    global_max_pool,
    global_mean_pool,
)


class KGT(nn.Module):
    def __init__(
        self,
        img_dim: int = 128,
        know_dim: int = 768,
        hidden_dim: int = 128,
        num_layers: int = 3,
        heads: int = 4,
        pool_ratio: float = 0.7,
        dropout: float = 0.2,
        attn_dropout: float = 0.1,
        num_classes: int = 2,
    ) -> None:
        super().__init__()
        if hidden_dim % heads != 0:
            raise ValueError(
                f"hidden_dim ({hidden_dim}) must be divisible by heads ({heads})."
            )

        self.img_dim = int(img_dim)
        self.know_dim = int(know_dim)
        self.hidden_dim = int(hidden_dim)
        self.num_layers = int(num_layers)
        self.heads = int(heads)
        self.pool_ratio = float(pool_ratio)

        # Eq. (3): Project 768-dim ROI knowledge embeddings to img_dim (128)
        self.know_proj = nn.Linear(self.know_dim, self.img_dim)

        # 3 stacked [TransformerConv(heads=4) -> LayerNorm -> ReLU -> SAGPooling] blocks (Fig. 1c)
        self.convs = nn.ModuleList()
        self.norms = nn.ModuleList()
        self.pools = nn.ModuleList()
        in_ch = self.img_dim
        head_dim = self.hidden_dim // self.heads
        for _ in range(self.num_layers):
            self.convs.append(
                TransformerConv(
                    in_channels=in_ch,
                    out_channels=head_dim,
                    heads=self.heads,
                    concat=True,
                    beta=True,
                    dropout=attn_dropout,
                    root_weight=True,
                )
            )
            self.norms.append(nn.LayerNorm(self.hidden_dim))
            self.pools.append(
                SAGPooling(in_channels=self.hidden_dim, ratio=self.pool_ratio)
            )
            in_ch = self.hidden_dim

        # FC classifier over multi-scale concatenated [mean || max] readout (2 * hidden_dim)
        readout_dim = 2 * self.hidden_dim
        self.classifier = nn.Sequential(
            nn.Linear(readout_dim, self.hidden_dim),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(self.hidden_dim, self.hidden_dim // 2),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(self.hidden_dim // 2, num_classes),
        )

    def forward(
        self,
        data: Data | Batch | torch.Tensor,
        k_emb: torch.Tensor | None = None,
        edge_index: torch.Tensor | None = None,
        batch: torch.Tensor | None = None,
        return_attention: bool = False,
    ) -> torch.Tensor | tuple[torch.Tensor, tuple[torch.Tensor, torch.Tensor]]:
        """
        Accepts either a PyG Data/Batch object `model(graph)` or explicit tensors
        `model(x, k_emb, edge_index, batch)`.
        """
        if isinstance(data, (Data, Batch)):
            x = data.x
            k_emb = data.k_emb
            edge_index = data.edge_index
            batch = data.batch
        else:
            x = data

        if batch is None:
            batch = torch.zeros(x.size(0), dtype=torch.long, device=x.device)

        # 1. Knowledge-guided feature modulation (Eq. 3): v_i = Img_ROI_i ⊙ Linear(K_ROI_i)
        h = x * self.know_proj(k_emb)

        # 2. Hierarchical Graph Transformer + SAGPooling with multi-scale skip readout (Fig. 1c)
        readout_sum: torch.Tensor | None = None
        first_attn: tuple[torch.Tensor, torch.Tensor] | None = None

        for layer_idx, (conv, norm, pool) in enumerate(
            zip(self.convs, self.norms, self.pools)
        ):
            if return_attention and layer_idx == 0:
                h, first_attn = conv(h, edge_index, return_attention_weights=True)
            else:
                h = conv(h, edge_index)
            h = F.relu(norm(h))

            h, edge_index, _, batch, _, _ = pool(h, edge_index, batch=batch)

            r_l = torch.cat(
                [global_mean_pool(h, batch), global_max_pool(h, batch)], dim=-1
            )
            readout_sum = r_l if readout_sum is None else (readout_sum + r_l)

        # 3. FC classification head
        logits = self.classifier(readout_sum)
        if return_attention:
            return logits, first_attn
        return logits


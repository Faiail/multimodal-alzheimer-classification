import math
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import GCNConv


class SongGraphAttentionNet(nn.Module):
    def __init__(
        self,
        num_nodes: int,
        in_dim: int,
        gcn_hidden: int,
        attn_dk: int,
        mlp_hidden: int,
        num_classes: int,
        dropout: float,
    ):
        super().__init__()
        self.scale = math.sqrt(attn_dk)

        self.gcn = GCNConv(in_dim, gcn_hidden, add_self_loops=True, normalize=True)

        self.W_q = nn.Linear(num_nodes, attn_dk, bias=False)
        self.W_k = nn.Linear(num_nodes, attn_dk, bias=False)
        self.W_v_down = nn.Linear(num_nodes, attn_dk, bias=False)
        self.W_v_up = nn.Linear(attn_dk, num_nodes, bias=False)

        concat_dim = gcn_hidden + in_dim
        self.norm = nn.LayerNorm(concat_dim)
        self.mlp = nn.Sequential(
            nn.Linear(concat_dim, mlp_hidden),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(mlp_hidden, num_classes),
        )

    def forward(
        self,
        x: torch.Tensor,
        edge_index: torch.Tensor,
        edge_weight: torch.Tensor = None,
    ) -> torch.Tensor:
        x1 = F.relu(self.gcn(x, edge_index, edge_weight=edge_weight))

        xt = x.T
        Q = self.W_q(xt)
        K = self.W_k(xt)
        V = self.W_v_up(self.W_v_down(xt))
        Att = torch.softmax((Q @ K.T) / self.scale, dim=-1)
        x2 = (Att @ V).T

        h = self.norm(torch.cat([x1, x2], dim=-1))
        return self.mlp(h)
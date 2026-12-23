"""
CUI-Aware Contrastive Loss for KGT Knowledge Encoder Fine-Tuning
(Eq. 2 & Section 3.2.2 of Zhao, Ding, & Liu, MedIA 2026).

Positive pairs: any two expressions in the mini-batch whose triplets/tuples share
either the same head entity (head_cui) or the same tail entity (tail_cui).
Negative pairs: any two expressions sharing neither head_cui nor tail_cui.
"""

from __future__ import annotations

import torch
import torch.nn as nn


class KGTContrastiveLoss(nn.Module):
    def __init__(
        self,
        temperature: float = 0.05,
        symmetric: bool = True,
    ) -> None:
        super().__init__()
        self.temperature = float(temperature)
        self.symmetric = bool(symmetric)

    @staticmethod
    def _multi_positive_infonce(
        logits: torch.Tensor,
        pos_mask: torch.Tensor,
        ignore_mask: torch.Tensor,
    ) -> torch.Tensor:
        """
        Computes Eq. (2) InfoNCE over `pos_mask` while excluding `ignore_mask`
        (false-negative cross-collisions) from the denominator.
        """
        logits = logits.float()
        # Mask out ignored off-diagonal collisions from softmax denominator
        masked_logits = logits.masked_fill(ignore_mask & ~pos_mask, float("-inf"))
        # Numerically stable log-softmax over valid positives + true negatives
        log_probs = masked_logits - torch.logsumexp(masked_logits, dim=1, keepdim=True)
        # Select only positive positions with torch.where (avoids -inf * 0.0 == NaN!)
        pos_log_probs = torch.where(pos_mask, log_probs, torch.zeros_like(log_probs))
        pos_counts = pos_mask.float().sum(dim=1).clamp(min=1.0)
        row_loss = -pos_log_probs.sum(dim=1) / pos_counts
        return row_loss.mean()

    def forward(
        self,
        u: torch.Tensor,
        v: torch.Tensor,
        head_cui_id: torch.Tensor,
        tail_cui_id: torch.Tensor,
    ) -> torch.Tensor:
        """
        Args:
            u: L2-normalized head entity embeddings [B, D]
            v: L2-normalized right (relation+tail / definition) embeddings [B, D]
            head_cui_id: integer CUI IDs for head entities [B]
            tail_cui_id: integer CUI IDs for tail entities [B]
        """
        bsz = u.size(0)
        device = u.device
        eye = torch.eye(bsz, dtype=torch.bool, device=device)

        same_head = head_cui_id.unsqueeze(1) == head_cui_id.unsqueeze(0)
        same_tail = tail_cui_id.unsqueeze(1) == tail_cui_id.unsqueeze(0)
        cross_ht = (head_cui_id.unsqueeze(1) == tail_cui_id.unsqueeze(0)) | (
            tail_cui_id.unsqueeze(1) == head_cui_id.unsqueeze(0)
        )

        # Positive pairs: self (i==j) OR sharing head_cui OR sharing tail_cui
        pos_mask = eye | same_head | same_tail
        # Exclude cross head==tail collisions from acting as false negatives
        ignore_mask = cross_ht & ~pos_mask

        logits_uv = (u.float() @ v.float().T) / self.temperature
        loss_uv = self._multi_positive_infonce(logits_uv, pos_mask, ignore_mask)

        if not self.symmetric:
            return loss_uv

        logits_vu = logits_uv.T
        loss_vu = self._multi_positive_infonce(logits_vu, pos_mask.T, ignore_mask.T)
        return 0.5 * (loss_uv + loss_vu)

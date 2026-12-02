"""Cross-modal embedding: shared trunk + per-modality low-rank adapter + cosine scoring.

Why adapters instead of full fine-tuning: CUFS-CUHK has 188 identities. A full fine-tune of a
pretrained face backbone on that many pairs overfits badly; LoRA-style adapters (or a small
projection head) are the plan's recommendation and are what this implements. Swap `trunk`
for an ArcFace/AdaFace backbone when you have the real data; the adapter stack stays.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class LowRankAdapter(nn.Module):
    """x + B(A(x)) with B initialised to zero, so training starts from the identity map."""

    def __init__(self, dim: int, rank: int = 4):
        super().__init__()
        self.A = nn.Linear(dim, rank, bias=False)
        self.B = nn.Linear(rank, dim, bias=False)
        nn.init.kaiming_uniform_(self.A.weight, a=5 ** 0.5)
        nn.init.zeros_(self.B.weight)

    def forward(self, x):
        return x + self.B(self.A(x))


class Trunk(nn.Module):
    def __init__(self, width: int = 16, emb: int = 128):
        super().__init__()
        w = width
        self.net = nn.Sequential(
            nn.Conv2d(1, w, 3, stride=2, padding=1), nn.BatchNorm2d(w), nn.GELU(),
            nn.Conv2d(w, w * 2, 3, stride=2, padding=1), nn.BatchNorm2d(w * 2), nn.GELU(),
            nn.Conv2d(w * 2, w * 4, 3, stride=2, padding=1), nn.BatchNorm2d(w * 4), nn.GELU(),
            nn.Conv2d(w * 4, w * 4, 3, stride=2, padding=1), nn.BatchNorm2d(w * 4), nn.GELU(),
            nn.AdaptiveAvgPool2d(1),
        )
        self.proj = nn.Linear(w * 4, emb)

    def forward(self, x):
        return self.proj(self.net(x).flatten(1))


class CrossModalNet(nn.Module):
    def __init__(self, emb: int = 128, dim: int = 64, width: int = 16, rank: int = 4):
        super().__init__()
        self.trunk = Trunk(width=width, emb=emb)
        self.adapters = nn.ModuleDict(
            {"photo": LowRankAdapter(emb, rank), "sketch": LowRankAdapter(emb, rank)}
        )
        self.head = nn.Linear(emb, dim)

    def forward(self, x, modality: str) -> torch.Tensor:
        h = self.trunk(x)
        h = self.adapters[modality](h)
        return F.normalize(self.head(h), dim=-1)


def batch_hard_triplet_loss(emb: torch.Tensor, labels: torch.Tensor, margin: float = 0.3) -> torch.Tensor:
    """Batch-hard mining: hardest positive and hardest negative for every anchor.

    The hard non-matches here are *same-modality, different-identity* pairs, which is exactly
    the failure mode a shortlist has to survive.
    """
    dist = 1.0 - emb @ emb.T                       # cosine distance
    same = labels[:, None] == labels[None, :]
    eye = torch.eye(len(labels), dtype=torch.bool, device=emb.device)
    pos_mask = same & ~eye
    neg_mask = ~same
    if pos_mask.sum() == 0 or neg_mask.sum() == 0:
        return emb.sum() * 0.0
    hardest_pos = (dist * pos_mask).masked_fill(~pos_mask, -1e4).max(dim=1).values
    hardest_neg = dist.masked_fill(~neg_mask, 1e4).min(dim=1).values
    return F.relu(hardest_pos - hardest_neg + margin).mean()


def arcface_logits(emb: torch.Tensor, weight: torch.Tensor, labels: torch.Tensor,
                   margin: float = 0.2, scale: float = 16.0) -> torch.Tensor:
    """Additive-angular-margin auxiliary loss, only usable on the training identities."""
    cos = emb @ F.normalize(weight, dim=-1).T
    theta = torch.acos(cos.clamp(-1 + 1e-6, 1 - 1e-6))
    target = torch.cos(theta + margin)
    one_hot = F.one_hot(labels, num_classes=cos.shape[1]).bool()
    logits = torch.where(one_hot, target, cos) * scale
    return logits


def build_model(cfg: dict) -> CrossModalNet:
    m = cfg.get("model", {})
    return CrossModalNet(
        emb=int(m.get("emb", 128)),
        dim=int(m.get("dim", 64)),
        width=int(m.get("width", 16)),
        rank=int(m.get("rank", 4)),
    )

from __future__ import annotations

import math
from typing import Mapping

import torch
from torch import nn
from torch.nn import functional as F


class NativeHierarchyPairScorer(nn.Module):
    """Interaction-only scorer over ZymPro's native reaction/enzyme hierarchy.

    Every score path contains both a reaction and an enzyme representation.  The
    module deliberately has no enzyme-only logit, so it can be used as an
    additive ``base_score + residual`` without introducing a direct enzyme-role
    prior.
    """

    REQUIRED_KEYS = (
        "R_global",
        "R_atom_pool",
        "R_pair_pool",
        "R_meta",
        "E_global",
        "E_context_pool",
        "E_active_global",
        "E_binding_global",
        "E_site_pool",
        "E_structure_meta",
    )
    def __init__(
        self,
        *,
        r_global_dim: int = 768,
        r_atom_dim: int = 768,
        r_pair_dim: int = 512,
        r_meta_dim: int = 10,
        e_global_dim: int = 1024,
        e_structure_meta_dim: int = 46,
        rank: int = 192,
        hidden_dim: int = 192,
        dropout: float = 0.05,
    ) -> None:
        super().__init__()
        rank = max(int(rank), 1)
        hidden_dim = max(int(hidden_dim), 1)
        self.rank = rank

        self.r_semantic = self._projector(r_global_dim + r_atom_dim, rank)
        self.e_semantic = self._projector(2 * e_global_dim, rank)
        self.r_site = self._projector(r_global_dim + r_atom_dim, rank)
        self.e_site = self._projector(3 * e_global_dim, rank)
        self.r_structure = self._projector(r_pair_dim + r_meta_dim, rank)
        self.e_structure = self._projector(e_structure_meta_dim, rank)

        self.channel_heads = nn.ModuleList(
            [
                nn.Sequential(
                    nn.LayerNorm(rank),
                    nn.Linear(rank, hidden_dim),
                    nn.SiLU(),
                    nn.Dropout(float(dropout)),
                    nn.Linear(hidden_dim, 1, bias=False),
                )
                for _ in range(3)
            ]
        )
        self.channel_scale = nn.Parameter(torch.ones(3))
        self.score_scale = nn.Parameter(torch.tensor(1.0))

    @staticmethod
    def _projector(input_dim: int, output_dim: int) -> nn.Sequential:
        return nn.Sequential(
            nn.LayerNorm(int(input_dim)),
            nn.Linear(int(input_dim), int(output_dim), bias=False),
            nn.SiLU(),
            nn.LayerNorm(int(output_dim)),
        )

    @staticmethod
    def _normalized_interaction(left: torch.Tensor, right: torch.Tensor) -> torch.Tensor:
        left = F.normalize(left.float(), dim=-1)
        right = F.normalize(right.float(), dim=-1)
        return (left * right) * math.sqrt(float(left.shape[-1]))

    def forward(self, features: Mapping[str, torch.Tensor]) -> torch.Tensor:
        missing = [key for key in self.REQUIRED_KEYS if key not in features]
        if missing:
            raise KeyError("native hierarchy pair scorer is missing " + ", ".join(missing))

        r_semantic = self.r_semantic(
            torch.cat([features["R_global"], features["R_atom_pool"]], dim=-1)
        )
        e_semantic = self.e_semantic(
            torch.cat([features["E_global"], features["E_context_pool"]], dim=-1)
        )
        r_site = self.r_site(
            torch.cat([features["R_global"], features["R_atom_pool"]], dim=-1)
        )
        e_site = self.e_site(
            torch.cat(
                [
                    features["E_active_global"],
                    features["E_binding_global"],
                    features["E_site_pool"],
                ],
                dim=-1,
            )
        )
        r_structure = self.r_structure(
            torch.cat([features["R_pair_pool"], features["R_meta"]], dim=-1)
        )
        e_structure = self.e_structure(features["E_structure_meta"])

        pairs = (
            (r_semantic, e_semantic),
            (r_site, e_site),
            (r_structure, e_structure),
        )
        channel_scores = torch.stack(
            [
                head(self._normalized_interaction(left, right)).squeeze(-1)
                for head, (left, right) in zip(self.channel_heads, pairs)
            ],
            dim=-1,
        )
        scales = F.softplus(self.channel_scale).to(dtype=channel_scores.dtype)
        score = (channel_scores * scales).sum(dim=-1) / scales.sum().clamp_min(1.0e-6)
        score = F.softplus(self.score_scale).to(dtype=score.dtype) * score
        return score

from __future__ import annotations

import math
from typing import Mapping

import torch
from torch import nn
from torch.nn import functional as F

from .native_hierarchy_pair_scorer import NativeHierarchyPairScorer


class HierarchicalInteractionSetScorer(nn.Module):
    """Lightweight interaction-only scorer over ZymPro native features.

    Leading dimensions are preserved, so every tensor can be either pair-level
    ``[B, ...]`` or grouped candidate-level ``[B, C, ...]``.  Set tensors use
    the following trailing shapes:

    - ``R_atom_tokens``: ``[..., A, 779]`` or ``[..., A, 1291]`` when the
      per-atom UniMol ``pair_repr_cls_to_atom[512]`` channel is present
    - ``R_atom_mask``: ``[..., A]``
    - optional ``R_bonded_pair_mean``: ``[..., A, 512]`` (per-atom mean of
      UniMol ``pair_repr[i, j]`` over true bonded neighbors ``j``)
    - ``R_component_tokens``: ``[..., K, 1284]``
    - ``R_component_mask``: ``[..., K]``
    - ``E_res_tokens``: ``[..., 32, 1030]`` (residue 1024 + active/binding
      probabilities 2 + residue energies 3 + normalized position 1)
    - ``E_res_mask``: ``[..., 32]``
    - ``E_pair_rep``: ``[..., 32, 32, 5]``
    - ``E_context_tokens``: ``[..., 16, 1030]`` (context 1024 + metadata 6)
    - ``E_context_mask``: ``[..., 16]``
    - optional ``E_full_tokens``: ``[..., 32, 1152]`` (uniform adaptive
      pooling over the complete ESMC600M residue sequence)
    - optional ``E_full_mask``: ``[..., 32]``

    The global base additionally consumes the ten pooled keys documented by
    :class:`NativeHierarchyPairScorer`.  Neither set branch has a reaction-only
    or enzyme-only output path: its scalar is computed only from a normalized
    elementwise R x E interaction.
    """

    SET_REQUIRED_KEYS = (
        "R_atom_tokens",
        "R_atom_mask",
        "R_component_tokens",
        "R_component_mask",
        "E_res_tokens",
        "E_res_mask",
        "E_pair_rep",
        "E_context_tokens",
        "E_context_mask",
    )
    REQUIRED_KEYS = tuple(dict.fromkeys((*NativeHierarchyPairScorer.REQUIRED_KEYS, *SET_REQUIRED_KEYS)))
    SET_KEY_DIMS = {
        "R_atom_tokens": "[..., A, 779 or 1291]",
        "R_atom_mask": "[..., A]",
        "R_bonded_pair_mean": "[..., A, 512] (optional)",
        "R_component_tokens": "[..., K, 1284]",
        "R_component_mask": "[..., K]",
        "E_res_tokens": "[..., 32, 1030]",
        "E_res_mask": "[..., 32]",
        "E_pair_rep": "[..., 32, 32, 5]",
        "E_context_tokens": "[..., 16, 1030]",
        "E_context_mask": "[..., 16]",
    }

    MAX_SITE_RESIDUES = 32
    MAX_CONTEXT_TOKENS = 16
    MAX_FULL_SEQUENCE_TOKENS = 32
    def __init__(
        self,
        *,
        r_global_dim: int = 768,
        r_atom_dim: int = 768,
        r_pair_dim: int = 512,
        r_meta_dim: int = 10,
        e_global_dim: int = 1024,
        r_atom_token_dim: int = 779,
        r_atom_pair_dim: int = 0,
        r_bonded_pair_dim: int = 0,
        r_component_token_dim: int = 1284,
        e_res_token_dim: int = 1030,
        e_pair_dim: int = 5,
        e_context_token_dim: int = 1030,
        e_structure_meta_dim: int = 46,
        e_full_token_dim: int = 0,
        rank: int = 96,
        global_rank: int = 128,
        hidden_dim: int = 128,
        num_heads: int = 4,
        dropout: float = 0.05,
        residual_limit: float = 2.0,
        full_sequence_residual_limit: float = 0.5,
        temperature: float = 1.0,
    ) -> None:
        super().__init__()
        rank = int(rank)
        num_heads = int(num_heads)
        if rank <= 0 or num_heads <= 0 or rank % num_heads != 0:
            raise ValueError(f"rank={rank} must be positive and divisible by num_heads={num_heads}")
        if (
            residual_limit <= 0.0
            or full_sequence_residual_limit <= 0.0
            or temperature <= 0.0
        ):
            raise ValueError("residual limits and temperature must be positive")

        self.rank = rank
        self.num_heads = num_heads
        self.head_dim = rank // num_heads
        self.dropout = float(dropout)
        self.residual_limit = float(residual_limit)
        self.full_sequence_residual_limit = float(full_sequence_residual_limit)
        self.temperature = float(temperature)

        self.global_base = NativeHierarchyPairScorer(
            r_global_dim=r_global_dim,
            r_atom_dim=r_atom_dim,
            r_pair_dim=r_pair_dim,
            r_meta_dim=r_meta_dim,
            e_global_dim=e_global_dim,
            e_structure_meta_dim=e_structure_meta_dim,
            rank=int(global_rank),
            hidden_dim=int(hidden_dim),
            dropout=dropout,
        )

        self.r_atom_dim = int(r_atom_dim)
        self.r_atom_pair_dim = int(r_atom_pair_dim)
        self.r_bonded_pair_dim = int(r_bonded_pair_dim)
        self.r_pair_dim = int(r_pair_dim)
        self.e_global_dim = int(e_global_dim)
        self.e_full_token_dim = int(e_full_token_dim)
        self.use_full_sequence = self.e_full_token_dim > 0

        # Project pretrained representations and low-dimensional metadata
        # separately, then combine them additively.  A single LayerNorm over the
        # concatenation would make the 4--11 metadata fields nearly invisible
        # beside 768--1024 representation dimensions.
        self.atom_rep_proj = self._projector(r_atom_dim, rank)
        if self.r_atom_pair_dim > 0:
            self.atom_pair_proj = self._projector(self.r_atom_pair_dim, rank)
            self.atom_pair_residual_scale = nn.Parameter(torch.zeros(()))
        if self.r_bonded_pair_dim > 0:
            self.bonded_pair_proj = self._projector(self.r_bonded_pair_dim, rank)
            self.bonded_pair_residual_scale = nn.Parameter(torch.zeros(()))
        self.atom_meta_proj = self._projector(
            r_atom_token_dim - r_atom_dim - self.r_atom_pair_dim, rank
        )
        self.atom_merge_norm = nn.LayerNorm(rank)

        self.component_atom_proj = self._projector(r_atom_dim, rank)
        self.component_pair_proj = self._projector(r_pair_dim, rank)
        self.component_meta_proj = self._projector(
            r_component_token_dim - r_atom_dim - r_pair_dim, rank
        )
        self.component_merge_norm = nn.LayerNorm(rank)

        self.context_rep_proj = self._projector(e_global_dim, rank)
        self.context_meta_proj = self._projector(
            e_context_token_dim - e_global_dim, rank
        )
        self.context_merge_norm = nn.LayerNorm(rank)

        self.residue_rep_proj = self._projector(e_global_dim, rank)
        self.residue_meta_proj = self._projector(
            e_res_token_dim - e_global_dim, rank
        )
        self.residue_merge_norm = nn.LayerNorm(rank)

        self.residue_attn_norm = nn.LayerNorm(rank)
        self.residue_qkv = nn.Linear(rank, 3 * rank, bias=False)
        self.residue_pair_norm = nn.LayerNorm(e_pair_dim)
        self.residue_pair_bias = nn.Linear(e_pair_dim, num_heads, bias=False)
        self.residue_attn_out = nn.Linear(rank, rank, bias=False)

        self.atom_site_head = self._interaction_head(rank, hidden_dim, dropout)
        self.component_context_head = self._interaction_head(rank, hidden_dim, dropout)
        self.residual_channel_scale = nn.Parameter(torch.ones(2))

        if self.use_full_sequence:
            self.full_sequence_proj = self._projector(self.e_full_token_dim, rank)
            self.full_global_proj = self._projector(r_global_dim, rank)
            self.component_full_head = self._interaction_head(rank, hidden_dim, dropout)
            self.global_full_head = self._interaction_head(rank, hidden_dim, dropout)
            self.full_sequence_channel_scale = nn.Parameter(torch.ones(2))

        nn.init.normal_(self.atom_site_head[-1].weight, std=0.02)
        nn.init.normal_(self.component_context_head[-1].weight, std=0.02)
        if self.use_full_sequence:
            nn.init.normal_(self.component_full_head[-1].weight, std=1.0e-3)
            nn.init.normal_(self.global_full_head[-1].weight, std=1.0e-3)

    @staticmethod
    def _projector(input_dim: int, output_dim: int) -> nn.Sequential:
        return nn.Sequential(
            nn.LayerNorm(int(input_dim)),
            nn.Linear(int(input_dim), int(output_dim), bias=False),
            nn.SiLU(),
            nn.LayerNorm(int(output_dim)),
        )

    @staticmethod
    def _interaction_head(rank: int, hidden_dim: int, dropout: float) -> nn.Sequential:
        return nn.Sequential(
            nn.LayerNorm(int(rank), elementwise_affine=False),
            nn.Linear(int(rank), int(hidden_dim), bias=False),
            nn.SiLU(),
            nn.Dropout(float(dropout)),
            nn.Linear(int(hidden_dim), 1, bias=False),
        )

    @staticmethod
    def _flatten_tokens(value: torch.Tensor) -> torch.Tensor:
        return value.reshape(-1, value.shape[-2], value.shape[-1])

    @staticmethod
    def _flatten_mask(value: torch.Tensor) -> torch.Tensor:
        return value.reshape(-1, value.shape[-1]).bool()

    def _refine_residues(
        self,
        residue_tokens: torch.Tensor,
        pair_rep: torch.Tensor,
        residue_mask: torch.Tensor,
    ) -> torch.Tensor:
        residue = self.residue_merge_norm(
            self.residue_rep_proj(residue_tokens[..., : self.e_global_dim])
            + self.residue_meta_proj(residue_tokens[..., self.e_global_dim :])
        )

        pair_count, residue_count, _ = residue.shape
        qkv = self.residue_qkv(self.residue_attn_norm(residue))
        qkv = qkv.reshape(
            pair_count,
            residue_count,
            3,
            self.num_heads,
            self.head_dim,
        ).permute(2, 0, 3, 1, 4)
        query, key, value = qkv.unbind(dim=0)

        pair_bias = self.residue_pair_bias(self.residue_pair_norm(pair_rep))
        pair_bias = torch.tanh(pair_bias).permute(0, 3, 1, 2).to(dtype=query.dtype)
        pair_bias = pair_bias.masked_fill(
            ~residue_mask[:, None, None, :],
            torch.finfo(query.dtype).min,
        )
        attended = F.scaled_dot_product_attention(
            query,
            key,
            value,
            attn_mask=pair_bias,
            dropout_p=self.dropout if self.training else 0.0,
        )
        attended = attended.transpose(1, 2).reshape(pair_count, residue_count, self.rank)
        residue = residue + self.residue_attn_out(attended)
        return residue * residue_mask.unsqueeze(-1).to(dtype=residue.dtype)

    @staticmethod
    def _match_sets(
        left: torch.Tensor,
        left_mask: torch.Tensor,
        right: torch.Tensor,
        right_mask: torch.Tensor,
        head: nn.Module,
    ) -> torch.Tensor:
        left_unit = F.normalize(left.float(), dim=-1).to(dtype=left.dtype)
        right_unit = F.normalize(right.float(), dim=-1).to(dtype=right.dtype)
        similarity = torch.einsum("pld,prd->plr", left_unit, right_unit)
        similarity = similarity * math.sqrt(float(left.shape[-1]))
        similarity = similarity.masked_fill(~right_mask[:, None, :], -1.0e4)
        attention = torch.softmax(similarity, dim=-1)
        attention = attention * right_mask[:, None, :].to(dtype=attention.dtype)
        attention = attention / attention.sum(dim=-1, keepdim=True).clamp_min(1.0e-6)

        matched_right = torch.einsum("plr,prd->pld", attention, right_unit)
        interaction = (left_unit * matched_right) * math.sqrt(float(left.shape[-1]))
        token_score = head(interaction).squeeze(-1)

        valid = left_mask & right_mask.any(dim=-1, keepdim=True)
        weight = valid.to(dtype=token_score.dtype)
        mean_score = (token_score * weight).sum(dim=-1) / weight.sum(dim=-1).clamp_min(1.0)
        max_score = token_score.masked_fill(~valid, torch.finfo(token_score.dtype).min).amax(dim=-1)
        max_score = torch.where(valid.any(dim=-1), max_score, torch.zeros_like(max_score))
        return 0.75 * mean_score + 0.25 * max_score

    def forward(self, features: Mapping[str, torch.Tensor]) -> torch.Tensor:
        required_keys = self.REQUIRED_KEYS
        if self.r_bonded_pair_dim > 0:
            required_keys = (*required_keys, "R_bonded_pair_mean")
        if self.use_full_sequence:
            required_keys = (*required_keys, "E_full_tokens", "E_full_mask")
        missing = [key for key in required_keys if key not in features]
        if missing:
            raise KeyError("hierarchical interaction set scorer is missing " + ", ".join(missing))

        global_score = self.global_base(features)
        prefix = features["R_atom_tokens"].shape[:-2]

        atom_tokens = self._flatten_tokens(features["R_atom_tokens"])
        atom_pair_end = self.r_atom_dim + self.r_atom_pair_dim
        atom_base = self.atom_rep_proj(atom_tokens[..., : self.r_atom_dim])
        if self.r_atom_pair_dim > 0:
            atom_base = atom_base + torch.tanh(self.atom_pair_residual_scale) * (
                self.atom_pair_proj(
                    atom_tokens[..., self.r_atom_dim : atom_pair_end]
                )
            )
        if self.r_bonded_pair_dim > 0:
            bonded_pair = self._flatten_tokens(features["R_bonded_pair_mean"])
            atom_base = atom_base + torch.tanh(self.bonded_pair_residual_scale) * (
                self.bonded_pair_proj(bonded_pair)
            )
        atom = self.atom_merge_norm(
            atom_base + self.atom_meta_proj(atom_tokens[..., atom_pair_end:])
        )
        atom_mask = self._flatten_mask(features["R_atom_mask"])

        residue_tokens = features["E_res_tokens"][..., : self.MAX_SITE_RESIDUES, :]
        residue_mask = features["E_res_mask"][..., : self.MAX_SITE_RESIDUES]
        pair_rep = features["E_pair_rep"][
            ..., : self.MAX_SITE_RESIDUES, : self.MAX_SITE_RESIDUES, :
        ]
        residue = self._refine_residues(
            self._flatten_tokens(residue_tokens),
            pair_rep.reshape(-1, pair_rep.shape[-3], pair_rep.shape[-2], pair_rep.shape[-1]),
            self._flatten_mask(residue_mask),
        )
        residue_mask_flat = self._flatten_mask(residue_mask)
        atom_site_score = self._match_sets(
            atom,
            atom_mask,
            residue,
            residue_mask_flat,
            self.atom_site_head,
        )

        component_tokens = self._flatten_tokens(features["R_component_tokens"])
        component = self.component_merge_norm(
            self.component_atom_proj(component_tokens[..., : self.r_atom_dim])
            + self.component_pair_proj(
                component_tokens[
                    ..., self.r_atom_dim : self.r_atom_dim + self.r_pair_dim
                ]
            )
            + self.component_meta_proj(
                component_tokens[..., self.r_atom_dim + self.r_pair_dim :]
            )
        )
        component_mask = self._flatten_mask(features["R_component_mask"])

        context_tokens = features["E_context_tokens"][..., : self.MAX_CONTEXT_TOKENS, :]
        context_mask = features["E_context_mask"][..., : self.MAX_CONTEXT_TOKENS]
        context_tokens = self._flatten_tokens(context_tokens)
        context = self.context_merge_norm(
            self.context_rep_proj(context_tokens[..., : self.e_global_dim])
            + self.context_meta_proj(context_tokens[..., self.e_global_dim :])
        )
        context_mask_flat = self._flatten_mask(context_mask)
        component_context_score = self._match_sets(
            component,
            component_mask,
            context,
            context_mask_flat,
            self.component_context_head,
        )

        channel_score = torch.stack((atom_site_score, component_context_score), dim=-1)
        channel_scale = F.softplus(self.residual_channel_scale).to(dtype=channel_score.dtype)
        delta = (channel_score * channel_scale).sum(dim=-1) / channel_scale.sum().clamp_min(1.0e-6)

        if self.use_full_sequence:
            full_tokens = features["E_full_tokens"][
                ..., : self.MAX_FULL_SEQUENCE_TOKENS, :
            ]
            full_mask = features["E_full_mask"][..., : self.MAX_FULL_SEQUENCE_TOKENS]
            full = self.full_sequence_proj(self._flatten_tokens(full_tokens))
            full_mask_flat = self._flatten_mask(full_mask)
            component_full_score = self._match_sets(
                component,
                component_mask,
                full,
                full_mask_flat,
                self.component_full_head,
            )

            reaction_global = self.full_global_proj(
                features["R_global"].reshape(-1, features["R_global"].shape[-1])
            ).unsqueeze(1)
            reaction_global_mask = torch.ones(
                reaction_global.shape[:-1],
                dtype=torch.bool,
                device=reaction_global.device,
            )
            global_full_score = self._match_sets(
                reaction_global,
                reaction_global_mask,
                full,
                full_mask_flat,
                self.global_full_head,
            )
            full_channel_score = torch.stack(
                (component_full_score, global_full_score), dim=-1
            )
            full_channel_scale = F.softplus(self.full_sequence_channel_scale).to(
                dtype=full_channel_score.dtype
            )
            full_delta = (
                (full_channel_score * full_channel_scale).sum(dim=-1)
                / full_channel_scale.sum().clamp_min(1.0e-6)
            )
        delta = delta.reshape(prefix)

        # Every input scale is an explicit bounded residual.  The full-sequence
        # branch therefore cannot renormalize or replace a trained set branch.
        score = global_score + self.residual_limit * torch.tanh(delta / self.temperature)
        if self.use_full_sequence:
            score = score + self.full_sequence_residual_limit * torch.tanh(
                full_delta.reshape(prefix) / self.temperature
            )
        return score


def _shape_finite_smoke() -> None:
    torch.manual_seed(7)
    batch_size, candidates, atoms, components = 2, 3, 11, 19
    residues, context_tokens = 32, 16
    leading = (batch_size, candidates)

    features: dict[str, torch.Tensor] = {
        "R_global": torch.randn(*leading, 768),
        "R_atom_pool": torch.randn(*leading, 768),
        "R_pair_pool": torch.randn(*leading, 512),
        "R_meta": torch.randn(*leading, 10),
        "E_global": torch.randn(*leading, 1024),
        "E_context_pool": torch.randn(*leading, 1024),
        "E_active_global": torch.randn(*leading, 1024),
        "E_binding_global": torch.randn(*leading, 1024),
        "E_site_pool": torch.randn(*leading, 1024),
        "E_structure_meta": torch.randn(*leading, 46),
        "R_atom_tokens": torch.randn(*leading, atoms, 1291),
        "R_atom_mask": torch.ones(*leading, atoms, dtype=torch.bool),
        "R_bonded_pair_mean": torch.randn(*leading, atoms, 512),
        "R_component_tokens": torch.randn(*leading, components, 1284),
        "R_component_mask": torch.ones(*leading, components, dtype=torch.bool),
        "E_res_tokens": torch.randn(*leading, residues, 1030),
        "E_res_mask": torch.ones(*leading, residues, dtype=torch.bool),
        "E_pair_rep": torch.randn(*leading, residues, residues, 5),
        "E_context_tokens": torch.randn(*leading, context_tokens, 1030),
        "E_context_mask": torch.ones(*leading, context_tokens, dtype=torch.bool),
        "E_full_tokens": torch.randn(*leading, 32, 1152),
        "E_full_mask": torch.ones(*leading, 32, dtype=torch.bool),
    }
    features["R_atom_mask"][0, 1, -3:] = False
    features["R_component_mask"][1, 0, -4:] = False
    features["E_res_mask"][1, 2, -5:] = False
    features["E_context_mask"][0, 2, -4:] = False

    base_model = HierarchicalInteractionSetScorer(
        rank=32,
        global_rank=32,
        hidden_dim=32,
        num_heads=4,
        dropout=0.0,
        r_atom_token_dim=1291,
        r_atom_pair_dim=512,
        e_full_token_dim=1152,
    ).eval()
    model = HierarchicalInteractionSetScorer(
        rank=32,
        global_rank=32,
        hidden_dim=32,
        num_heads=4,
        dropout=0.0,
        r_atom_token_dim=1291,
        r_atom_pair_dim=512,
        r_bonded_pair_dim=512,
        e_full_token_dim=1152,
    ).eval()
    incompatible = model.load_state_dict(base_model.state_dict(), strict=False)
    expected_missing = {
        "bonded_pair_residual_scale",
        "bonded_pair_proj.0.weight",
        "bonded_pair_proj.0.bias",
        "bonded_pair_proj.1.weight",
        "bonded_pair_proj.3.weight",
        "bonded_pair_proj.3.bias",
    }
    assert set(incompatible.missing_keys) == expected_missing, incompatible.missing_keys
    assert not incompatible.unexpected_keys, incompatible.unexpected_keys
    with torch.no_grad():
        base_score = base_model(features)
        score = model(features)
    assert score.shape == (batch_size, candidates), score.shape
    assert torch.isfinite(score).all(), score
    gate_zero_error = float((score - base_score).abs().max())
    assert gate_zero_error == 0.0, gate_zero_error
    print(
        {
            "shape": list(score.shape),
            "finite": True,
            "bonded_pair_gate_zero_max_abs_error": gate_zero_error,
        }
    )


if __name__ == "__main__":
    _shape_finite_smoke()

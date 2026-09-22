#!/usr/bin/env python3
"""Trainable enzyme encoder on top of frozen residue embeddings."""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch
from torch import nn
from torch.nn import functional as F


@dataclass
class ModelConfig:
    input_dim: int
    hidden_dim: int = 512
    num_layers: int = 4
    num_heads: int = 8
    dropout: float = 0.1
    max_len: int = 1500
    ec_classes: int = 7
    energy_channels: int = 3
    gaussian_energy_bias: bool = True
    rbf_bins: int = 16
    structure_distance_bias: bool = True
    structure_rbf_bins: int = 32


class GaussianEnergyAttention(nn.Module):
    """Self-attention with Gaussian RBF biases from energy vectors and CA distances."""

    def __init__(
        self,
        hidden_dim: int,
        num_heads: int,
        dropout: float,
        rbf_bins: int,
        structure_rbf_bins: int,
    ) -> None:
        super().__init__()
        if hidden_dim % num_heads:
            raise ValueError("hidden_dim must be divisible by num_heads")
        self.hidden_dim = hidden_dim
        self.num_heads = num_heads
        self.head_dim = hidden_dim // num_heads
        self.qkv = nn.Linear(hidden_dim, hidden_dim * 3)
        self.out = nn.Linear(hidden_dim, hidden_dim)
        self.dropout = nn.Dropout(dropout)
        centers = torch.linspace(0.0, 4.0, rbf_bins)
        self.register_buffer("rbf_centers", centers, persistent=False)
        self.rbf_width = 0.5
        self.bias_proj = nn.Linear(rbf_bins, num_heads, bias=False)
        struct_centers = torch.linspace(0.0, 40.0, structure_rbf_bins)
        self.register_buffer("structure_rbf_centers", struct_centers, persistent=False)
        self.structure_rbf_width = 2.0
        self.structure_bias_proj = nn.Linear(structure_rbf_bins, num_heads, bias=False)

    def forward(
        self,
        x: torch.Tensor,
        key_padding_mask: torch.Tensor,
        energy_residue: torch.Tensor | None = None,
        energy_mask: torch.Tensor | None = None,
        structure_coords: torch.Tensor | None = None,
        structure_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        bsz, length, _ = x.shape
        qkv = self.qkv(x).view(bsz, length, 3, self.num_heads, self.head_dim)
        q, k, v = qkv.unbind(dim=2)
        q = q.transpose(1, 2)
        k = k.transpose(1, 2)
        v = v.transpose(1, 2)
        scores = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(self.head_dim)

        if energy_residue is not None and energy_mask is not None:
            valid_energy = energy_mask.bool() & torch.isfinite(energy_residue).all(dim=-1)
            if valid_energy.any():
                clean_energy = torch.nan_to_num(energy_residue.float(), nan=0.0, posinf=0.0, neginf=0.0)
                dist = torch.cdist(clean_energy, clean_energy, p=2).clamp(max=8.0)
                rbf = torch.exp(-0.5 * ((dist.unsqueeze(-1) - self.rbf_centers) / self.rbf_width) ** 2)
                bias = self.bias_proj(rbf).permute(0, 3, 1, 2)
                pair_valid = valid_energy[:, None, :, None] & valid_energy[:, None, None, :]
                scores = scores + bias.masked_fill(~pair_valid, 0.0).to(scores.dtype)
            else:
                scores = scores + self.bias_proj.weight.sum().to(scores.dtype) * 0.0

        if structure_coords is not None and structure_mask is not None:
            struct_valid = structure_mask.bool()
            if struct_valid.any():
                active_idx = struct_valid.any(dim=1).nonzero(as_tuple=True)[0]
                active_mask = struct_valid.index_select(0, active_idx)
                max_struct_len = int(active_mask.any(dim=0).nonzero(as_tuple=True)[0].max().item()) + 1
                clean_coords = torch.nan_to_num(
                    structure_coords.index_select(0, active_idx)[:, :max_struct_len].float(),
                    nan=0.0,
                    posinf=0.0,
                    neginf=0.0,
                )
                active_mask = active_mask[:, :max_struct_len]
                ca_dist = torch.cdist(clean_coords, clean_coords, p=2).clamp(max=80.0)
                struct_rbf = torch.exp(
                    -0.5 * ((ca_dist.unsqueeze(-1) - self.structure_rbf_centers) / self.structure_rbf_width) ** 2
                )
                struct_bias = self.structure_bias_proj(struct_rbf).permute(0, 3, 1, 2)
                pair_valid = active_mask[:, None, :, None] & active_mask[:, None, None, :]
                struct_add = scores.new_zeros(scores.shape)
                struct_add[active_idx, :, :max_struct_len, :max_struct_len] = struct_bias.masked_fill(
                    ~pair_valid, 0.0
                ).to(scores.dtype)
                scores = scores + struct_add
            else:
                scores = scores + self.structure_bias_proj.weight.sum().to(scores.dtype) * 0.0

        scores = scores.masked_fill(key_padding_mask[:, None, None, :], torch.finfo(scores.dtype).min)
        attn = torch.softmax(scores, dim=-1)
        attn = self.dropout(attn)
        y = torch.matmul(attn, v).transpose(1, 2).contiguous().view(bsz, length, self.hidden_dim)
        return self.out(y)


class EncoderLayer(nn.Module):
    def __init__(self, cfg: ModelConfig) -> None:
        super().__init__()
        self.norm1 = nn.LayerNorm(cfg.hidden_dim)
        self.attn = GaussianEnergyAttention(
            cfg.hidden_dim,
            cfg.num_heads,
            cfg.dropout,
            cfg.rbf_bins,
            cfg.structure_rbf_bins,
        )
        self.norm2 = nn.LayerNorm(cfg.hidden_dim)
        self.ffn = nn.Sequential(
            nn.Linear(cfg.hidden_dim, cfg.hidden_dim * 4),
            nn.GELU(),
            nn.Dropout(cfg.dropout),
            nn.Linear(cfg.hidden_dim * 4, cfg.hidden_dim),
            nn.Dropout(cfg.dropout),
        )

    def forward(
        self,
        x: torch.Tensor,
        key_padding_mask: torch.Tensor,
        energy_residue: torch.Tensor | None,
        energy_mask: torch.Tensor | None,
        structure_coords: torch.Tensor | None,
        structure_mask: torch.Tensor | None,
    ) -> torch.Tensor:
        x = x + self.attn(self.norm1(x), key_padding_mask, energy_residue, energy_mask, structure_coords, structure_mask)
        x = x + self.ffn(self.norm2(x))
        return x


class EnzymeEncoder(nn.Module):
    def __init__(self, cfg: ModelConfig) -> None:
        super().__init__()
        self.cfg = cfg
        self.input_proj = nn.Linear(cfg.input_dim, cfg.hidden_dim)
        self.energy_proj = nn.Sequential(
            nn.Linear(cfg.energy_channels, cfg.hidden_dim),
            nn.GELU(),
            nn.Linear(cfg.hidden_dim, cfg.hidden_dim),
        )
        self.pos_embedding = nn.Embedding(cfg.max_len, cfg.hidden_dim)
        self.layers = nn.ModuleList([EncoderLayer(cfg) for _ in range(cfg.num_layers)])
        self.final_norm = nn.LayerNorm(cfg.hidden_dim)
        self.active_head = nn.Linear(cfg.hidden_dim, 1)
        self.binding_head = nn.Linear(cfg.hidden_dim, 1)
        self.ec_head = nn.Sequential(
            nn.Linear(cfg.hidden_dim, cfg.hidden_dim),
            nn.GELU(),
            nn.Dropout(cfg.dropout),
            nn.Linear(cfg.hidden_dim, cfg.ec_classes),
        )
        self.energy_residue_head = nn.Linear(cfg.hidden_dim, cfg.energy_channels)
        self.energy_global_head = nn.Linear(cfg.hidden_dim, cfg.energy_channels)

    def forward(
        self,
        residue_embeddings: torch.Tensor,
        attention_mask: torch.Tensor,
        energy_residue: torch.Tensor | None = None,
        energy_mask: torch.Tensor | None = None,
        structure_coords: torch.Tensor | None = None,
        structure_mask: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        bsz, length, _ = residue_embeddings.shape
        if length > self.cfg.max_len:
            raise ValueError(f"sequence length {length} exceeds max_len {self.cfg.max_len}")
        positions = torch.arange(length, device=residue_embeddings.device).unsqueeze(0).expand(bsz, -1)
        x = self.input_proj(residue_embeddings) + self.pos_embedding(positions)
        usable_energy = None
        usable_energy_mask = None
        if energy_residue is not None and energy_mask is not None:
            usable_energy_mask = energy_mask.bool() & attention_mask.bool()
            clean_energy = torch.nan_to_num(energy_residue, nan=0.0, posinf=0.0, neginf=0.0)
            projected_energy = self.energy_proj(clean_energy.to(x.dtype))
            x = x + projected_energy * usable_energy_mask.unsqueeze(-1).to(x.dtype)
            usable_energy = clean_energy if self.cfg.gaussian_energy_bias else None
        key_padding_mask = ~attention_mask.bool()
        usable_structure_coords = None
        usable_structure_mask = None
        if self.cfg.structure_distance_bias and structure_coords is not None and structure_mask is not None:
            usable_structure_coords = structure_coords
            usable_structure_mask = structure_mask & attention_mask.bool()
        for layer in self.layers:
            x = layer(x, key_padding_mask, usable_energy, usable_energy_mask, usable_structure_coords, usable_structure_mask)
        x = self.final_norm(x)
        pooled = (x * attention_mask.unsqueeze(-1)).sum(dim=1) / attention_mask.sum(dim=1, keepdim=True).clamp_min(1)
        return {
            "active_logits": self.active_head(x).squeeze(-1),
            "binding_logits": self.binding_head(x).squeeze(-1),
            "ec_logits": self.ec_head(pooled),
            "energy_residue": self.energy_residue_head(x),
            "energy_global": self.energy_global_head(pooled),
            "pooled": pooled,
        }


def masked_bce_with_logits(
    logits: torch.Tensor,
    targets: torch.Tensor,
    mask: torch.Tensor,
    pos_weight: float,
) -> torch.Tensor:
    if mask.sum() == 0:
        return logits.sum() * 0.0
    weights = torch.ones_like(targets)
    weights = torch.where(targets > 0.5, weights * pos_weight, weights)
    loss = F.binary_cross_entropy_with_logits(logits, targets, weight=weights, reduction="none")
    return (loss * mask).sum() / mask.sum().clamp_min(1)


def multitask_loss(outputs: dict[str, torch.Tensor], batch: dict[str, torch.Tensor], weights: dict[str, float]) -> dict[str, torch.Tensor]:
    mask = batch["attention_mask"].float()
    active_sample_mask = batch["has_active_label"].float().unsqueeze(1)
    binding_sample_mask = batch["has_binding_label"].float().unsqueeze(1)
    active_loss = masked_bce_with_logits(
        outputs["active_logits"],
        batch["active_targets"].float(),
        mask * active_sample_mask,
        pos_weight=weights.get("active_pos_weight", 20.0),
    )
    binding_loss = masked_bce_with_logits(
        outputs["binding_logits"],
        batch["binding_targets"].float(),
        mask * binding_sample_mask,
        pos_weight=weights.get("binding_pos_weight", 10.0),
    )

    ec_mask = batch["has_ec_label"].float().unsqueeze(1)
    if ec_mask.sum() > 0:
        ec_raw = F.binary_cross_entropy_with_logits(outputs["ec_logits"], batch["ec_targets"].float(), reduction="none")
        ec_loss = (ec_raw * ec_mask).sum() / (ec_mask.sum().clamp_min(1) * ec_raw.shape[1])
    else:
        ec_loss = outputs["ec_logits"].sum() * 0.0

    energy_mask = batch["has_energy"].float()
    if energy_mask.sum() > 0:
        residue_mask = mask.unsqueeze(-1) * energy_mask[:, None, None]
        eraw = F.smooth_l1_loss(outputs["energy_residue"], batch["energy_residue"].float(), reduction="none")
        energy_residue_loss = (eraw * residue_mask).sum() / residue_mask.sum().clamp_min(1)
        graw = F.smooth_l1_loss(outputs["energy_global"], batch["energy_global"].float(), reduction="none")
        energy_global_loss = (graw * energy_mask.unsqueeze(1)).sum() / energy_mask.sum().clamp_min(1)
    else:
        energy_residue_loss = outputs["energy_residue"].sum() * 0.0
        energy_global_loss = outputs["energy_global"].sum() * 0.0

    total = (
        weights.get("active", 1.0) * active_loss
        + weights.get("binding", 0.3) * binding_loss
        + weights.get("ec", 0.5) * ec_loss
        + weights.get("energy_residue", 0.1) * energy_residue_loss
        + weights.get("energy_global", 0.02) * energy_global_loss
    )
    return {
        "loss": total,
        "active_loss": active_loss.detach(),
        "binding_loss": binding_loss.detach(),
        "ec_loss": ec_loss.detach(),
        "energy_residue_loss": energy_residue_loss.detach(),
        "energy_global_loss": energy_global_loss.detach(),
    }

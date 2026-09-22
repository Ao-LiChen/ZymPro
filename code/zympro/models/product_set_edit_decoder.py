from __future__ import annotations

import torch
from torch import nn

from .product_ar_edit_decoder import AR_NUM_ACTIONS


class ProductSetEditDecoderLayer(nn.Module):
    def __init__(self, d_model: int, num_heads: int, dropout: float = 0.0, hidden_mult: float = 4.0) -> None:
        super().__init__()
        hidden_dim = max(int(d_model), int(round(float(d_model) * float(hidden_mult))))
        self.self_attn = nn.MultiheadAttention(int(d_model), int(num_heads), dropout=float(dropout), batch_first=True)
        self.cross_attn = nn.MultiheadAttention(int(d_model), int(num_heads), dropout=float(dropout), batch_first=True)
        self.ffn = nn.Sequential(
            nn.Linear(int(d_model), hidden_dim),
            nn.GELU(),
            nn.Dropout(float(dropout)),
            nn.Linear(hidden_dim, int(d_model)),
        )
        self.norm_self = nn.LayerNorm(int(d_model))
        self.norm_cross = nn.LayerNorm(int(d_model))
        self.norm_ffn = nn.LayerNorm(int(d_model))
        self.dropout = nn.Dropout(float(dropout))

    def forward(
        self,
        slots: torch.Tensor,
        memory: torch.Tensor,
        *,
        memory_key_padding_mask: torch.Tensor,
    ) -> torch.Tensor:
        y = self.norm_self(slots)
        y, _ = self.self_attn(y, y, y, need_weights=False)
        slots = slots + self.dropout(y)
        y = self.norm_cross(slots)
        y, _ = self.cross_attn(
            y,
            memory,
            memory,
            key_padding_mask=memory_key_padding_mask,
            need_weights=False,
        )
        slots = slots + self.dropout(y)
        return slots + self.dropout(self.ffn(self.norm_ffn(slots)))


class ProductSetEditDecoder(nn.Module):
    """DETR-style parallel edit-set decoder.

    Action class 0 is the empty/no-edit slot. Classes 1..6 reuse Product AR action ids.
    """

    def __init__(
        self,
        *,
        d_model: int,
        d_pair: int,
        num_slots: int = 16,
        num_layers: int = 3,
        num_heads: int = 8,
        dropout: float = 0.05,
        hidden_mult: float = 4.0,
        num_value_classes: int = 9,
    ) -> None:
        super().__init__()
        self.num_slots = int(num_slots)
        self.num_value_classes = int(num_value_classes)
        self.query_embed = nn.Embedding(self.num_slots, int(d_model))
        self.global_proj = nn.Sequential(nn.LayerNorm(int(d_model)), nn.Linear(int(d_model), int(d_model)))
        self.pair_to_atom_memory = nn.Sequential(
            nn.LayerNorm(int(d_pair)),
            nn.Linear(int(d_pair), int(d_model)),
            nn.GELU(),
            nn.Linear(int(d_model), int(d_model)),
        )
        self.layers = nn.ModuleList(
            [
                ProductSetEditDecoderLayer(
                    d_model=int(d_model),
                    num_heads=int(num_heads),
                    dropout=float(dropout),
                    hidden_mult=float(hidden_mult),
                )
                for _ in range(int(num_layers))
            ]
        )
        self.slot_norm = nn.LayerNorm(int(d_model))
        self.action_head = nn.Linear(int(d_model), int(AR_NUM_ACTIONS))
        self.value_head = nn.Linear(int(d_model), self.num_value_classes)
        self.slot_atom_proj = nn.Linear(int(d_model), int(d_model), bias=False)
        self.atom_key_proj = nn.Linear(int(d_model), int(d_model), bias=False)
        self.slot_pair_proj = nn.Linear(int(d_model), int(d_pair), bias=False)
        self.pair_key_proj = nn.Linear(int(d_pair), int(d_pair), bias=False)

    def _memory_with_pair_summary(
        self,
        atom_memory: torch.Tensor,
        atom_mask: torch.Tensor,
        pair_memory: torch.Tensor,
    ) -> torch.Tensor:
        mask = atom_mask.to(device=atom_memory.device).bool()
        pair = pair_memory.to(device=atom_memory.device, dtype=atom_memory.dtype)
        partner_mask = mask.to(dtype=pair.dtype).unsqueeze(1).unsqueeze(-1)
        denom = partner_mask.sum(dim=2).clamp_min(1.0)
        pair_summary = (pair * partner_mask).sum(dim=2) / denom
        return atom_memory + self.pair_to_atom_memory(pair_summary)

    def forward(
        self,
        pair_memory: torch.Tensor,
        atom_memory: torch.Tensor,
        atom_mask: torch.Tensor,
        reactant_bond: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        del reactant_bond
        mask = atom_mask.to(device=atom_memory.device).bool()
        memory = self._memory_with_pair_summary(atom_memory, mask, pair_memory)
        mask_f = mask.to(dtype=memory.dtype)
        pooled = (memory * mask_f.unsqueeze(-1)).sum(dim=1) / mask_f.sum(dim=1, keepdim=True).clamp_min(1.0)
        queries = self.query_embed.weight.unsqueeze(0).expand(atom_memory.shape[0], -1, -1)
        slots = queries + self.global_proj(pooled).unsqueeze(1)
        key_padding = ~mask
        for layer in self.layers:
            slots = layer(slots, memory, memory_key_padding_mask=key_padding)
        slots = self.slot_norm(slots)
        atom_key = self.atom_key_proj(memory)
        atom_query = self.slot_atom_proj(slots)
        atom_logits = torch.einsum("bkd,bnd->bkn", atom_query, atom_key) / max(atom_query.shape[-1], 1) ** 0.5
        atom_logits = atom_logits.masked_fill(~mask.unsqueeze(1), -1.0e9)
        pair_key = self.pair_key_proj(pair_memory.to(dtype=slots.dtype))
        pair_query = self.slot_pair_proj(slots)
        pair_logits = torch.einsum("bkd,bijd->bkij", pair_query, pair_key) / max(pair_query.shape[-1], 1) ** 0.5
        pair_mask = mask.unsqueeze(1) & mask.unsqueeze(2)
        eye = torch.eye(pair_logits.shape[-1], device=pair_logits.device, dtype=torch.bool).unsqueeze(0)
        pair_mask = pair_mask & (~eye)
        pair_logits = pair_logits.masked_fill(~pair_mask.unsqueeze(1), -1.0e9)
        return {
            "product_set_action_logits": self.action_head(slots),
            "product_set_atom_logits": atom_logits,
            "product_set_pair_logits": pair_logits,
            "product_set_value_logits": self.value_head(slots),
        }

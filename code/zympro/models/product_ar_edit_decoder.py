from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Optional, Tuple

import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint as activation_checkpoint


AR_ACTION_STOP = 0
AR_ACTION_BOND = 1
AR_ACTION_CHARGE = 2
AR_ACTION_CHIRAL = 3
AR_ACTION_STEREO = 4
AR_ACTION_ATOM = 5
AR_ACTION_EXPLICIT_H = 6
AR_NUM_ACTIONS = 7


FLAT_TOKEN_BOS = 0
FLAT_TOKEN_STOP = 1
FLAT_TOKEN_BOND = 2
FLAT_TOKEN_CHARGE = 3
FLAT_TOKEN_CHIRAL = 4
FLAT_TOKEN_STEREO = 5
FLAT_TOKEN_DROP = 6
FLAT_TOKEN_EXPLICIT_H = 7
FLAT_TOKEN_ATOM_REF = 8
FLAT_TOKEN_VALUE_START = 9

FLAT_GROUP_INVALID = -1
FLAT_GROUP_ACTION = 0
FLAT_GROUP_BOND_VALUE = 1
FLAT_GROUP_CHARGE_VALUE = 2
FLAT_GROUP_CHIRAL_VALUE = 3
FLAT_GROUP_STEREO_VALUE = 4
FLAT_GROUP_ATOM_VALUE = 5
FLAT_GROUP_EXPLICIT_H_VALUE = 6

FLAT_ACTION_TOKENS = (
    FLAT_TOKEN_STOP,
    FLAT_TOKEN_BOND,
    FLAT_TOKEN_CHARGE,
    FLAT_TOKEN_CHIRAL,
    FLAT_TOKEN_STEREO,
    FLAT_TOKEN_DROP,
    FLAT_TOKEN_EXPLICIT_H,
)

FLAT_ACTION_TOKENS_NO_DROP = tuple(token for token in FLAT_ACTION_TOKENS if token != FLAT_TOKEN_DROP)


@dataclass(frozen=True)
class FlatTokenOffsets:
    bond: int
    charge: int
    chiral: int
    stereo: int
    atom: int
    explicit_h: int
    vocab_size: int


def flat_token_offsets(
    *,
    num_bond_classes: int = 5,
    num_charge_classes: int = 9,
    num_chiral_classes: int = 4,
    num_stereo_classes: int = 6,
    num_atom_value_classes: int = 2,
    num_explicit_h_classes: int = 8,
) -> FlatTokenOffsets:
    bond = FLAT_TOKEN_VALUE_START
    charge = bond + int(num_bond_classes)
    chiral = charge + int(num_charge_classes)
    stereo = chiral + int(num_chiral_classes)
    atom = stereo + int(num_stereo_classes)
    explicit_h = atom + int(num_atom_value_classes)
    vocab_size = explicit_h + int(num_explicit_h_classes)
    return FlatTokenOffsets(
        bond=bond,
        charge=charge,
        chiral=chiral,
        stereo=stereo,
        atom=atom,
        explicit_h=explicit_h,
        vocab_size=vocab_size,
    )


def flat_action_token_from_ar_action(action_type: int) -> int:
    if action_type == AR_ACTION_STOP:
        return FLAT_TOKEN_STOP
    if action_type == AR_ACTION_BOND:
        return FLAT_TOKEN_BOND
    if action_type == AR_ACTION_CHARGE:
        return FLAT_TOKEN_CHARGE
    if action_type == AR_ACTION_CHIRAL:
        return FLAT_TOKEN_CHIRAL
    if action_type == AR_ACTION_STEREO:
        return FLAT_TOKEN_STEREO
    if action_type == AR_ACTION_ATOM:
        return FLAT_TOKEN_DROP
    if action_type == AR_ACTION_EXPLICIT_H:
        return FLAT_TOKEN_EXPLICIT_H
    return FLAT_TOKEN_STOP


def flat_value_token_from_ar_action(
    action_type: int,
    value: int,
    *,
    num_bond_classes: int = 5,
    num_charge_classes: int = 9,
    num_chiral_classes: int = 4,
    num_stereo_classes: int = 6,
    num_atom_value_classes: int = 2,
    num_explicit_h_classes: int = 8,
) -> int:
    offsets = flat_token_offsets(
        num_bond_classes=num_bond_classes,
        num_charge_classes=num_charge_classes,
        num_chiral_classes=num_chiral_classes,
        num_stereo_classes=num_stereo_classes,
        num_atom_value_classes=num_atom_value_classes,
        num_explicit_h_classes=num_explicit_h_classes,
    )
    value = int(value)
    if action_type == AR_ACTION_BOND:
        return offsets.bond + max(0, min(value, num_bond_classes - 1))
    if action_type == AR_ACTION_CHARGE:
        return offsets.charge + max(0, min(value, num_charge_classes - 1))
    if action_type == AR_ACTION_CHIRAL:
        return offsets.chiral + max(0, min(value, num_chiral_classes - 1))
    if action_type == AR_ACTION_STEREO:
        return offsets.stereo + max(0, min(value, num_stereo_classes - 1))
    if action_type == AR_ACTION_ATOM:
        return offsets.atom + max(0, min(value, num_atom_value_classes - 1))
    if action_type == AR_ACTION_EXPLICIT_H:
        return offsets.explicit_h + max(0, min(value, num_explicit_h_classes - 1))
    return FLAT_TOKEN_STOP


def flat_token_to_group(
    token_id: torch.Tensor,
    *,
    num_bond_classes: int = 5,
    num_charge_classes: int = 9,
    num_chiral_classes: int = 4,
    num_stereo_classes: int = 6,
    num_atom_value_classes: int = 2,
    num_explicit_h_classes: int = 8,
) -> torch.Tensor:
    offsets = flat_token_offsets(
        num_bond_classes=num_bond_classes,
        num_charge_classes=num_charge_classes,
        num_chiral_classes=num_chiral_classes,
        num_stereo_classes=num_stereo_classes,
        num_atom_value_classes=num_atom_value_classes,
        num_explicit_h_classes=num_explicit_h_classes,
    )
    group = torch.full_like(token_id, FLAT_GROUP_INVALID)
    for action_token in FLAT_ACTION_TOKENS:
        group = torch.where(token_id == action_token, torch.full_like(group, FLAT_GROUP_ACTION), group)
    group = torch.where(
        (token_id >= offsets.bond) & (token_id < offsets.charge),
        torch.full_like(group, FLAT_GROUP_BOND_VALUE),
        group,
    )
    group = torch.where(
        (token_id >= offsets.charge) & (token_id < offsets.chiral),
        torch.full_like(group, FLAT_GROUP_CHARGE_VALUE),
        group,
    )
    group = torch.where(
        (token_id >= offsets.chiral) & (token_id < offsets.stereo),
        torch.full_like(group, FLAT_GROUP_CHIRAL_VALUE),
        group,
    )
    group = torch.where(
        (token_id >= offsets.stereo) & (token_id < offsets.atom),
        torch.full_like(group, FLAT_GROUP_STEREO_VALUE),
        group,
    )
    group = torch.where(
        (token_id >= offsets.atom) & (token_id < offsets.explicit_h),
        torch.full_like(group, FLAT_GROUP_ATOM_VALUE),
        group,
    )
    group = torch.where(
        (token_id >= offsets.explicit_h) & (token_id < offsets.vocab_size),
        torch.full_like(group, FLAT_GROUP_EXPLICIT_H_VALUE),
        group,
    )
    return group


def flat_allowed_token_mask_for_groups(
    groups: torch.Tensor,
    *,
    num_bond_classes: int = 5,
    num_charge_classes: int = 9,
    num_chiral_classes: int = 4,
    num_stereo_classes: int = 6,
    num_atom_value_classes: int = 2,
    num_explicit_h_classes: int = 8,
) -> torch.Tensor:
    offsets = flat_token_offsets(
        num_bond_classes=num_bond_classes,
        num_charge_classes=num_charge_classes,
        num_chiral_classes=num_chiral_classes,
        num_stereo_classes=num_stereo_classes,
        num_atom_value_classes=num_atom_value_classes,
        num_explicit_h_classes=num_explicit_h_classes,
    )
    mask = torch.zeros(*groups.shape, offsets.vocab_size, dtype=torch.bool, device=groups.device)
    action = groups == FLAT_GROUP_ACTION
    if action.any():
        action_ids = torch.tensor(FLAT_ACTION_TOKENS, dtype=torch.long, device=groups.device)
        mask[action.unsqueeze(-1).expand_as(mask)] = False
        flat = mask[action]
        flat[:, action_ids] = True
        mask[action] = flat

    def _range(group_id: int, start: int, end: int) -> None:
        selected = groups == group_id
        if selected.any():
            flat = mask[selected]
            flat[:, start:end] = True
            mask[selected] = flat

    _range(FLAT_GROUP_BOND_VALUE, offsets.bond, offsets.charge)
    _range(FLAT_GROUP_CHARGE_VALUE, offsets.charge, offsets.chiral)
    _range(FLAT_GROUP_CHIRAL_VALUE, offsets.chiral, offsets.stereo)
    _range(FLAT_GROUP_STEREO_VALUE, offsets.stereo, offsets.atom)
    _range(FLAT_GROUP_ATOM_VALUE, offsets.atom, offsets.explicit_h)
    _range(FLAT_GROUP_EXPLICIT_H_VALUE, offsets.explicit_h, offsets.vocab_size)
    return mask


def flat_allowed_token_mask_from_targets(
    token_id: torch.Tensor,
    is_atom: torch.Tensor,
    valid_mask: torch.Tensor,
    *,
    num_bond_classes: int = 5,
    num_charge_classes: int = 9,
    num_chiral_classes: int = 4,
    num_stereo_classes: int = 6,
    num_atom_value_classes: int = 2,
    num_explicit_h_classes: int = 8,
) -> torch.Tensor:
    groups = flat_token_to_group(
        token_id,
        num_bond_classes=num_bond_classes,
        num_charge_classes=num_charge_classes,
        num_chiral_classes=num_chiral_classes,
        num_stereo_classes=num_stereo_classes,
        num_atom_value_classes=num_atom_value_classes,
        num_explicit_h_classes=num_explicit_h_classes,
    )
    groups = torch.where(is_atom | ~valid_mask, torch.full_like(groups, FLAT_GROUP_INVALID), groups)
    return flat_allowed_token_mask_for_groups(
        groups,
        num_bond_classes=num_bond_classes,
        num_charge_classes=num_charge_classes,
        num_chiral_classes=num_chiral_classes,
        num_stereo_classes=num_stereo_classes,
        num_atom_value_classes=num_atom_value_classes,
        num_explicit_h_classes=num_explicit_h_classes,
    )


def flatten_composite_ar_labels(
    *,
    action_type: torch.Tensor,
    atom_i: torch.Tensor,
    atom_j: torch.Tensor,
    value: torch.Tensor,
    valid_mask: torch.Tensor,
    max_tokens: int,
    use_pair_tokens: bool = False,
    num_atoms: Optional[int] = None,
    num_bond_classes: int = 5,
    num_charge_classes: int = 9,
    num_chiral_classes: int = 4,
    num_stereo_classes: int = 6,
    num_atom_value_classes: int = 2,
    num_explicit_h_classes: int = 8,
    strict: bool = True,
    value_as_head: bool = False,
) -> Dict[str, torch.Tensor]:
    device = action_type.device
    batch_size = int(action_type.shape[0])
    max_tokens = int(max_tokens)
    flat_token = torch.zeros(batch_size, max_tokens, dtype=torch.long, device=device)
    flat_atom = torch.zeros(batch_size, max_tokens, dtype=torch.long, device=device)
    flat_pair = torch.zeros(batch_size, max_tokens, dtype=torch.long, device=device)
    flat_is_atom = torch.zeros(batch_size, max_tokens, dtype=torch.bool, device=device)
    flat_is_pair = torch.zeros(batch_size, max_tokens, dtype=torch.bool, device=device)
    flat_valid = torch.zeros(batch_size, max_tokens, dtype=torch.bool, device=device)
    flat_token_count = torch.zeros(batch_size, dtype=torch.long, device=device)
    flat_value = torch.zeros(batch_size, max_tokens, dtype=torch.long, device=device)
    flat_value_action = torch.zeros(batch_size, max_tokens, dtype=torch.long, device=device)
    flat_has_value = torch.zeros(batch_size, max_tokens, dtype=torch.bool, device=device)
    if num_atoms is None:
        observed = torch.cat([atom_i.reshape(-1), atom_j.reshape(-1)]).detach()
        num_atoms_int = int(observed.max().clamp_min(0).item()) + 1 if observed.numel() else 1
    else:
        num_atoms_int = max(1, int(num_atoms))

    def _append_token(b: int, pos: int, token_id: int) -> int:
        if pos >= max_tokens:
            return pos + 1
        flat_token[b, pos] = int(token_id)
        flat_valid[b, pos] = True
        return pos + 1

    def _append_atom(b: int, pos: int, atom_idx: int) -> int:
        if pos >= max_tokens:
            return pos + 1
        flat_token[b, pos] = FLAT_TOKEN_ATOM_REF
        flat_atom[b, pos] = max(0, int(atom_idx))
        flat_is_atom[b, pos] = True
        flat_valid[b, pos] = True
        return pos + 1

    def _append_pair(b: int, pos: int, atom_a: int, atom_b: int) -> int:
        if pos >= max_tokens:
            return pos + 1
        ai = max(0, min(int(atom_a), int(num_atoms_int) - 1))
        aj = max(0, min(int(atom_b), int(num_atoms_int) - 1))
        lo = min(ai, aj)
        hi = max(ai, aj)
        flat_token[b, pos] = FLAT_TOKEN_ATOM_REF
        flat_pair[b, pos] = lo * int(num_atoms_int) + hi
        flat_is_pair[b, pos] = True
        flat_valid[b, pos] = True
        return pos + 1

    def _append_value_token(b: int, pos: int, action: int, val: int) -> int:
        return _append_token(
            b,
            pos,
            flat_value_token_from_ar_action(
                action,
                val,
                num_bond_classes=num_bond_classes,
                num_charge_classes=num_charge_classes,
                num_chiral_classes=num_chiral_classes,
                num_stereo_classes=num_stereo_classes,
                num_atom_value_classes=num_atom_value_classes,
                num_explicit_h_classes=num_explicit_h_classes,
            ),
        )

    def _mark_value_head_target(b: int, pos: int, action: int, val: int) -> None:
        if not bool(value_as_head) or pos >= max_tokens:
            return
        flat_value[b, pos] = max(0, int(val))
        flat_value_action[b, pos] = int(action)
        flat_has_value[b, pos] = True

    overflow = False
    for b in range(batch_size):
        pos = 0
        pending_value: tuple[int, int] | None = None
        valid_steps = torch.nonzero(valid_mask[b].bool(), as_tuple=False).flatten()
        for step_idx in valid_steps.tolist():
            action = int(action_type[b, step_idx].item())
            ai = int(atom_i[b, step_idx].item())
            aj = int(atom_j[b, step_idx].item())
            val = int(value[b, step_idx].item())
            if pending_value is not None:
                _mark_value_head_target(b, pos, pending_value[0], pending_value[1])
                pending_value = None
            pos = _append_token(b, pos, flat_action_token_from_ar_action(action))
            if action == AR_ACTION_STOP:
                break
            if action == AR_ACTION_BOND:
                if use_pair_tokens:
                    pos = _append_pair(b, pos, ai, aj)
                else:
                    pos = _append_atom(b, pos, ai)
                    pos = _append_atom(b, pos, aj)
                if bool(value_as_head):
                    pending_value = (action, val)
                else:
                    pos = _append_value_token(b, pos, action, val)
            elif action == AR_ACTION_STEREO:
                if use_pair_tokens:
                    pos = _append_pair(b, pos, ai, aj)
                else:
                    pos = _append_atom(b, pos, ai)
                    pos = _append_atom(b, pos, aj)
                if bool(value_as_head):
                    pending_value = (action, val)
                else:
                    pos = _append_value_token(b, pos, action, val)
            elif action in (AR_ACTION_CHARGE, AR_ACTION_CHIRAL, AR_ACTION_EXPLICIT_H):
                pos = _append_atom(b, pos, ai)
                if bool(value_as_head):
                    pending_value = (action, val)
                else:
                    pos = _append_value_token(b, pos, action, val)
            elif action == AR_ACTION_ATOM:
                pos = _append_atom(b, pos, ai)
            else:
                break
        if pending_value is not None:
            _mark_value_head_target(b, pos, pending_value[0], pending_value[1])
        if pos > max_tokens:
            overflow = True
        flat_token_count[b] = min(pos, max_tokens)

    if overflow and strict:
        raise RuntimeError(
            f"Product flat AR token sequence exceeds max_tokens={max_tokens}. "
            "Increase model.product_ar_max_steps/product.product_ar_max_tokens."
        )
    return {
        "product_ar_flat_token_id": flat_token,
        "product_ar_flat_atom": flat_atom,
        "product_ar_flat_pair": flat_pair,
        "product_ar_flat_is_atom": flat_is_atom,
        "product_ar_flat_is_pair": flat_is_pair,
        "product_ar_flat_valid_mask": flat_valid,
        "product_ar_flat_token_count": flat_token_count,
        "product_ar_flat_value_target": flat_value,
        "product_ar_flat_value_action": flat_value_action,
        "product_ar_flat_has_value": flat_has_value,
        "product_ar_value_as_head": bool(value_as_head),
    }


class FlatProductARDecoderLayer(nn.Module):
    def __init__(self, d_model: int, num_heads: int, ffn_mult: float, dropout: float) -> None:
        super().__init__()
        self.self_attn = nn.MultiheadAttention(
            d_model,
            num_heads,
            dropout=dropout,
            batch_first=True,
        )
        self.cross_attn = nn.MultiheadAttention(
            d_model,
            num_heads,
            dropout=dropout,
            batch_first=True,
        )
        hidden = max(d_model, int(round(d_model * ffn_mult)))
        self.ffn = nn.Sequential(
            nn.Linear(d_model, hidden),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, d_model),
        )
        self.norm_self = nn.LayerNorm(d_model)
        self.norm_cross = nn.LayerNorm(d_model)
        self.norm_ffn = nn.LayerNorm(d_model)
        self.dropout = nn.Dropout(dropout)

    def forward(
        self,
        x: torch.Tensor,
        memory: torch.Tensor,
        *,
        causal_mask: torch.Tensor,
        memory_key_padding_mask: Optional[torch.Tensor],
    ) -> torch.Tensor:
        y = self.norm_self(x)
        y, _ = self.self_attn(y, y, y, attn_mask=causal_mask, need_weights=False)
        x = x + self.dropout(y)
        y = self.norm_cross(x)
        y, _ = self.cross_attn(
            y,
            memory,
            memory,
            key_padding_mask=memory_key_padding_mask,
            need_weights=False,
        )
        x = x + self.dropout(y)
        y = self.norm_ffn(x)
        x = x + self.dropout(self.ffn(y))
        return x


def _masked_zscore_last(values: torch.Tensor, mask: torch.Tensor, *, eps: float = 1.0e-6) -> torch.Tensor:
    """Z-score logits over the last dimension while ignoring invalid entries."""

    mask = mask.bool()
    valid = mask.to(dtype=values.dtype)
    denom = valid.sum(dim=-1, keepdim=True).clamp_min(1.0)
    safe_values = torch.where(mask, values, torch.zeros_like(values))
    mean = safe_values.sum(dim=-1, keepdim=True) / denom
    centered = torch.where(mask, values - mean, torch.zeros_like(values))
    var = (centered.square() * valid).sum(dim=-1, keepdim=True) / denom
    z = centered / torch.sqrt(var + float(eps))
    return torch.where(mask, z, values.new_full(values.shape, -1.0e9))


class ProductAREditDecoder(nn.Module):
    """Causal transformer decoder over flattened edit tokens.

    The atom positions are predicted by a pointer distribution over encoder atom
    memory. Non-atom positions are predicted by token softmax with syntax masks
    applied in the loss and beam search.
    """

    uses_flat_tokens = True

    def __init__(
        self,
        d_model: int,
        d_pair: int,
        *,
        max_steps: int = 512,
        dropout: float = 0.1,
        hidden_mult: float = 4.0,
        num_layers: int = 4,
        num_heads: int = 8,
        num_bond_classes: int = 5,
        num_charge_classes: int = 9,
        num_chiral_classes: int = 4,
        num_stereo_classes: int = 6,
        num_atom_value_classes: int = 2,
        num_explicit_h_classes: int = 8,
        activation_checkpoint: bool = False,
        scheduled_sampling_prob: float = 0.0,
        pair_pointer: bool = False,
        pair_pointer_weight: float = 1.0,
        pair_token: bool = False,
        pair_locus_prior: bool = False,
        pair_locus_prior_weight: float = 1.0,
        atom_locus_prior: bool = False,
        atom_locus_prior_weight: float = 1.0,
        pair_logit_fusion: str = "raw_sum",
        pair_dynamic_z_weight: float = 1.0,
        pair_static_z_weight: float = 1.0,
        pointer_logit_fusion: str = "raw_sum",
        pointer_dynamic_z_weight: float = 1.0,
        pointer_static_z_weight: float = 1.0,
        pointer_atom_prior_z_weight: float = 1.0,
        pair_action_bias_weight: float = 0.0,
        pair_action_bias_topk: int = 8,
        pair_action_bias_mode: str = "top1_margin",
        pair_action_bias_clamp: float = 4.0,
        pair_action_bias_targets: str = "bond",
        value_as_head: bool = False,
        **_: object,
    ) -> None:
        super().__init__()
        self.d_model = int(d_model)
        self.d_pair = int(d_pair)
        self.max_steps = int(max_steps)
        self.num_bond_classes = int(num_bond_classes)
        self.num_charge_classes = int(num_charge_classes)
        self.num_chiral_classes = int(num_chiral_classes)
        self.num_stereo_classes = int(num_stereo_classes)
        self.num_atom_value_classes = int(num_atom_value_classes)
        self.num_explicit_h_classes = int(num_explicit_h_classes)
        self.offsets = flat_token_offsets(
            num_bond_classes=self.num_bond_classes,
            num_charge_classes=self.num_charge_classes,
            num_chiral_classes=self.num_chiral_classes,
            num_stereo_classes=self.num_stereo_classes,
            num_atom_value_classes=self.num_atom_value_classes,
            num_explicit_h_classes=self.num_explicit_h_classes,
        )
        self.vocab_size = self.offsets.vocab_size
        self.activation_checkpoint = bool(activation_checkpoint)
        self.scheduled_sampling_prob = float(scheduled_sampling_prob)
        self.use_pair_pointer = bool(pair_pointer)
        self.use_pair_token = bool(pair_token)
        self.uses_flat_pair_tokens = self.use_pair_token
        self.use_pair_locus_prior = bool(pair_locus_prior)
        self.pair_locus_prior_weight = float(pair_locus_prior_weight)
        self.use_atom_locus_prior = bool(atom_locus_prior)
        self.atom_locus_prior_weight = float(atom_locus_prior_weight)
        self.pair_logit_fusion = str(pair_logit_fusion or "raw_sum").lower()
        self.pair_dynamic_z_weight = float(pair_dynamic_z_weight)
        self.pair_static_z_weight = float(pair_static_z_weight)
        self.pointer_logit_fusion = str(pointer_logit_fusion or "raw_sum").lower()
        self.pointer_dynamic_z_weight = float(pointer_dynamic_z_weight)
        self.pointer_static_z_weight = float(pointer_static_z_weight)
        self.pointer_atom_prior_z_weight = float(pointer_atom_prior_z_weight)
        self.pair_action_bias_weight = float(pair_action_bias_weight)
        self.pair_action_bias_topk = int(pair_action_bias_topk)
        self.pair_action_bias_mode = str(pair_action_bias_mode or "top1_margin")
        self.pair_action_bias_clamp = float(pair_action_bias_clamp)
        self.pair_action_bias_targets = str(pair_action_bias_targets or "bond")
        self.value_as_head = bool(value_as_head)

        self.token_emb = nn.Embedding(self.vocab_size, self.d_model)
        self.atom_ref_proj = nn.Linear(self.d_model, self.d_model)
        self.pair_ref_proj = nn.Linear(self.d_model, self.d_model)
        self.pos_emb = nn.Embedding(self.max_steps + 1, self.d_model)
        self.input_norm = nn.LayerNorm(self.d_model)
        self.pair_to_atom = nn.Sequential(
            nn.LayerNorm(self.d_pair),
            nn.Linear(self.d_pair, self.d_model),
            nn.GELU(),
            nn.Linear(self.d_model, self.d_model),
        )
        self.memory_norm = nn.LayerNorm(self.d_model)
        self.layers = nn.ModuleList(
            [
                FlatProductARDecoderLayer(
                    self.d_model,
                    num_heads=max(1, int(num_heads)),
                    ffn_mult=float(hidden_mult),
                    dropout=float(dropout),
                )
                for _ in range(max(1, int(num_layers)))
            ]
        )
        self.final_norm = nn.LayerNorm(self.d_model)
        self.token_head = nn.Linear(self.d_model, self.vocab_size)
        self.bond_value_head = (
            nn.Sequential(nn.LayerNorm(self.d_model), nn.Linear(self.d_model, self.num_bond_classes))
            if self.value_as_head
            else None
        )
        self.charge_value_head = (
            nn.Sequential(nn.LayerNorm(self.d_model), nn.Linear(self.d_model, self.num_charge_classes))
            if self.value_as_head
            else None
        )
        self.chiral_value_head = (
            nn.Sequential(nn.LayerNorm(self.d_model), nn.Linear(self.d_model, self.num_chiral_classes))
            if self.value_as_head
            else None
        )
        self.stereo_value_head = (
            nn.Sequential(nn.LayerNorm(self.d_model), nn.Linear(self.d_model, self.num_stereo_classes))
            if self.value_as_head
            else None
        )
        self.atom_value_head = (
            nn.Sequential(nn.LayerNorm(self.d_model), nn.Linear(self.d_model, self.num_atom_value_classes))
            if self.value_as_head
            else None
        )
        self.explicit_h_value_head = (
            nn.Sequential(nn.LayerNorm(self.d_model), nn.Linear(self.d_model, self.num_explicit_h_classes))
            if self.value_as_head
            else None
        )
        self.pointer_q = nn.Linear(self.d_model, self.d_model)
        self.pointer_k = nn.Linear(self.d_model, self.d_model)
        self.pair_pointer = (
            nn.Sequential(
                nn.LayerNorm(self.d_pair),
                nn.Linear(self.d_pair, self.d_model),
                nn.GELU(),
                nn.Linear(self.d_model, self.d_model),
            )
            if (self.use_pair_pointer or self.use_pair_token)
            else None
        )
        self.pair_pointer_q = (
            nn.Linear(self.d_model, self.d_model) if (self.use_pair_pointer or self.use_pair_token) else None
        )
        self.pair_locus_prior_head = (
            nn.Sequential(nn.LayerNorm(self.d_model), nn.Linear(self.d_model, 1))
            if self.use_pair_locus_prior and (self.use_pair_pointer or self.use_pair_token)
            else None
        )
        self.atom_locus_prior_head = (
            nn.Sequential(nn.LayerNorm(self.d_model), nn.Linear(self.d_model, 1))
            if self.use_atom_locus_prior
            else None
        )
        self.pair_pointer_gate = (
            nn.Parameter(torch.tensor(float(pair_pointer_weight), dtype=torch.float32))
            if self.use_pair_pointer
            else None
        )
        self.quality_head = nn.Sequential(
            nn.LayerNorm(self.d_model),
            nn.Linear(self.d_model, self.d_model),
            nn.GELU(),
            nn.Linear(self.d_model, 1),
        )

    def _memory(self, pair: torch.Tensor, atom: torch.Tensor, atom_mask: torch.Tensor) -> torch.Tensor:
        atom_mask = atom_mask.bool()
        pair_bias = self.pair_to_atom(pair)
        pair_mask = atom_mask[:, None, :].to(pair_bias.dtype)
        denom = pair_mask.sum(dim=2).clamp_min(1.0)
        pair_context = (pair_bias * pair_mask.unsqueeze(-1)).sum(dim=2) / denom.unsqueeze(-1)
        memory = self.memory_norm(atom + pair_context)
        return memory

    def _pair_pointer_memory(self, pair: torch.Tensor) -> Optional[torch.Tensor]:
        if self.pair_pointer is None:
            return None
        return self.pair_pointer(pair)

    def _pair_locus_prior_logits(self, pair_pointer_memory: Optional[torch.Tensor]) -> Optional[torch.Tensor]:
        if pair_pointer_memory is None or self.pair_locus_prior_head is None:
            return None
        logits = self.pair_locus_prior_head(pair_pointer_memory).squeeze(-1)
        return logits * float(self.pair_locus_prior_weight)

    def _atom_locus_prior_logits(self, memory: torch.Tensor) -> Optional[torch.Tensor]:
        if self.atom_locus_prior_head is None:
            return None
        logits = self.atom_locus_prior_head(memory).squeeze(-1)
        return logits * float(self.atom_locus_prior_weight)

    def _pair_action_bias_from_pair_logits(self, pair_logits_flat: Optional[torch.Tensor]) -> Optional[torch.Tensor]:
        if pair_logits_flat is None or float(self.pair_action_bias_weight) == 0.0:
            return None
        if pair_logits_flat.numel() == 0:
            return pair_logits_flat.new_zeros(pair_logits_flat.shape[:2])
        valid = pair_logits_flat > -1.0e8
        masked = pair_logits_flat.float().masked_fill(~valid, -1.0e9)
        topk_eff = max(1, min(int(self.pair_action_bias_topk), int(masked.shape[-1])))
        top_vals = masked.topk(topk_eff, dim=-1).values
        top_vals = torch.where(top_vals < -1.0e8, torch.zeros_like(top_vals), top_vals)
        mode = str(self.pair_action_bias_mode or "top1_margin").lower()
        if mode in {"max", "top1"}:
            evidence = top_vals[..., 0]
        elif mode in {"mean", "topk_mean", "avg", "average"}:
            evidence = top_vals.mean(dim=-1)
        elif mode in {"logsumexp", "lse"}:
            evidence = torch.logsumexp(masked, dim=-1)
            evidence = torch.where(valid.any(dim=-1), evidence, torch.zeros_like(evidence))
        else:
            if top_vals.shape[-1] > 1:
                evidence = top_vals[..., 0] - top_vals[..., 1:].mean(dim=-1)
            else:
                evidence = torch.zeros_like(top_vals[..., 0])
        clamp = float(self.pair_action_bias_clamp)
        if clamp > 0.0:
            evidence = evidence.clamp(min=-clamp, max=clamp)
        return evidence.to(dtype=pair_logits_flat.dtype) * float(self.pair_action_bias_weight)

    def _apply_pair_action_bias(
        self,
        token_logits: torch.Tensor,
        pair_logits_flat: Optional[torch.Tensor],
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        pair_action_bias = self._pair_action_bias_from_pair_logits(pair_logits_flat)
        if pair_action_bias is None:
            return token_logits, token_logits.new_zeros(())
        token_logits = token_logits.clone()
        targets = str(self.pair_action_bias_targets or "bond").lower()
        if targets in {"bond", "bonds", "bond_only"}:
            action_tokens = (FLAT_TOKEN_BOND,)
        elif targets in {"stereo", "stereo_only"}:
            action_tokens = (FLAT_TOKEN_STEREO,)
        else:
            action_tokens = (FLAT_TOKEN_BOND, FLAT_TOKEN_STEREO)
        for token_id in action_tokens:
            token_logits[..., int(token_id)] = token_logits[..., int(token_id)] + pair_action_bias
        return token_logits, pair_action_bias.detach().abs().mean()

    def _gather_atom_memory(
        self,
        memory: torch.Tensor,
        atom_index: torch.Tensor,
    ) -> torch.Tensor:
        index = atom_index.clamp_min(0).clamp_max(max(memory.shape[1] - 1, 0))
        gather_index = index.unsqueeze(-1).expand(-1, -1, memory.shape[-1])
        return torch.gather(memory, dim=1, index=gather_index)

    def _gather_pair_memory(
        self,
        pair_memory: torch.Tensor,
        pair_index: torch.Tensor,
    ) -> torch.Tensor:
        batch_size, num_atoms, _, dim = pair_memory.shape
        flat = pair_memory.reshape(batch_size, num_atoms * num_atoms, dim)
        index = pair_index.clamp_min(0).clamp_max(max(num_atoms * num_atoms - 1, 0))
        gather_index = index.unsqueeze(-1).expand(-1, -1, dim)
        return torch.gather(flat, dim=1, index=gather_index)

    def _input_from_targets(
        self,
        *,
        target_token: torch.Tensor,
        target_atom: torch.Tensor,
        target_is_atom: torch.Tensor,
        target_pair: Optional[torch.Tensor] = None,
        target_is_pair: Optional[torch.Tensor] = None,
        memory: torch.Tensor,
        pair_memory: Optional[torch.Tensor] = None,
        sampled_token: Optional[torch.Tensor] = None,
        sampled_atom: Optional[torch.Tensor] = None,
        sampled_is_atom: Optional[torch.Tensor] = None,
        sampled_pair: Optional[torch.Tensor] = None,
        sampled_is_pair: Optional[torch.Tensor] = None,
        use_sampled_prev: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        batch_size, steps = target_token.shape
        if target_pair is None:
            target_pair = torch.zeros_like(target_atom)
        if target_is_pair is None:
            target_is_pair = torch.zeros_like(target_is_atom)
        input_token = torch.full_like(target_token, FLAT_TOKEN_BOS)
        input_atom = torch.zeros_like(target_atom)
        input_is_atom = torch.zeros_like(target_is_atom)
        input_pair = torch.zeros_like(target_pair)
        input_is_pair = torch.zeros_like(target_is_pair)
        if steps > 1:
            prev_token = target_token[:, :-1]
            prev_atom = target_atom[:, :-1]
            prev_is_atom = target_is_atom[:, :-1]
            prev_pair = target_pair[:, :-1]
            prev_is_pair = target_is_pair[:, :-1]
            if (
                sampled_token is not None
                and sampled_atom is not None
                and sampled_is_atom is not None
                and sampled_pair is not None
                and sampled_is_pair is not None
            ):
                replace = use_sampled_prev[:, 1:] if use_sampled_prev is not None else torch.zeros_like(prev_is_atom)
                prev_token = torch.where(replace, sampled_token[:, :-1], prev_token)
                prev_atom = torch.where(replace, sampled_atom[:, :-1], prev_atom)
                prev_is_atom = torch.where(replace, sampled_is_atom[:, :-1], prev_is_atom)
                prev_pair = torch.where(replace, sampled_pair[:, :-1], prev_pair)
                prev_is_pair = torch.where(replace, sampled_is_pair[:, :-1], prev_is_pair)
            prev_is_ref = prev_is_atom | prev_is_pair
            input_token[:, 1:] = torch.where(prev_is_ref, torch.full_like(prev_token, FLAT_TOKEN_ATOM_REF), prev_token)
            input_atom[:, 1:] = prev_atom
            input_is_atom[:, 1:] = prev_is_atom
            input_pair[:, 1:] = prev_pair
            input_is_pair[:, 1:] = prev_is_pair
        x = self.token_emb(input_token.clamp_min(0).clamp_max(self.vocab_size - 1))
        atom_ref = self.atom_ref_proj(self._gather_atom_memory(memory, input_atom))
        x = torch.where(input_is_atom.unsqueeze(-1), x + atom_ref, x)
        if pair_memory is not None:
            pair_ref = self.pair_ref_proj(self._gather_pair_memory(pair_memory, input_pair))
            x = torch.where(input_is_pair.unsqueeze(-1), x + pair_ref, x)
        pos = torch.arange(steps, device=x.device).unsqueeze(0).expand(batch_size, steps)
        x = self.input_norm(x + self.pos_emb(pos.clamp_max(self.max_steps)))
        return x, input_token, input_atom, input_is_atom, input_pair, input_is_pair

    def _decode_from_input(
        self,
        x: torch.Tensor,
        memory: torch.Tensor,
        atom_mask: torch.Tensor,
        *,
        input_token: Optional[torch.Tensor] = None,
        input_atom: Optional[torch.Tensor] = None,
        input_is_atom: Optional[torch.Tensor] = None,
        input_pair: Optional[torch.Tensor] = None,
        input_is_pair: Optional[torch.Tensor] = None,
        pair_pointer_memory: Optional[torch.Tensor] = None,
        activation_checkpoint_enabled: Optional[bool] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, Optional[torch.Tensor], torch.Tensor, torch.Tensor, Dict[str, torch.Tensor]]:
        del input_pair, input_is_pair
        use_activation_checkpoint = (
            self.activation_checkpoint if activation_checkpoint_enabled is None else bool(activation_checkpoint_enabled)
        )
        steps = x.shape[1]
        causal_mask = torch.triu(
            torch.ones(steps, steps, dtype=torch.bool, device=x.device),
            diagonal=1,
        )
        memory_key_padding_mask = ~atom_mask.bool()
        for layer in self.layers:
            if use_activation_checkpoint and self.training and torch.is_grad_enabled():
                def _layer_forward(inp: torch.Tensor, mem: torch.Tensor) -> torch.Tensor:
                    return layer(
                        inp,
                        mem,
                        causal_mask=causal_mask,
                        memory_key_padding_mask=memory_key_padding_mask,
                    )

                x = activation_checkpoint(_layer_forward, x, memory, use_reentrant=False)
            else:
                x = layer(
                    x,
                    memory,
                    causal_mask=causal_mask,
                    memory_key_padding_mask=memory_key_padding_mask,
                )
        hidden = self.final_norm(x)
        token_logits = self.token_head(hidden)
        pointer_q = self.pointer_q(hidden)
        pointer_k = self.pointer_k(memory)
        atom_valid = atom_mask.bool().unsqueeze(1)
        pointer_dynamic_logits = torch.einsum("btd,bnd->btn", pointer_q, pointer_k) / (self.d_model ** 0.5)
        atom_prior = self._atom_locus_prior_logits(memory)
        pointer_biased_logits = self._apply_pair_pointer_bias(
            pointer_dynamic_logits,
            hidden,
            atom_mask,
            input_token=input_token,
            input_atom=input_atom,
            input_is_atom=input_is_atom,
            pair_pointer_memory=pair_pointer_memory,
        )
        pointer_bias_logits = pointer_biased_logits - pointer_dynamic_logits
        if self.pointer_logit_fusion in {"component_zscore", "weighted_zscore", "zscore"}:
            pointer_parts = (
                float(self.pointer_dynamic_z_weight) * _masked_zscore_last(pointer_dynamic_logits, atom_valid)
                + float(self.pointer_static_z_weight) * _masked_zscore_last(pointer_bias_logits, atom_valid)
            )
            if atom_prior is not None and float(self.pointer_atom_prior_z_weight) != 0.0:
                pointer_parts = pointer_parts + float(self.pointer_atom_prior_z_weight) * _masked_zscore_last(
                    atom_prior.unsqueeze(1).expand_as(pointer_dynamic_logits),
                    atom_valid.expand_as(pointer_dynamic_logits),
                )
            pointer_logits = pointer_parts.masked_fill(~atom_valid, -1.0e9)
        else:
            if atom_prior is not None:
                pointer_biased_logits = pointer_biased_logits + atom_prior.unsqueeze(1)
            pointer_logits = pointer_biased_logits.masked_fill(~atom_valid, -1.0e9)
        pointer_dynamic_logits = pointer_dynamic_logits.masked_fill(~atom_valid, -1.0e9)
        pointer_bias_logits = pointer_bias_logits.masked_fill(~atom_valid, 0.0)
        aux: Dict[str, torch.Tensor] = {
            "pointer_dynamic_logits": pointer_dynamic_logits,
            "pointer_pair_bias_logits": pointer_bias_logits,
        }
        if self.value_as_head:
            if self.bond_value_head is not None:
                aux["bond_value_logits"] = self.bond_value_head(hidden)
            if self.charge_value_head is not None:
                aux["charge_value_logits"] = self.charge_value_head(hidden)
            if self.chiral_value_head is not None:
                aux["chiral_value_logits"] = self.chiral_value_head(hidden)
            if self.stereo_value_head is not None:
                aux["stereo_value_logits"] = self.stereo_value_head(hidden)
            if self.atom_value_head is not None:
                aux["atom_value_logits"] = self.atom_value_head(hidden)
            if self.explicit_h_value_head is not None:
                aux["explicit_h_value_logits"] = self.explicit_h_value_head(hidden)
        if atom_prior is not None:
            aux["pointer_atom_prior_logits"] = atom_prior.masked_fill(~atom_mask.bool(), -1.0e9)
        pair_logits_flat: Optional[torch.Tensor] = None
        if self.use_pair_token and pair_pointer_memory is not None and self.pair_pointer_q is not None:
            pair_q = self.pair_pointer_q(hidden)
            pair_dynamic_logits = torch.einsum("btd,bijd->btij", pair_q, pair_pointer_memory) / (self.d_model ** 0.5)
            pair_prior = self._pair_locus_prior_logits(pair_pointer_memory)
            atom_mask_b = atom_mask.bool()
            valid_pair = atom_mask_b[:, :, None] & atom_mask_b[:, None, :]
            num_atoms = int(atom_mask_b.shape[1])
            upper = torch.triu(
                torch.ones((num_atoms, num_atoms), dtype=torch.bool, device=atom_mask_b.device),
                diagonal=1,
            ).view(1, num_atoms, num_atoms)
            pair_valid = (valid_pair & upper).unsqueeze(1)
            pair_dynamic_logits = pair_dynamic_logits.masked_fill(~pair_valid, -1.0e9)
            if pair_prior is None:
                pair_prior_expanded = pair_dynamic_logits.new_zeros(
                    pair_dynamic_logits.shape[0],
                    pair_dynamic_logits.shape[2],
                    pair_dynamic_logits.shape[3],
                )
            else:
                pair_prior_expanded = pair_prior
            pair_prior_expanded = pair_prior_expanded.masked_fill(~(valid_pair & upper), -1.0e9)
            if self.pair_logit_fusion in {"component_zscore", "weighted_zscore", "zscore"}:
                pair_logits = (
                    float(self.pair_dynamic_z_weight) * _masked_zscore_last(pair_dynamic_logits, pair_valid)
                    + float(self.pair_static_z_weight)
                    * _masked_zscore_last(pair_prior_expanded.unsqueeze(1).expand_as(pair_dynamic_logits), pair_valid)
                ).masked_fill(~pair_valid, -1.0e9)
            else:
                pair_logits = pair_dynamic_logits
                if pair_prior is not None:
                    pair_logits = pair_logits + pair_prior.unsqueeze(1)
                pair_logits = pair_logits.masked_fill(~pair_valid, -1.0e9)
            pair_logits_flat = pair_logits.reshape(pair_logits.shape[0], pair_logits.shape[1], num_atoms * num_atoms)
            aux["pair_dynamic_logits"] = pair_dynamic_logits.reshape(
                pair_dynamic_logits.shape[0],
                pair_dynamic_logits.shape[1],
                num_atoms * num_atoms,
            )
            aux["pair_static_logits"] = pair_prior_expanded.reshape(
                pair_prior_expanded.shape[0],
                num_atoms * num_atoms,
            )
        token_logits, pair_action_bias_mean = self._apply_pair_action_bias(token_logits, pair_logits_flat)
        quality_logits = self.quality_head(hidden[:, -1]).squeeze(-1)
        return token_logits, pointer_logits, pair_logits_flat, quality_logits, pair_action_bias_mean, aux

    def _apply_pair_pointer_bias(
        self,
        pointer_logits: torch.Tensor,
        hidden: torch.Tensor,
        atom_mask: torch.Tensor,
        *,
        input_token: Optional[torch.Tensor],
        input_atom: Optional[torch.Tensor],
        input_is_atom: Optional[torch.Tensor],
        pair_pointer_memory: Optional[torch.Tensor],
    ) -> torch.Tensor:
        if (
            pair_pointer_memory is None
            or self.pair_pointer_q is None
            or self.pair_pointer_gate is None
            or input_token is None
            or input_atom is None
            or input_is_atom is None
        ):
            return pointer_logits
        if pointer_logits.shape[:2] != input_token.shape:
            return pointer_logits
        atom_mask_b = atom_mask.bool()
        pair_q = self.pair_pointer_q(hidden)
        pair_logits = torch.einsum("btd,bijd->btij", pair_q, pair_pointer_memory) / (self.d_model ** 0.5)
        valid_pair = atom_mask_b[:, :, None] & atom_mask_b[:, None, :]
        num_atoms = int(atom_mask_b.shape[1])
        eye = torch.eye(num_atoms, dtype=torch.bool, device=atom_mask_b.device).view(1, num_atoms, num_atoms)
        pair_logits = pair_logits.masked_fill(~valid_pair.unsqueeze(1), -1.0e9)
        pair_logits = pair_logits.masked_fill(eye.unsqueeze(1), -1.0e9)
        pair_logits = pair_logits * self.pair_pointer_gate.to(dtype=pair_logits.dtype)

        pair_action_input = (input_token == FLAT_TOKEN_BOND) | (input_token == FLAT_TOKEN_STEREO)
        first_bias = pair_logits.max(dim=-1).values
        first_bias = torch.where(first_bias < -1.0e8, torch.zeros_like(first_bias), first_bias)
        pointer_logits = torch.where(pair_action_input.unsqueeze(-1), pointer_logits + first_bias, pointer_logits)

        prev_input_token = torch.full_like(input_token, FLAT_TOKEN_BOS)
        if input_token.shape[1] > 1:
            prev_input_token[:, 1:] = input_token[:, :-1]
        second_pair_action = input_is_atom & (
            (prev_input_token == FLAT_TOKEN_BOND) | (prev_input_token == FLAT_TOKEN_STEREO)
        )
        anchor = input_atom.clamp_min(0).clamp_max(max(pair_logits.shape[2] - 1, 0))
        gather_index = anchor.view(anchor.shape[0], anchor.shape[1], 1, 1).expand(-1, -1, 1, pair_logits.shape[-1])
        second_bias = torch.gather(pair_logits, dim=2, index=gather_index).squeeze(2)
        second_bias = torch.where(second_bias < -1.0e8, torch.zeros_like(second_bias), second_bias)
        pointer_logits = torch.where(second_pair_action.unsqueeze(-1), pointer_logits + second_bias, pointer_logits)
        return pointer_logits

    def _sample_teacher_predictions(
        self,
        token_logits: torch.Tensor,
        pointer_logits: torch.Tensor,
        pair_logits: Optional[torch.Tensor],
        *,
        target_token: torch.Tensor,
        target_is_atom: torch.Tensor,
        target_is_pair: torch.Tensor,
        valid_mask: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        allowed = flat_allowed_token_mask_from_targets(
            target_token,
            target_is_atom | target_is_pair,
            valid_mask,
            num_bond_classes=self.num_bond_classes,
            num_charge_classes=self.num_charge_classes,
            num_chiral_classes=self.num_chiral_classes,
            num_stereo_classes=self.num_stereo_classes,
            num_atom_value_classes=self.num_atom_value_classes,
            num_explicit_h_classes=self.num_explicit_h_classes,
        )
        masked_token_logits = token_logits.masked_fill(~allowed, -1.0e9)
        sampled_token = masked_token_logits.argmax(dim=-1)
        sampled_atom = pointer_logits.argmax(dim=-1)
        if pair_logits is None:
            sampled_pair = torch.zeros_like(sampled_atom)
        else:
            sampled_pair = pair_logits.argmax(dim=-1)
        sampled_is_atom = target_is_atom.clone()
        sampled_is_pair = target_is_pair.clone()
        sampled_is_ref = sampled_is_atom | sampled_is_pair
        sampled_token = torch.where(sampled_is_ref, torch.full_like(sampled_token, FLAT_TOKEN_ATOM_REF), sampled_token)
        return sampled_token, sampled_atom, sampled_is_atom, sampled_pair, sampled_is_pair

    def forward(
        self,
        pair: torch.Tensor,
        atom: torch.Tensor,
        atom_mask: torch.Tensor,
        *,
        reactant_bond: Optional[torch.Tensor] = None,
        reactant_charge: Optional[torch.Tensor] = None,
        teacher_action_type: Optional[torch.Tensor] = None,
        teacher_atom_i: Optional[torch.Tensor] = None,
        teacher_atom_j: Optional[torch.Tensor] = None,
        teacher_value: Optional[torch.Tensor] = None,
        teacher_valid_mask: Optional[torch.Tensor] = None,
        teacher_flat_token_id: Optional[torch.Tensor] = None,
        teacher_flat_atom: Optional[torch.Tensor] = None,
        teacher_flat_is_atom: Optional[torch.Tensor] = None,
        teacher_flat_pair: Optional[torch.Tensor] = None,
        teacher_flat_is_pair: Optional[torch.Tensor] = None,
        teacher_flat_valid_mask: Optional[torch.Tensor] = None,
        scheduled_sampling_prob: Optional[torch.Tensor | float] = None,
    ) -> Dict[str, torch.Tensor]:
        del reactant_bond, reactant_charge
        memory = self._memory(pair, atom, atom_mask)
        pair_pointer_memory = self._pair_pointer_memory(pair)
        if teacher_flat_token_id is None and teacher_action_type is not None:
            if teacher_valid_mask is None:
                teacher_valid_mask = torch.ones_like(teacher_action_type, dtype=torch.bool)
            flat = flatten_composite_ar_labels(
                action_type=teacher_action_type,
                atom_i=teacher_atom_i,
                atom_j=teacher_atom_j,
                value=teacher_value,
                valid_mask=teacher_valid_mask,
                max_tokens=min(self.max_steps, teacher_action_type.shape[1] * 4),
                use_pair_tokens=self.use_pair_token,
                num_atoms=int(atom.shape[1]),
                num_bond_classes=self.num_bond_classes,
                num_charge_classes=self.num_charge_classes,
                num_chiral_classes=self.num_chiral_classes,
                num_stereo_classes=self.num_stereo_classes,
                num_atom_value_classes=self.num_atom_value_classes,
                num_explicit_h_classes=self.num_explicit_h_classes,
                strict=False,
                value_as_head=self.value_as_head,
            )
            teacher_flat_token_id = flat["product_ar_flat_token_id"]
            teacher_flat_atom = flat["product_ar_flat_atom"]
            teacher_flat_is_atom = flat["product_ar_flat_is_atom"]
            teacher_flat_pair = flat["product_ar_flat_pair"]
            teacher_flat_is_pair = flat["product_ar_flat_is_pair"]
            teacher_flat_valid_mask = flat["product_ar_flat_valid_mask"]

        if teacher_flat_token_id is None:
            batch_size = atom.shape[0]
            steps = 1
            target_token = torch.full((batch_size, steps), FLAT_TOKEN_STOP, dtype=torch.long, device=atom.device)
            target_atom = torch.zeros(batch_size, steps, dtype=torch.long, device=atom.device)
            target_is_atom = torch.zeros(batch_size, steps, dtype=torch.bool, device=atom.device)
            target_pair = torch.zeros(batch_size, steps, dtype=torch.long, device=atom.device)
            target_is_pair = torch.zeros(batch_size, steps, dtype=torch.bool, device=atom.device)
            valid_mask = torch.zeros(batch_size, steps, dtype=torch.bool, device=atom.device)
        else:
            steps = min(int(teacher_flat_token_id.shape[1]), self.max_steps)
            target_token = teacher_flat_token_id[:, :steps].long()
            target_atom = teacher_flat_atom[:, :steps].long()
            target_is_atom = teacher_flat_is_atom[:, :steps].bool()
            if teacher_flat_pair is None:
                target_pair = torch.zeros_like(target_atom)
            else:
                target_pair = teacher_flat_pair[:, :steps].long()
            if teacher_flat_is_pair is None:
                target_is_pair = torch.zeros_like(target_is_atom)
            else:
                target_is_pair = teacher_flat_is_pair[:, :steps].bool()
            valid_mask = teacher_flat_valid_mask[:, :steps].bool()

        if isinstance(scheduled_sampling_prob, torch.Tensor):
            ss_prob = float(scheduled_sampling_prob.detach().float().mean().item())
        elif scheduled_sampling_prob is None:
            ss_prob = self.scheduled_sampling_prob
        else:
            ss_prob = float(scheduled_sampling_prob)
        ss_prob = max(0.0, min(1.0, ss_prob))

        sampled_token = sampled_atom = sampled_is_atom = sampled_pair = sampled_is_pair = use_sampled_prev = None
        if self.training and ss_prob > 0.0 and teacher_flat_token_id is not None and target_token.shape[1] > 1:
            with torch.no_grad():
                sample_memory = memory.detach()
                sample_pair_pointer_memory = (
                    pair_pointer_memory.detach() if pair_pointer_memory is not None else None
                )
                x_gold, gold_input_token, gold_input_atom, gold_input_is_atom, gold_input_pair, gold_input_is_pair = self._input_from_targets(
                    target_token=target_token,
                    target_atom=target_atom,
                    target_is_atom=target_is_atom,
                    target_pair=target_pair,
                    target_is_pair=target_is_pair,
                    memory=sample_memory,
                    pair_memory=sample_pair_pointer_memory,
                )
                token_logits_gold, pointer_logits_gold, pair_logits_gold, _, _, _ = self._decode_from_input(
                    x_gold,
                    sample_memory,
                    atom_mask,
                    input_token=gold_input_token,
                    input_atom=gold_input_atom,
                    input_is_atom=gold_input_is_atom,
                    input_pair=gold_input_pair,
                    input_is_pair=gold_input_is_pair,
                    pair_pointer_memory=sample_pair_pointer_memory,
                    activation_checkpoint_enabled=False,
                )
                sampled_token, sampled_atom, sampled_is_atom, sampled_pair, sampled_is_pair = self._sample_teacher_predictions(
                    token_logits_gold,
                    pointer_logits_gold,
                    pair_logits_gold,
                    target_token=target_token,
                    target_is_atom=target_is_atom,
                    target_is_pair=target_is_pair,
                    valid_mask=valid_mask,
                )
            use_sampled_prev = torch.zeros_like(valid_mask)
            if target_token.shape[1] > 1:
                rand = torch.rand_like(valid_mask[:, :-1].float()) < ss_prob
                use_sampled_prev[:, 1:] = rand & valid_mask[:, :-1]

        x, input_token, input_atom, input_is_atom, input_pair, input_is_pair = self._input_from_targets(
            target_token=target_token,
            target_atom=target_atom,
            target_is_atom=target_is_atom,
            target_pair=target_pair,
            target_is_pair=target_is_pair,
            memory=memory,
            pair_memory=pair_pointer_memory,
            sampled_token=sampled_token,
            sampled_atom=sampled_atom,
            sampled_is_atom=sampled_is_atom,
            sampled_pair=sampled_pair,
            sampled_is_pair=sampled_is_pair,
            use_sampled_prev=use_sampled_prev,
        )
        token_logits, pointer_logits, pair_logits, quality_logits, pair_action_bias_mean, logit_aux = self._decode_from_input(
            x,
            memory,
            atom_mask,
            input_token=input_token,
            input_atom=input_atom,
            input_is_atom=input_is_atom,
            input_pair=input_pair,
            input_is_pair=input_is_pair,
            pair_pointer_memory=pair_pointer_memory,
            activation_checkpoint_enabled=not (self.training and ss_prob > 0.0),
        )
        ss_tensor = torch.tensor(ss_prob, dtype=token_logits.dtype, device=token_logits.device)
        out = {
            "product_ar_flat_token_logits": token_logits,
            "product_ar_flat_atom_pointer_logits": pointer_logits,
            "product_ar_flat_atom_pointer_dynamic_logits": logit_aux["pointer_dynamic_logits"],
            "product_ar_flat_atom_pointer_pair_bias_logits": logit_aux["pointer_pair_bias_logits"],
            "product_ar_quality_logits": quality_logits,
            "product_ar_scheduled_sampling_prob": ss_tensor,
            "product_ar_decoder_input_token": input_token,
            "product_ar_decoder_input_is_atom": input_is_atom,
            "product_ar_decoder_input_is_pair": input_is_pair,
            "product_ar_memory_atom_norm": memory.norm(dim=-1).mean(),
            "product_ar_pair_action_bias_used": token_logits.detach().new_tensor(
                1.0 if float(self.pair_action_bias_weight) != 0.0 else 0.0
            ),
            "product_ar_pair_action_bias_mean": pair_action_bias_mean.detach(),
            "product_ar_pair_pointer_gate": (
                self.pair_pointer_gate.detach()
                if self.pair_pointer_gate is not None
                else memory.new_tensor(0.0)
            ),
        }
        if pair_logits is not None:
            out["product_ar_flat_pair_pointer_logits"] = pair_logits
        if "pair_dynamic_logits" in logit_aux:
            out["product_ar_flat_pair_dynamic_logits"] = logit_aux["pair_dynamic_logits"]
        if "pair_static_logits" in logit_aux:
            out["product_ar_flat_pair_static_logits"] = logit_aux["pair_static_logits"]
        if "pointer_atom_prior_logits" in logit_aux:
            out["product_ar_flat_atom_pointer_atom_prior_logits"] = logit_aux["pointer_atom_prior_logits"]
            out["product_ar_atom_locus_prior_logits"] = logit_aux["pointer_atom_prior_logits"]
        if self.value_as_head:
            for name in (
                "bond_value_logits",
                "charge_value_logits",
                "chiral_value_logits",
                "stereo_value_logits",
                "atom_value_logits",
                "explicit_h_value_logits",
            ):
                if name in logit_aux:
                    out[f"product_ar_flat_{name}"] = logit_aux[name]
        pair_prior_logits = self._pair_locus_prior_logits(pair_pointer_memory)
        if pair_prior_logits is not None:
            out["product_ar_pair_locus_prior_logits"] = pair_prior_logits.reshape(
                pair_prior_logits.shape[0],
                pair_prior_logits.shape[1] * pair_prior_logits.shape[2],
            )
        return out

    @torch.no_grad()
    def prepare_memory(
        self,
        pair: torch.Tensor,
        atom: torch.Tensor,
        atom_mask: torch.Tensor,
    ) -> torch.Tensor:
        was_training = self.training
        self.eval()
        try:
            return self._memory(pair, atom, atom_mask)
        finally:
            self.train(was_training)

    @torch.no_grad()
    def prepare_decode_memory(
        self,
        pair: torch.Tensor,
        atom: torch.Tensor,
        atom_mask: torch.Tensor,
    ) -> Dict[str, torch.Tensor]:
        was_training = self.training
        self.eval()
        try:
            memory = self._memory(pair, atom, atom_mask)
            out: Dict[str, torch.Tensor] = {"atom": memory}
            pair_pointer_memory = self._pair_pointer_memory(pair)
            if pair_pointer_memory is not None:
                out["pair_pointer"] = pair_pointer_memory
            return out
        finally:
            self.train(was_training)

    @torch.no_grad()
    def next_logits_from_memory(
        self,
        memory: torch.Tensor | Dict[str, torch.Tensor],
        atom_mask: torch.Tensor,
        *,
        prefix_token_id: torch.Tensor,
        prefix_atom: torch.Tensor,
        prefix_is_atom: torch.Tensor,
        prefix_pair: Optional[torch.Tensor] = None,
        prefix_is_pair: Optional[torch.Tensor] = None,
        return_components: bool = False,
    ) -> Tuple[torch.Tensor, torch.Tensor, Optional[torch.Tensor]] | Tuple[
        torch.Tensor,
        torch.Tensor,
        Optional[torch.Tensor],
        Dict[str, torch.Tensor],
    ]:
        was_training = self.training
        self.eval()
        try:
            if isinstance(memory, dict):
                atom_memory = memory["atom"]
                pair_pointer_memory = memory.get("pair_pointer")
            else:
                atom_memory = memory
                pair_pointer_memory = None
            batch_size = prefix_token_id.shape[0]
            steps = int(prefix_token_id.shape[1]) + 1
            target_token = torch.zeros(batch_size, steps, dtype=torch.long, device=atom_memory.device)
            target_atom = torch.zeros(batch_size, steps, dtype=torch.long, device=atom_memory.device)
            target_is_atom = torch.zeros(batch_size, steps, dtype=torch.bool, device=atom_memory.device)
            target_pair = torch.zeros(batch_size, steps, dtype=torch.long, device=atom_memory.device)
            target_is_pair = torch.zeros(batch_size, steps, dtype=torch.bool, device=atom_memory.device)
            if steps > 1:
                target_token[:, : steps - 1] = prefix_token_id
                target_atom[:, : steps - 1] = prefix_atom
                target_is_atom[:, : steps - 1] = prefix_is_atom
                if prefix_pair is not None:
                    target_pair[:, : steps - 1] = prefix_pair
                if prefix_is_pair is not None:
                    target_is_pair[:, : steps - 1] = prefix_is_pair
            x, input_token, input_atom, input_is_atom, input_pair, input_is_pair = self._input_from_targets(
                target_token=target_token,
                target_atom=target_atom,
                target_is_atom=target_is_atom,
                target_pair=target_pair,
                target_is_pair=target_is_pair,
                memory=atom_memory,
                pair_memory=pair_pointer_memory,
            )
            token_logits, pointer_logits, pair_logits, _, _, aux = self._decode_from_input(
                x,
                atom_memory,
                atom_mask,
                input_token=input_token,
                input_atom=input_atom,
                input_is_atom=input_is_atom,
                input_pair=input_pair,
                input_is_pair=input_is_pair,
                pair_pointer_memory=pair_pointer_memory,
            )
            pair_last = pair_logits[:, -1] if pair_logits is not None else None
            if bool(return_components):
                last_aux: Dict[str, torch.Tensor] = {
                    "pointer_dynamic_logits": aux["pointer_dynamic_logits"][:, -1],
                    "pointer_pair_bias_logits": aux["pointer_pair_bias_logits"][:, -1],
                }
                if "pointer_atom_prior_logits" in aux:
                    last_aux["pointer_atom_prior_logits"] = aux["pointer_atom_prior_logits"]
                if "pair_dynamic_logits" in aux:
                    last_aux["pair_dynamic_logits"] = aux["pair_dynamic_logits"][:, -1]
                if "pair_static_logits" in aux:
                    last_aux["pair_static_logits"] = aux["pair_static_logits"]
                for name in (
                    "bond_value_logits",
                    "charge_value_logits",
                    "chiral_value_logits",
                    "stereo_value_logits",
                    "atom_value_logits",
                    "explicit_h_value_logits",
                ):
                    if name in aux:
                        last_aux[name] = aux[name][:, -1]
                return token_logits[:, -1], pointer_logits[:, -1], pair_last, last_aux
            return token_logits[:, -1], pointer_logits[:, -1], pair_last
        finally:
            self.train(was_training)

    @torch.no_grad()
    def next_logits(
        self,
        pair: torch.Tensor,
        atom: torch.Tensor,
        atom_mask: torch.Tensor,
        *,
        prefix_token_id: torch.Tensor,
        prefix_atom: torch.Tensor,
        prefix_is_atom: torch.Tensor,
        prefix_pair: Optional[torch.Tensor] = None,
        prefix_is_pair: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, Optional[torch.Tensor]]:
        memory = self.prepare_decode_memory(pair, atom, atom_mask)
        return self.next_logits_from_memory(
            memory,
            atom_mask,
            prefix_token_id=prefix_token_id,
            prefix_atom=prefix_atom,
            prefix_is_atom=prefix_is_atom,
            prefix_pair=prefix_pair,
            prefix_is_pair=prefix_is_pair,
        )

    def allowed_value_range_for_action(self, action_token: int) -> Tuple[int, int]:
        if action_token == FLAT_TOKEN_BOND:
            return self.offsets.bond, self.offsets.charge
        if action_token == FLAT_TOKEN_CHARGE:
            return self.offsets.charge, self.offsets.chiral
        if action_token == FLAT_TOKEN_CHIRAL:
            return self.offsets.chiral, self.offsets.stereo
        if action_token == FLAT_TOKEN_STEREO:
            return self.offsets.stereo, self.offsets.atom
        if action_token == FLAT_TOKEN_DROP:
            return self.offsets.atom, self.offsets.explicit_h
        if action_token == FLAT_TOKEN_EXPLICIT_H:
            return self.offsets.explicit_h, self.offsets.vocab_size
        return 0, 0

    def token_value_for_action(self, action_token: int, token_id: int) -> int:
        start, _ = self.allowed_value_range_for_action(action_token)
        return max(0, int(token_id) - int(start))

    def token_to_ar_action(self, token_id: int) -> int:
        if token_id == FLAT_TOKEN_STOP:
            return AR_ACTION_STOP
        if token_id == FLAT_TOKEN_BOND:
            return AR_ACTION_BOND
        if token_id == FLAT_TOKEN_CHARGE:
            return AR_ACTION_CHARGE
        if token_id == FLAT_TOKEN_CHIRAL:
            return AR_ACTION_CHIRAL
        if token_id == FLAT_TOKEN_STEREO:
            return AR_ACTION_STEREO
        if token_id == FLAT_TOKEN_DROP:
            return AR_ACTION_ATOM
        if token_id == FLAT_TOKEN_EXPLICIT_H:
            return AR_ACTION_EXPLICIT_H
        return AR_ACTION_STOP

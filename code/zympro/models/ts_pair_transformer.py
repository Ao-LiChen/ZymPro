from __future__ import annotations

import math

import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint as activation_checkpoint

from .symmetry import symmetrize_pair, symmetrize_zero_diagonal


REACTION_MODE_NUM_CLEAN_CLASSES = 6
REACTION_MODE_MASK_INDEX = 6
REACTION_MODE_NUM_STATES = REACTION_MODE_NUM_CLEAN_CLASSES + 1


def timestep_embedding(t: torch.Tensor, dim: int, max_period: int = 10000) -> torch.Tensor:
    half = dim // 2
    freqs = torch.exp(-math.log(max_period) * torch.arange(half, device=t.device, dtype=torch.float32) / max(half, 1))
    args = t.float().unsqueeze(1) * freqs.unsqueeze(0)
    emb = torch.cat([torch.cos(args), torch.sin(args)], dim=-1)
    if dim % 2:
        emb = F.pad(emb, (0, 1))
    return emb


class AdaLN(nn.Module):
    def __init__(self, dim: int, time_dim: int) -> None:
        super().__init__()
        self.norm = nn.LayerNorm(dim)
        self.to_scale_shift_gate = nn.Linear(time_dim, dim * 3)
        nn.init.zeros_(self.to_scale_shift_gate.weight)
        nn.init.zeros_(self.to_scale_shift_gate.bias)

    def forward(self, x: torch.Tensor, t_emb: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        scale, shift, gate = self.to_scale_shift_gate(t_emb).chunk(3, dim=-1)
        while scale.ndim < x.ndim:
            scale = scale.unsqueeze(1)
            shift = shift.unsqueeze(1)
            gate = gate.unsqueeze(1)
        y = self.norm(x) * (1.0 + scale) + shift
        return y, gate


def _init_adaln_gate(module: AdaLN, value: float) -> None:
    value = float(value or 0.0)
    if value == 0.0:
        return
    bias = module.to_scale_shift_gate.bias
    hidden = bias.shape[0] // 3
    with torch.no_grad():
        bias[2 * hidden : 3 * hidden].fill_(value)


class PairBiasedSelfAttention(nn.Module):
    def __init__(self, dim: int, d_pair: int, num_heads: int, dropout: float = 0.0) -> None:
        super().__init__()
        if dim % num_heads:
            raise ValueError("dim must be divisible by num_heads")
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.qkv = nn.Linear(dim, dim * 3)
        self.pair_bias = nn.Linear(d_pair, num_heads, bias=False)
        self.out = nn.Linear(dim, dim)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor, pair: torch.Tensor, key_mask: torch.Tensor) -> torch.Tensor:
        bsz, n, dim = x.shape
        qkv = self.qkv(x).view(bsz, n, 3, self.num_heads, self.head_dim)
        q, k, v = qkv.unbind(dim=2)
        q = q.transpose(1, 2)
        k = k.transpose(1, 2)
        v = v.transpose(1, 2)
        scores = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(self.head_dim)
        scores = scores + self.pair_bias(pair).permute(0, 3, 1, 2)
        scores = scores.masked_fill(~key_mask[:, None, None, :].bool(), torch.finfo(scores.dtype).min)
        attn = self.dropout(torch.softmax(scores, dim=-1))
        out = torch.matmul(attn, v).transpose(1, 2).contiguous().view(bsz, n, dim)
        return self.out(out)


class PairBiasedCrossAttention(nn.Module):
    def __init__(self, dim: int, d_pair: int, num_heads: int, dropout: float = 0.0) -> None:
        super().__init__()
        if dim % num_heads:
            raise ValueError("dim must be divisible by num_heads")
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.q = nn.Linear(dim, dim)
        self.kv = nn.Linear(dim, dim * 2)
        self.pair_bias = nn.Linear(d_pair, num_heads, bias=False)
        self.out = nn.Linear(dim, dim)
        self.dropout = nn.Dropout(dropout)

    def forward(self, query: torch.Tensor, memory: torch.Tensor, pair_bias: torch.Tensor, memory_mask: torch.Tensor) -> torch.Tensor:
        bsz, n, dim = query.shape
        m = memory.shape[1]
        has_memory = memory_mask.bool().any(dim=1)
        q = self.q(query).view(bsz, n, self.num_heads, self.head_dim).transpose(1, 2)
        kv = self.kv(memory).view(bsz, m, 2, self.num_heads, self.head_dim)
        k, v = kv.unbind(dim=2)
        k = k.transpose(1, 2)
        v = v.transpose(1, 2)
        scores = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(self.head_dim)
        scores = scores + self.pair_bias(pair_bias).permute(0, 3, 1, 2)
        scores = scores.masked_fill(~memory_mask[:, None, None, :].bool(), torch.finfo(scores.dtype).min)
        attn = self.dropout(torch.softmax(scores, dim=-1))
        out = torch.matmul(attn, v).transpose(1, 2).contiguous().view(bsz, n, dim)
        out = self.out(out)
        return out * has_memory[:, None, None].to(dtype=out.dtype)


class OuterProductMean(nn.Module):
    def __init__(self, dim: int, d_pair: int, hidden_dim: int | None = None) -> None:
        super().__init__()
        hidden = hidden_dim or d_pair
        self.left = nn.Linear(dim, hidden)
        self.right = nn.Linear(dim, hidden)
        self.out = nn.Linear(hidden, d_pair)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        left = self.left(x)
        right = self.right(x)
        pair = left[:, :, None, :] * right[:, None, :, :]
        return self.out(pair)


class PocketPairBias(nn.Module):
    def __init__(self, d_pair: int) -> None:
        super().__init__()
        self.proj = nn.Sequential(nn.LayerNorm(d_pair * 2), nn.Linear(d_pair * 2, d_pair), nn.GELU(), nn.Linear(d_pair, d_pair))

    def forward(self, b_re: torch.Tensor, e_mask: torch.Tensor) -> torch.Tensor:
        has_enzyme = e_mask.bool().any(dim=1)
        weights = e_mask.float()
        denom = weights.sum(dim=1, keepdim=True).clamp_min(1.0)
        pooled = (b_re * weights[:, None, :, None]).sum(dim=2) / denom[:, None, :]
        left = pooled[:, :, None, :].expand(-1, -1, pooled.shape[1], -1)
        right = pooled[:, None, :, :].expand(-1, pooled.shape[1], -1, -1)
        out = self.proj(torch.cat([left, right], dim=-1))
        return out * has_enzyme[:, None, None, None].to(dtype=out.dtype)


class TriangleMultiplicationOutgoing(nn.Module):
    def __init__(self, d_pair: int, hidden_dim: int | None = None) -> None:
        super().__init__()
        hidden = hidden_dim or d_pair
        self.norm = nn.LayerNorm(d_pair)
        self.left = nn.Linear(d_pair, hidden)
        self.right = nn.Linear(d_pair, hidden)
        self.out = nn.Linear(hidden, d_pair)
        self.gate = nn.Parameter(torch.zeros(()))

    def forward(self, pair: torch.Tensor, pair_mask: torch.Tensor | None = None) -> torch.Tensor:
        x = self.norm(pair)
        a = self.left(x)
        b = self.right(x)
        update = torch.einsum("bikc,bjkc->bijc", a, b) / math.sqrt(max(a.shape[2], 1))
        if pair_mask is not None:
            update = update * pair_mask.unsqueeze(-1).to(update.dtype)
        return pair + torch.tanh(self.gate) * self.out(update)


class TriangleMultiplicationIncoming(nn.Module):
    def __init__(self, d_pair: int, hidden_dim: int | None = None) -> None:
        super().__init__()
        hidden = hidden_dim or d_pair
        self.norm = nn.LayerNorm(d_pair)
        self.left = nn.Linear(d_pair, hidden)
        self.right = nn.Linear(d_pair, hidden)
        self.out = nn.Linear(hidden, d_pair)
        self.gate = nn.Parameter(torch.zeros(()))

    def forward(self, pair: torch.Tensor, pair_mask: torch.Tensor | None = None) -> torch.Tensor:
        x = self.norm(pair)
        a = self.left(x)
        b = self.right(x)
        update = torch.einsum("bkic,bkjc->bijc", a, b) / math.sqrt(max(a.shape[1], 1))
        if pair_mask is not None:
            update = update * pair_mask.unsqueeze(-1).to(update.dtype)
        return pair + torch.tanh(self.gate) * self.out(update)


class TriangleAttentionStartingNode(nn.Module):
    def __init__(self, d_pair: int, num_heads: int, dropout: float = 0.0) -> None:
        super().__init__()
        self.attn = nn.MultiheadAttention(d_pair, num_heads, dropout=dropout, batch_first=True)
        self.norm = nn.LayerNorm(d_pair)
        self.gate = nn.Parameter(torch.zeros(()))

    def forward(self, pair: torch.Tensor, pair_mask: torch.Tensor | None = None) -> torch.Tensor:
        bsz, n, _, c = pair.shape
        x = self.norm(pair).reshape(bsz * n, n, c)
        # Do not pass key_padding_mask here: padded pair rows can have every key
        # masked, which makes softmax return NaN. We mask the residual update
        # after attention instead.
        y, _ = self.attn(x, x, x, need_weights=False)
        y = y.reshape(bsz, n, n, c)
        if pair_mask is not None:
            y = y * pair_mask.unsqueeze(-1).to(y.dtype)
        return pair + torch.tanh(self.gate) * y


class TriangleAttentionEndingNode(nn.Module):
    def __init__(self, d_pair: int, num_heads: int, dropout: float = 0.0) -> None:
        super().__init__()
        self.start = TriangleAttentionStartingNode(d_pair, num_heads, dropout)

    def forward(self, pair: torch.Tensor, pair_mask: torch.Tensor | None = None) -> torch.Tensor:
        y = self.start(pair.transpose(1, 2), pair_mask.transpose(1, 2) if pair_mask is not None else None)
        return y.transpose(1, 2)


class PairTransition(nn.Module):
    def __init__(self, d_pair: int, dropout: float = 0.0) -> None:
        super().__init__()
        self.norm = nn.LayerNorm(d_pair)
        self.ffn = nn.Sequential(nn.Linear(d_pair, d_pair * 4), nn.GELU(), nn.Dropout(dropout), nn.Linear(d_pair * 4, d_pair))
        self.gate = nn.Parameter(torch.zeros(()))

    def forward(self, pair: torch.Tensor) -> torch.Tensor:
        return pair + torch.tanh(self.gate) * self.ffn(self.norm(pair))


class PairToAtom(nn.Module):
    def __init__(self, d_pair: int, dim: int) -> None:
        super().__init__()
        self.proj = nn.Sequential(nn.LayerNorm(d_pair), nn.Linear(d_pair, dim), nn.GELU(), nn.Linear(dim, dim))

    def forward(self, pair: torch.Tensor, pair_mask: torch.Tensor) -> torch.Tensor:
        weights = pair_mask.float()
        denom = weights.sum(dim=-1, keepdim=True).clamp_min(1.0)
        pooled = (pair * weights.unsqueeze(-1)).sum(dim=2) / denom
        return self.proj(pooled)


class TSPairBlock(nn.Module):
    def __init__(
        self,
        d_model: int,
        d_pair: int,
        num_heads: int,
        time_dim: int,
        dropout: float = 0.0,
        pair_to_atom: bool = True,
        enzyme_gate_init: float = 0.0,
        atom_cross_gate_init: float = 0.0,
    ) -> None:
        super().__init__()
        self.atom_adaln1 = AdaLN(d_model, time_dim)
        self.atom_self = PairBiasedSelfAttention(d_model, d_pair, num_heads, dropout)
        self.atom_adaln2 = AdaLN(d_model, time_dim)
        _init_adaln_gate(self.atom_adaln2, atom_cross_gate_init)
        self.atom_cross = PairBiasedCrossAttention(d_model, d_pair, num_heads, dropout)
        self.atom_norm_ff = AdaLN(d_model, time_dim)
        self.atom_ff = nn.Sequential(nn.Linear(d_model, d_model * 4), nn.GELU(), nn.Dropout(dropout), nn.Linear(d_model * 4, d_model))
        self.opm = OuterProductMean(d_model, d_pair)
        self.pocket_pair = PocketPairBias(d_pair)
        self.gate_opm = nn.Parameter(torch.zeros(()))
        self.gate_pocket = nn.Parameter(torch.zeros(()))
        if float(enzyme_gate_init or 0.0) != 0.0:
            self.gate_opm.data.fill_(float(enzyme_gate_init))
            self.gate_pocket.data.fill_(float(enzyme_gate_init))
        self.tri_out = TriangleMultiplicationOutgoing(d_pair)
        self.tri_in = TriangleMultiplicationIncoming(d_pair)
        self.tri_start = TriangleAttentionStartingNode(d_pair, num_heads, dropout)
        self.tri_end = TriangleAttentionEndingNode(d_pair, num_heads, dropout)
        self.pair_transition = PairTransition(d_pair, dropout)
        self.pair_to_atom_enabled = pair_to_atom
        self.pair_to_atom = PairToAtom(d_pair, d_model)
        self.gate_pair_to_atom = nn.Parameter(torch.zeros(()))
        if float(enzyme_gate_init or 0.0) != 0.0:
            self.gate_pair_to_atom.data.fill_(float(enzyme_gate_init))

    def forward(
        self,
        r: torch.Tensor,
        t_pair: torch.Tensor,
        e_cond: torch.Tensor,
        b_rr0: torch.Tensor,
        b_re0: torch.Tensor,
        atom_mask: torch.Tensor,
        e_mask: torch.Tensor,
        pair_mask: torch.Tensor,
        t_emb: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        b_rr_eff = b_rr0 + t_pair
        y, gate = self.atom_adaln1(r, t_emb)
        r = r + gate * self.atom_self(y, b_rr_eff, atom_mask)
        y, gate = self.atom_adaln2(r, t_emb)
        r = r + gate * self.atom_cross(y, e_cond, b_re0, e_mask)
        y, gate = self.atom_norm_ff(r, t_emb)
        r = r + gate * self.atom_ff(y)

        t_pair = t_pair + torch.tanh(self.gate_opm) * self.opm(r)
        t_pair = t_pair + torch.tanh(self.gate_pocket) * self.pocket_pair(b_re0, e_mask)
        t_pair = symmetrize_pair(t_pair)
        t_pair = self.tri_out(t_pair, pair_mask)
        t_pair = self.tri_in(t_pair, pair_mask)
        t_pair = self.tri_start(t_pair, pair_mask)
        t_pair = self.tri_end(t_pair, pair_mask)
        t_pair = self.pair_transition(t_pair)
        t_pair = symmetrize_pair(t_pair)
        if self.pair_to_atom_enabled:
            r = r + torch.tanh(self.gate_pair_to_atom) * self.pair_to_atom(t_pair, pair_mask)
        r = r * atom_mask.unsqueeze(-1).to(r.dtype)
        t_pair = t_pair * pair_mask.unsqueeze(-1).to(t_pair.dtype)
        return r, t_pair


class TSNoiseHead(nn.Module):
    def __init__(self, d_pair: int) -> None:
        super().__init__()
        self.net = nn.Sequential(nn.LayerNorm(d_pair), nn.Linear(d_pair, d_pair), nn.GELU(), nn.Linear(d_pair, 1))

    def forward(self, pair: torch.Tensor) -> torch.Tensor:
        return symmetrize_zero_diagonal(self.net(pair).squeeze(-1))


class TSReactionModeHead(nn.Module):
    """Predict the clean reaction-edit action for each symmetric atom pair."""

    def __init__(self, d_pair: int, num_classes: int = REACTION_MODE_NUM_CLEAN_CLASSES) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.LayerNorm(d_pair),
            nn.Linear(d_pair, d_pair),
            nn.GELU(),
            nn.Linear(d_pair, num_classes),
        )

    def forward(self, pair: torch.Tensor) -> torch.Tensor:
        return symmetrize_pair(self.net(pair))


class StaticReactionAttention(nn.Module):
    """Build one product-free continuous reaction latent from E+R inputs.

    This module is deliberately independent of the geometry diffusion state:
    its public API has no timestep, noisy geometry, target geometry, product,
    or clean-edit input.  A caller can therefore evaluate it once and reuse
    the returned ``z_ER`` at every geometry denoising step.
    """

    def __init__(
        self,
        d_model: int,
        d_pair: int,
        num_heads: int,
        *,
        reactant_bond_classes: int = 5,
        dropout: float = 0.0,
    ) -> None:
        super().__init__()
        self.d_pair = int(d_pair)
        self.atom_self_norm = nn.LayerNorm(d_model)
        self.atom_self_attention = PairBiasedSelfAttention(
            d_model,
            d_pair,
            num_heads,
            dropout,
        )
        self.atom_cross_norm = nn.LayerNorm(d_model)
        self.atom_cross_attention = PairBiasedCrossAttention(
            d_model,
            d_pair,
            num_heads,
            dropout,
        )
        self.atom_ff_norm = nn.LayerNorm(d_model)
        self.atom_ff = nn.Sequential(
            nn.Linear(d_model, d_model * 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model * 2, d_model),
        )
        self.reactant_bond_embedding = nn.Embedding(
            int(reactant_bond_classes),
            d_pair,
        )
        pair_input_dim = (2 * d_model) + (2 * d_pair)
        self.to_reaction_latent = nn.Sequential(
            nn.LayerNorm(pair_input_dim),
            nn.Linear(pair_input_dim, d_pair),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_pair, d_pair),
        )
        # Runtime diagnostic only.  It must not affect checkpoint loading.
        self.forward_calls = 0

    def forward(
        self,
        *,
        r0: torch.Tensor,
        e_cond: torch.Tensor,
        b_rr0: torch.Tensor,
        b_re0: torch.Tensor,
        atom_mask: torch.Tensor,
        e_mask: torch.Tensor,
        reactant_bonds: torch.Tensor,
    ) -> dict[str, torch.Tensor]:
        if r0.ndim != 3:
            raise ValueError(f"r0 must have shape [B, N, C], got {tuple(r0.shape)}")
        if e_cond.ndim != 3:
            raise ValueError(
                f"e_cond must have shape [B, M, C], got {tuple(e_cond.shape)}"
            )
        bsz, num_atoms, _ = r0.shape
        expected_pair_shape = (bsz, num_atoms, num_atoms, self.d_pair)
        if tuple(b_rr0.shape) != expected_pair_shape:
            raise ValueError(
                "b_rr0 shape mismatch: "
                f"expected {expected_pair_shape}, got {tuple(b_rr0.shape)}"
            )
        expected_cross_shape = (
            bsz,
            num_atoms,
            e_cond.shape[1],
            self.d_pair,
        )
        if tuple(b_re0.shape) != expected_cross_shape:
            raise ValueError(
                "b_re0 shape mismatch: "
                f"expected {expected_cross_shape}, got {tuple(b_re0.shape)}"
            )
        if tuple(atom_mask.shape) != (bsz, num_atoms):
            raise ValueError(
                "atom_mask shape mismatch: "
                f"expected {(bsz, num_atoms)}, got {tuple(atom_mask.shape)}"
            )
        if tuple(e_mask.shape) != (bsz, e_cond.shape[1]):
            raise ValueError(
                "e_mask shape mismatch: "
                f"expected {(bsz, e_cond.shape[1])}, got {tuple(e_mask.shape)}"
            )
        if tuple(reactant_bonds.shape) != (bsz, num_atoms, num_atoms):
            raise ValueError(
                "reactant_bonds shape mismatch: "
                f"expected {(bsz, num_atoms, num_atoms)}, "
                f"got {tuple(reactant_bonds.shape)}"
            )

        self.forward_calls += 1
        atom_valid = atom_mask.bool()
        full_pair_valid = atom_valid[:, :, None] & atom_valid[:, None, :]
        diagonal = torch.eye(
            num_atoms,
            device=atom_valid.device,
            dtype=torch.bool,
        ).unsqueeze(0)
        full_offdiag_pair_mask = full_pair_valid & ~diagonal
        # This is the loss mask: each unordered pair appears exactly once.
        valid_pair_mask = full_offdiag_pair_mask & torch.triu(
            torch.ones(
                num_atoms,
                num_atoms,
                device=atom_valid.device,
                dtype=torch.bool,
            ),
            diagonal=1,
        ).unsqueeze(0)

        atom = r0 * atom_valid.unsqueeze(-1).to(dtype=r0.dtype)
        atom = atom + self.atom_self_attention(
            self.atom_self_norm(atom),
            b_rr0,
            atom_valid,
        )
        atom = atom + self.atom_cross_attention(
            self.atom_cross_norm(atom),
            e_cond,
            b_re0,
            e_mask.bool(),
        )
        atom = atom + self.atom_ff(self.atom_ff_norm(atom))
        atom = atom * atom_valid.unsqueeze(-1).to(dtype=atom.dtype)

        bond_index = reactant_bonds.to(device=atom.device).long().clamp(
            0,
            self.reactant_bond_embedding.num_embeddings - 1,
        )
        batch_index, left_index, right_index = valid_pair_mask.nonzero(
            as_tuple=True
        )
        left_atom = atom[batch_index, left_index]
        right_atom = atom[batch_index, right_index]
        rr_pair = 0.5 * (
            b_rr0[batch_index, left_index, right_index]
            + b_rr0[batch_index, right_index, left_index]
        )
        left_bond = self.reactant_bond_embedding(
            bond_index[batch_index, left_index, right_index]
        )
        right_bond = self.reactant_bond_embedding(
            bond_index[batch_index, right_index, left_index]
        )
        bond_pair = (0.5 * (left_bond + right_bond)).to(dtype=b_rr0.dtype)
        # The adapter sees each valid unordered pair exactly once.  Padded,
        # diagonal, and mirrored ordered pairs never enter this computation.
        unordered_pair_feature = torch.cat(
            [
                left_atom + right_atom,
                (left_atom - right_atom).abs(),
                rr_pair,
                bond_pair,
            ],
            dim=-1,
        )
        unordered_reaction_latent = self.to_reaction_latent(
            unordered_pair_feature
        )
        z_er = b_rr0.new_zeros(expected_pair_shape)
        z_er = z_er.index_put(
            (batch_index, left_index, right_index),
            unordered_reaction_latent,
        )
        z_er = z_er.index_put(
            (batch_index, right_index, left_index),
            unordered_reaction_latent,
        )
        return {
            "reaction_latent": z_er,
            "valid_pair_mask": valid_pair_mask,
            "atom_state": atom,
        }


class CleanBondEditHead(nn.Module):
    """Predict the six clean bond-edit classes directly from ``z_ER``."""

    def __init__(
        self,
        d_pair: int,
        *,
        num_classes: int = REACTION_MODE_NUM_CLEAN_CLASSES,
        dropout: float = 0.0,
    ) -> None:
        super().__init__()
        self.d_pair = int(d_pair)
        self.num_classes = int(num_classes)
        if self.num_classes != REACTION_MODE_NUM_CLEAN_CLASSES:
            raise ValueError(
                "clean bond-edit prediction must use the existing six classes"
            )
        self.net = nn.Sequential(
            nn.LayerNorm(d_pair),
            nn.Linear(d_pair, d_pair),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_pair, self.num_classes),
        )

    def forward(
        self,
        reaction_latent: torch.Tensor,
        valid_pair_mask: torch.Tensor,
    ) -> dict[str, torch.Tensor]:
        if reaction_latent.ndim != 4 or reaction_latent.shape[-1] != self.d_pair:
            raise ValueError(
                "reaction_latent must have shape [B, N, N, d_pair], "
                f"got {tuple(reaction_latent.shape)}"
            )
        expected_mask_shape = tuple(reaction_latent.shape[:3])
        if tuple(valid_pair_mask.shape) != expected_mask_shape:
            raise ValueError(
                "valid_pair_mask shape mismatch: "
                f"expected {expected_mask_shape}, got {tuple(valid_pair_mask.shape)}"
            )
        if reaction_latent.shape[1] != reaction_latent.shape[2]:
            raise ValueError("reaction_latent atom-pair axes must be square")

        atom_valid_pair = valid_pair_mask.to(
            device=reaction_latent.device,
            dtype=torch.bool,
        )
        diagonal = torch.eye(
            reaction_latent.shape[1],
            device=reaction_latent.device,
            dtype=torch.bool,
        ).unsqueeze(0)
        atom_valid_pair = atom_valid_pair & ~diagonal
        # Symmetrizing both the representation and mask makes the contract
        # robust to a caller accidentally supplying only one triangle.
        atom_valid_pair = atom_valid_pair | atom_valid_pair.transpose(1, 2)
        z_pair = symmetrize_zero_diagonal(reaction_latent)
        logits = symmetrize_pair(self.net(z_pair))
        valid_f = atom_valid_pair.unsqueeze(-1).to(dtype=logits.dtype)
        logits = logits * valid_f
        probability = torch.softmax(logits.float(), dim=-1).to(dtype=logits.dtype)
        probability = probability * valid_f
        return {
            "logits": logits,
            "probability": probability,
        }


class TwoSidedPathBarrierCorrector(nn.Module):
    """Predict two product-free corrections to a draft TS residual.

    The two scalar pair fields have deliberately separate heads so that they
    can receive distinct path-supervision targets:

    * ``return_raw`` moves an off-path draft back toward the reaction-path
      tube;
    * ``tangent_raw`` moves the recovered path point locally toward the TS.

    This is a lightweight adapter, not a second diffusion denoiser.  Its
    enzyme-conditioned information is inherited from the static ``z_ER``
    reaction latent.  In particular, the core API intentionally has no
    timestep, path index, path energy, product, target TS, or full-path input.
    A timestep-dependent gate is provided separately below.

    With ``energy_profile_supervision=True``, training-only energy labels can
    supervise six *predicted* profile quantities.  No label is accepted by
    this forward API, so inference remains strictly product-free.  Draft-aware
    pair states predict signed progress, structural distance to the peak,
    normalized energy gap, local slope, and a bounded tangent amplitude.
    Peak sharpness and profile confidence are global path properties and are
    therefore predicted from a separate static ``z_ER + B_RR`` branch which
    cannot read the draft.  In the v3 ``energy_auxiliary_only`` contract the
    quantitative energy heads are pure auxiliary readouts: only the predicted
    product-free signed barrier progress chooses the tangent direction, and no
    predicted or true energy value scales the geometry correction.
    """

    def __init__(
        self,
        d_pair: int,
        *,
        hidden_dim: int | None = None,
        dropout: float = 0.0,
        energy_profile_supervision: bool = False,
        progress_temperature: float = 0.25,
        tangent_amplitude_max: float = 2.5,
        energy_profile_scale_max_delta: float = 0.10,
        energy_auxiliary_only: bool = False,
    ) -> None:
        super().__init__()
        self.d_pair = int(d_pair)
        self.energy_profile_supervision = bool(energy_profile_supervision)
        self.progress_temperature = float(progress_temperature)
        self.tangent_amplitude_max = float(tangent_amplitude_max)
        self.energy_auxiliary_only = bool(energy_auxiliary_only)
        self.energy_profile_scale_max_delta = float(
            energy_profile_scale_max_delta
        )
        hidden = int(hidden_dim or d_pair)
        if self.d_pair <= 0 or hidden <= 0:
            raise ValueError("d_pair and hidden_dim must be positive")
        if self.progress_temperature <= 0.0:
            raise ValueError("progress_temperature must be positive")
        if self.tangent_amplitude_max <= 0.0:
            raise ValueError("tangent_amplitude_max must be positive")
        if not 0.0 <= self.energy_profile_scale_max_delta <= 0.25:
            raise ValueError(
                "energy_profile_scale_max_delta must be in [0, 0.25]"
            )

        # Signed draft displacement and its magnitude are kept distinct.  The
        # final projection uses the ordinary PyTorch initialization: it must
        # remain non-zero while the external application gate starts at zero.
        self.draft_embedding = nn.Sequential(
            nn.Linear(2, self.d_pair),
            nn.GELU(),
            nn.Linear(self.d_pair, self.d_pair),
        )
        self.reaction_norm = nn.LayerNorm(self.d_pair)
        self.reactant_pair_norm = nn.LayerNorm(self.d_pair)
        self.pair_fusion = nn.Sequential(
            nn.LayerNorm(3 * self.d_pair),
            nn.Linear(3 * self.d_pair, hidden),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, self.d_pair),
        )

        # A pooled atom context lets neighboring reactant pairs communicate
        # without introducing a second transformer stack.  The construction
        # (sum and absolute difference) is invariant to swapping i and j.
        self.pair_to_atom = PairToAtom(self.d_pair, self.d_pair)
        self.context_adapter = nn.Sequential(
            nn.LayerNorm(3 * self.d_pair),
            nn.Linear(3 * self.d_pair, hidden),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, self.d_pair),
        )
        self.return_head = nn.Sequential(
            nn.LayerNorm(self.d_pair),
            nn.Linear(self.d_pair, hidden),
            nn.GELU(),
            nn.Linear(hidden, 1),
        )
        self.tangent_head = nn.Sequential(
            nn.LayerNorm(self.d_pair),
            nn.Linear(self.d_pair, hidden),
            nn.GELU(),
            nn.Linear(hidden, 1),
        )
        if self.energy_profile_supervision:
            # Query heads consume the draft-aware pair state.  All outputs are
            # molecule-level scalars obtained by pooling valid unordered pairs
            # exactly once, rather than allowing molecule size to reweight the
            # prediction.
            self.signed_progress_head = nn.Sequential(
                nn.LayerNorm(self.d_pair),
                nn.Linear(self.d_pair, hidden),
                nn.GELU(),
                nn.Linear(hidden, 1),
            )
            self.peak_distance_head = nn.Sequential(
                nn.LayerNorm(self.d_pair),
                nn.Linear(self.d_pair, hidden),
                nn.GELU(),
                nn.Linear(hidden, 1),
            )
            self.energy_gap_head = nn.Sequential(
                nn.LayerNorm(self.d_pair),
                nn.Linear(self.d_pair, hidden),
                nn.GELU(),
                nn.Linear(hidden, 1),
            )
            self.slope_head = nn.Sequential(
                nn.LayerNorm(self.d_pair),
                nn.Linear(self.d_pair, hidden),
                nn.GELU(),
                nn.Linear(hidden, 3),
            )
            self.tangent_amplitude_head = nn.Sequential(
                nn.LayerNorm(self.d_pair),
                nn.Linear(self.d_pair, hidden),
                nn.GELU(),
                nn.Linear(hidden, 1),
            )

            # This branch is deliberately draft-independent.  It estimates
            # static path-level attributes solely from product-free reaction
            # and reactant-pair representations.
            self.static_pair_fusion = nn.Sequential(
                nn.LayerNorm(2 * self.d_pair),
                nn.Linear(2 * self.d_pair, hidden),
                nn.GELU(),
                nn.Dropout(dropout),
                nn.Linear(hidden, self.d_pair),
            )
            self.peak_sharpness_head = nn.Sequential(
                nn.LayerNorm(self.d_pair),
                nn.Linear(self.d_pair, hidden),
                nn.GELU(),
                nn.Linear(hidden, 1),
            )
            self.profile_confidence_head = nn.Sequential(
                nn.LayerNorm(self.d_pair),
                nn.Linear(self.d_pair, hidden),
                nn.GELU(),
                nn.Linear(hidden, 1),
            )
            if not self.energy_auxiliary_only:
                # Legacy v2 compatibility only.  v3 deliberately omits this
                # parameter because energy is supervision, never geometry
                # conditioning or correction calibration.
                self.gamma_energy_profile = nn.Parameter(torch.zeros(()))

    @staticmethod
    def _masked_unordered_mean(
        pair_state: torch.Tensor,
        valid_pair_mask: torch.Tensor,
    ) -> torch.Tensor:
        """Pool every valid unordered pair exactly once for each molecule."""

        num_atoms = pair_state.shape[1]
        upper = torch.triu(
            torch.ones(
                num_atoms,
                num_atoms,
                device=pair_state.device,
                dtype=torch.bool,
            ),
            diagonal=1,
        ).unsqueeze(0)
        unordered = valid_pair_mask & upper
        weight = unordered.unsqueeze(-1).to(dtype=pair_state.dtype)
        denominator = weight.sum(dim=(1, 2)).clamp_min(1.0)
        return (pair_state * weight).sum(dim=(1, 2)) / denominator

    @staticmethod
    def _masked_rms_unit_pair(
        pair_field: torch.Tensor,
        valid_pair_mask: torch.Tensor,
    ) -> torch.Tensor:
        """Normalize a symmetric pair field to unit unordered-pair RMS."""

        num_atoms = pair_field.shape[1]
        upper = torch.triu(
            torch.ones(
                num_atoms,
                num_atoms,
                device=pair_field.device,
                dtype=torch.bool,
            ),
            diagonal=1,
        ).unsqueeze(0)
        unordered = valid_pair_mask & upper
        weight = unordered.to(dtype=torch.float32)
        denominator = weight.sum(dim=(1, 2)).clamp_min(1.0)
        rms = torch.sqrt(
            (
                pair_field.float().square() * weight
            ).sum(dim=(1, 2))
            / denominator
        ).clamp_min(1e-12)
        normalized = pair_field / rms.to(dtype=pair_field.dtype)[:, None, None]
        return normalized * valid_pair_mask.to(dtype=normalized.dtype)

    def forward(
        self,
        *,
        delta0_draft: torch.Tensor,
        reaction_latent: torch.Tensor,
        b_rr0: torch.Tensor,
        atom_mask: torch.Tensor,
        pair_mask: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        if delta0_draft.ndim != 3:
            raise ValueError(
                "delta0_draft must have shape [B, N, N], "
                f"got {tuple(delta0_draft.shape)}"
            )
        bsz, num_atoms, num_atoms_right = delta0_draft.shape
        if num_atoms != num_atoms_right:
            raise ValueError("delta0_draft atom-pair axes must be square")
        expected_pair_shape = (bsz, num_atoms, num_atoms, self.d_pair)
        if tuple(reaction_latent.shape) != expected_pair_shape:
            raise ValueError(
                "reaction_latent shape mismatch: "
                f"expected {expected_pair_shape}, got {tuple(reaction_latent.shape)}"
            )
        if tuple(b_rr0.shape) != expected_pair_shape:
            raise ValueError(
                "b_rr0 shape mismatch: "
                f"expected {expected_pair_shape}, got {tuple(b_rr0.shape)}"
            )
        if tuple(atom_mask.shape) != (bsz, num_atoms):
            raise ValueError(
                "atom_mask shape mismatch: "
                f"expected {(bsz, num_atoms)}, got {tuple(atom_mask.shape)}"
            )
        if pair_mask is not None and tuple(pair_mask.shape) != (
            bsz,
            num_atoms,
            num_atoms,
        ):
            raise ValueError(
                "pair_mask shape mismatch: "
                f"expected {(bsz, num_atoms, num_atoms)}, "
                f"got {tuple(pair_mask.shape)}"
            )

        atom_valid = atom_mask.to(device=delta0_draft.device, dtype=torch.bool)
        valid_pair = atom_valid[:, :, None] & atom_valid[:, None, :]
        diagonal = torch.eye(
            num_atoms,
            device=delta0_draft.device,
            dtype=torch.bool,
        ).unsqueeze(0)
        valid_pair = valid_pair & ~diagonal
        if pair_mask is not None:
            supplied_pair = pair_mask.to(
                device=delta0_draft.device,
                dtype=torch.bool,
            )
            # Accept either a full mask or an unordered upper-triangle mask.
            supplied_pair = supplied_pair | supplied_pair.transpose(1, 2)
            valid_pair = valid_pair & supplied_pair
        valid_f = valid_pair.unsqueeze(-1).to(dtype=b_rr0.dtype)

        draft = symmetrize_zero_diagonal(delta0_draft)
        draft = draft * valid_pair.to(dtype=draft.dtype)
        z_er = symmetrize_zero_diagonal(reaction_latent) * valid_f
        reactant_pair = symmetrize_pair(b_rr0) * valid_f
        draft_feature = self.draft_embedding(
            torch.stack([draft, draft.abs()], dim=-1).to(dtype=b_rr0.dtype)
        )
        pair_state = self.pair_fusion(
            torch.cat(
                [
                    draft_feature,
                    self.reaction_norm(z_er),
                    self.reactant_pair_norm(reactant_pair),
                ],
                dim=-1,
            )
        )
        pair_state = symmetrize_pair(pair_state) * valid_f

        atom_context = self.pair_to_atom(pair_state, valid_pair)
        left = atom_context[:, :, None, :]
        right = atom_context[:, None, :, :]
        context = self.context_adapter(
            torch.cat([pair_state, left + right, (left - right).abs()], dim=-1)
        )
        pair_state = symmetrize_pair(pair_state + context) * valid_f

        return_raw = symmetrize_zero_diagonal(
            self.return_head(pair_state).squeeze(-1)
        )
        valid_scalar = valid_pair.to(dtype=return_raw.dtype)
        return_raw = return_raw * valid_scalar

        if not self.energy_profile_supervision:
            tangent_raw = symmetrize_zero_diagonal(
                self.tangent_head(pair_state).squeeze(-1)
            )
            tangent_raw = tangent_raw * valid_scalar
            correction_raw = symmetrize_zero_diagonal(return_raw + tangent_raw)
            correction_raw = correction_raw * valid_scalar
            return {
                "return_raw": return_raw,
                "tangent_raw": tangent_raw,
                "correction_raw": correction_raw,
                "valid_pair_mask": valid_pair,
            }

        query_state = self._masked_unordered_mean(pair_state, valid_pair)
        signed_progress_pred = torch.tanh(
            self.signed_progress_head(query_state).squeeze(-1)
        )
        peak_distance_pred = torch.sigmoid(
            self.peak_distance_head(query_state).squeeze(-1)
        )
        energy_gap_pred = torch.sigmoid(
            self.energy_gap_head(query_state).squeeze(-1)
        )
        slope_logits = self.slope_head(query_state)
        slope_probability = torch.softmax(
            slope_logits.float(),
            dim=-1,
        ).to(dtype=slope_logits.dtype)
        tangent_amplitude_pred = self.tangent_amplitude_max * torch.sigmoid(
            self.tangent_amplitude_head(query_state).squeeze(-1)
        )

        static_pair_state = self.static_pair_fusion(
            torch.cat(
                [
                    self.reaction_norm(z_er),
                    self.reactant_pair_norm(reactant_pair),
                ],
                dim=-1,
            )
        )
        static_pair_state = symmetrize_pair(static_pair_state) * valid_f
        static_state = self._masked_unordered_mean(
            static_pair_state,
            valid_pair,
        )
        peak_sharpness_pred = torch.sigmoid(
            self.peak_sharpness_head(static_state).squeeze(-1)
        )
        profile_confidence_pred = torch.sigmoid(
            self.profile_confidence_head(static_state).squeeze(-1)
        )

        tangent_basis_raw = symmetrize_zero_diagonal(
            self.tangent_head(pair_state).squeeze(-1)
        )
        tangent_basis_raw = tangent_basis_raw * valid_scalar
        tangent_basis_unit = self._masked_rms_unit_pair(
            tangent_basis_raw,
            valid_pair,
        )

        # Signed progress is a clipped local step coordinate: -1/+1 means one
        # full path interval before/after the peak and zero is the peak.  A
        # straight-through hard sign makes the forward correction use the
        # amplitude exactly once, while retaining a smooth progress gradient.
        soft_direction = -torch.tanh(
            signed_progress_pred / self.progress_temperature
        )
        hard_direction = -torch.sign(signed_progress_pred)
        structural_direction = (
            hard_direction.detach()
            - soft_direction.detach()
            + soft_direction
        )
        # Only signed structural progress may choose which side of the peak
        # to move toward.  A noisy energy head must never flip or scale this
        # direction.  This is the strict energy-supervised, not
        # energy-conditioned, inference contract.
        tangent_direction = structural_direction
        if self.energy_auxiliary_only:
            # The target amplitude is the actual path-arc-limited tangent
            # displacement, so it is applied exactly once.  Forward direction
            # is hard while the straight-through value above keeps progress
            # gradients alive.
            tangent_step = structural_direction.float() * tangent_amplitude_pred.float()
            energy_outputs: dict[str, torch.Tensor] = {}
        else:
            slope_direction = slope_probability[:, 2] - slope_probability[:, 0]
            slope_alignment = 0.5 * (
                1.0 + slope_direction * structural_direction
            )
            energy_profile_signal = profile_confidence_pred * (
                0.40 * (energy_gap_pred - peak_distance_pred)
                + 0.30 * (slope_alignment - 0.5)
                - 0.30 * (peak_sharpness_pred - 0.5)
            )
            profile_scale = 1.0 + self.energy_profile_scale_max_delta * torch.tanh(
                self.gamma_energy_profile
            ) * torch.tanh(energy_profile_signal)
            tangent_step = (
                structural_direction
                * signed_progress_pred.abs()
                * tangent_amplitude_pred
                * profile_scale
            )
            energy_outputs = {
                "energy_profile_gamma": self.gamma_energy_profile,
                "energy_profile_signal": energy_profile_signal,
                "energy_profile_scale": profile_scale,
            }
        tangent_raw = tangent_basis_unit * tangent_step[:, None, None]
        tangent_raw = symmetrize_zero_diagonal(tangent_raw) * valid_scalar
        correction_raw = symmetrize_zero_diagonal(return_raw + tangent_raw)
        correction_raw = correction_raw * valid_scalar
        return {
            "return_raw": return_raw,
            "tangent_raw": tangent_raw,
            "correction_raw": correction_raw,
            "valid_pair_mask": valid_pair,
            "signed_progress_pred": signed_progress_pred,
            "peak_distance_pred": peak_distance_pred,
            "energy_gap_pred": energy_gap_pred,
            "slope_logits": slope_logits,
            "slope_probability": slope_probability,
            "peak_sharpness_pred": peak_sharpness_pred,
            "profile_confidence_pred": profile_confidence_pred,
            "tangent_amplitude_pred": tangent_amplitude_pred,
            "tangent_basis_raw": tangent_basis_raw,
            "tangent_basis_unit": tangent_basis_unit,
            "tangent_direction": structural_direction,
            "tangent_step": tangent_step,
            **energy_outputs,
        }


class BoundedCorrectorTimeGate(nn.Module):
    """Bounded gate used *outside* the corrector core.

    ``gate(t) = max_abs_gate * tanh(gamma_corrector +
    time_offset_scale * tanh(TimeGate(t)))``.  The
    ``initial_effective_gate`` is stated in the same units as the returned
    gate.  It is converted to the unconstrained scalar with ``atanh`` so a
    joint run can start with a small, auditable, non-zero correction without
    weakening the hard ``max_abs_gate`` bound.  The time MLP's final weight can
    likewise start with a small non-zero standard deviation, allowing every
    time-gate layer to receive gradients on the first optimizer step.

    The two new scales default to one for checkpoint/config compatibility.
    A conservative run can cap the whole correction (for example at 0.25)
    while independently restricting the time-dependent offset (for example
    to 0.10), preventing the time MLP from rapidly saturating the gate.
    """

    def __init__(
        self,
        time_dim: int,
        *,
        hidden_dim: int | None = None,
        max_period: int = 10000,
        max_abs_gate: float = 1.0,
        time_offset_scale: float = 1.0,
        initial_effective_gate: float = 0.0,
        final_weight_std: float = 0.0,
        final_bias: float = 0.0,
    ) -> None:
        super().__init__()
        self.time_dim = int(time_dim)
        hidden = int(hidden_dim or (4 * self.time_dim))
        if self.time_dim <= 0 or hidden <= 0:
            raise ValueError("time_dim and hidden_dim must be positive")
        self.max_period = int(max_period)
        self.max_abs_gate = float(max_abs_gate)
        self.time_offset_scale = float(time_offset_scale)
        self.initial_effective_gate = float(initial_effective_gate)
        self.final_weight_std = float(final_weight_std)
        self.final_bias = float(final_bias)
        if not 0.0 < self.max_abs_gate <= 1.0:
            raise ValueError("max_abs_gate must be in (0, 1]")
        if not 0.0 <= self.time_offset_scale <= 1.0:
            raise ValueError("time_offset_scale must be in [0, 1]")
        if not math.isfinite(self.initial_effective_gate):
            raise ValueError("initial_effective_gate must be finite")
        if abs(self.initial_effective_gate) >= self.max_abs_gate:
            raise ValueError(
                "abs(initial_effective_gate) must be strictly less than "
                "max_abs_gate"
            )
        if not math.isfinite(self.final_weight_std) or self.final_weight_std < 0.0:
            raise ValueError("final_weight_std must be finite and non-negative")
        if not math.isfinite(self.final_bias):
            raise ValueError("final_bias must be finite")
        gamma_init = math.atanh(
            self.initial_effective_gate / self.max_abs_gate
        )
        self.gamma_corrector = nn.Parameter(torch.tensor(gamma_init))
        self.time_gate = nn.Sequential(
            nn.Linear(self.time_dim, hidden),
            nn.SiLU(),
            nn.Linear(hidden, 1),
        )
        if self.final_weight_std > 0.0:
            nn.init.normal_(
                self.time_gate[-1].weight,
                mean=0.0,
                std=self.final_weight_std,
            )
        else:
            nn.init.zeros_(self.time_gate[-1].weight)
        nn.init.constant_(self.time_gate[-1].bias, self.final_bias)

    def forward(self, timestep: torch.Tensor) -> torch.Tensor:
        if timestep.ndim == 0:
            timestep = timestep.reshape(1)
        if timestep.ndim != 1:
            raise ValueError(
                "timestep must be a scalar or shape [B], "
                f"got {tuple(timestep.shape)}"
            )
        parameter = self.time_gate[0].weight
        timestep = timestep.to(device=parameter.device)
        embedded = timestep_embedding(
            timestep,
            self.time_dim,
            max_period=self.max_period,
        ).to(dtype=parameter.dtype)
        time_offset = torch.tanh(self.time_gate(embedded).squeeze(-1))
        gate_argument = (
            self.gamma_corrector + self.time_offset_scale * time_offset
        )
        return self.max_abs_gate * torch.tanh(gate_argument)


def clamp_pair_correction_rms(
    correction: torch.Tensor,
    valid_pair_mask: torch.Tensor,
    trust_radius: float | torch.Tensor,
    *,
    eps: float = 1e-8,
) -> dict[str, torch.Tensor]:
    """Clamp each sample's symmetric correction to a masked RMS radius.

    The operation only rescales a sample; it never changes pair directions.
    ``valid_pair_mask`` may be either a full symmetric mask or one unordered
    triangle.  Returned diagnostics make the active trust-region constraint
    auditable during training and sampling.
    """

    if correction.ndim != 3 or correction.shape[1] != correction.shape[2]:
        raise ValueError(
            "correction must have shape [B, N, N], "
            f"got {tuple(correction.shape)}"
        )
    if tuple(valid_pair_mask.shape) != tuple(correction.shape):
        raise ValueError(
            "valid_pair_mask shape mismatch: "
            f"expected {tuple(correction.shape)}, "
            f"got {tuple(valid_pair_mask.shape)}"
        )
    if float(eps) <= 0.0:
        raise ValueError("eps must be positive")

    bsz, num_atoms, _ = correction.shape
    valid = valid_pair_mask.to(device=correction.device, dtype=torch.bool)
    valid = valid | valid.transpose(1, 2)
    diagonal = torch.eye(
        num_atoms,
        device=correction.device,
        dtype=torch.bool,
    ).unsqueeze(0)
    valid = valid & ~diagonal
    valid_f = valid.to(dtype=correction.dtype)
    symmetric = symmetrize_zero_diagonal(correction) * valid_f

    radius = torch.as_tensor(
        trust_radius,
        device=correction.device,
        dtype=correction.dtype,
    )
    if radius.ndim == 0:
        radius = radius.expand(bsz)
    elif radius.numel() == bsz:
        radius = radius.reshape(bsz)
    else:
        raise ValueError(
            "trust_radius must be scalar or provide one value per sample"
        )
    if torch.any(radius < 0):
        raise ValueError("trust_radius must be non-negative")

    pair_count = valid_f.sum(dim=(1, 2))
    rms_before = torch.sqrt(
        (symmetric.square() * valid_f).sum(dim=(1, 2))
        / pair_count.clamp_min(1.0)
    )
    proposed_scale = radius / rms_before.clamp_min(float(eps))
    scale = torch.minimum(torch.ones_like(proposed_scale), proposed_scale)
    scale = torch.where(pair_count > 0, scale, torch.ones_like(scale))
    clamped = symmetric * scale[:, None, None]
    rms_after = torch.sqrt(
        (clamped.square() * valid_f).sum(dim=(1, 2))
        / pair_count.clamp_min(1.0)
    )
    return {
        "correction": clamped,
        "rms_before": rms_before,
        "rms_after": rms_after,
        "scale": scale,
        "valid_pair_mask": valid,
    }


class OneShotBondAttentionHead(nn.Module):
    """Product-free, one-shot clean bond-edit prediction.

    The head intentionally lives outside the geometry denoising stack.  It
    consumes only reactant/enzyme memory plus the reactant bond matrix and
    performs exactly one atom self-attention/cross-attention pass before
    emitting symmetric clean edit logits.
    """

    def __init__(
        self,
        d_model: int,
        d_pair: int,
        num_heads: int,
        *,
        num_classes: int = REACTION_MODE_NUM_CLEAN_CLASSES,
        reactant_bond_classes: int = 5,
        dropout: float = 0.0,
    ) -> None:
        super().__init__()
        self.num_classes = int(num_classes)
        if self.num_classes != REACTION_MODE_NUM_CLEAN_CLASSES:
            raise ValueError(
                "one-shot bond attention must use the existing six clean edit classes"
            )
        self.atom_self_norm = nn.LayerNorm(d_model)
        self.atom_self_attention = PairBiasedSelfAttention(
            d_model,
            d_pair,
            num_heads,
            dropout,
        )
        self.atom_cross_norm = nn.LayerNorm(d_model)
        self.atom_cross_attention = PairBiasedCrossAttention(
            d_model,
            d_pair,
            num_heads,
            dropout,
        )
        self.atom_ff_norm = nn.LayerNorm(d_model)
        self.atom_ff = nn.Sequential(
            nn.Linear(d_model, d_model * 4),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model * 4, d_model),
        )
        self.reactant_bond_embedding = nn.Embedding(
            int(reactant_bond_classes),
            d_pair,
        )
        pair_input_dim = (2 * d_model) + (2 * d_pair)
        self.pair_head = nn.Sequential(
            nn.LayerNorm(pair_input_dim),
            nn.Linear(pair_input_dim, d_pair),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_pair, self.num_classes),
        )
        # Diagnostic only; deliberately excluded from state_dict.
        self.forward_calls = 0

    def forward(
        self,
        *,
        r0: torch.Tensor,
        e_cond: torch.Tensor,
        b_rr0: torch.Tensor,
        b_re0: torch.Tensor,
        atom_mask: torch.Tensor,
        e_mask: torch.Tensor,
        reactant_bonds: torch.Tensor,
    ) -> dict[str, torch.Tensor]:
        self.forward_calls += 1
        atom_valid = atom_mask.bool()
        pair_valid = atom_valid[:, :, None] & atom_valid[:, None, :]
        diagonal = torch.eye(
            pair_valid.shape[-1],
            device=pair_valid.device,
            dtype=torch.bool,
        ).unsqueeze(0)
        pair_valid = pair_valid & ~diagonal

        atom = r0 * atom_valid.unsqueeze(-1).to(dtype=r0.dtype)
        atom = atom + self.atom_self_attention(
            self.atom_self_norm(atom),
            b_rr0,
            atom_valid,
        )
        atom = atom + self.atom_cross_attention(
            self.atom_cross_norm(atom),
            e_cond,
            b_re0,
            e_mask.bool(),
        )
        atom = atom + self.atom_ff(self.atom_ff_norm(atom))
        atom = atom * atom_valid.unsqueeze(-1).to(dtype=atom.dtype)

        left = atom[:, :, None, :]
        right = atom[:, None, :, :]
        pair_sum = left + right
        pair_abs_diff = (left - right).abs()
        bond_idx = reactant_bonds.to(device=atom.device).long().clamp(
            0,
            self.reactant_bond_embedding.num_embeddings - 1,
        )
        reactant_bond_pair = self.reactant_bond_embedding(bond_idx).to(
            dtype=b_rr0.dtype
        )
        pair_feature = torch.cat(
            [pair_sum, pair_abs_diff, symmetrize_pair(b_rr0), reactant_bond_pair],
            dim=-1,
        )
        logits = symmetrize_pair(self.pair_head(pair_feature))
        valid_f = pair_valid.unsqueeze(-1).to(dtype=logits.dtype)
        logits = logits * valid_f
        probability = torch.softmax(logits.float(), dim=-1).to(dtype=logits.dtype)
        probability = probability * valid_f
        return {
            "logits": logits,
            "probability": probability,
            "valid_pair_mask": pair_valid,
            "atom_state": atom,
        }


class TSPairTransformer(nn.Module):
    def __init__(
        self,
        d_model: int = 256,
        d_pair: int = 128,
        num_layers: int = 4,
        num_heads: int = 8,
        time_dim: int = 256,
        dropout: float = 0.0,
        pair_to_atom: bool = True,
        use_self_conditioning: bool = False,
        enzyme_gate_init: float = 0.0,
        atom_cross_gate_init: float = 0.0,
        use_enzyme_pair_context: bool = False,
        activation_checkpoint_blocks: bool = False,
        use_reaction_mode_diffusion: bool = False,
        reaction_mode_probability_mode: str = "legacy",
        use_static_bond_guidance: bool = False,
        bond_guidance_num_classes: int = REACTION_MODE_NUM_CLEAN_CLASSES,
        use_static_reaction_latent: bool = False,
    ) -> None:
        super().__init__()
        self.time_dim = time_dim
        self.d_pair = int(d_pair)
        self.time_mlp = nn.Sequential(nn.Linear(time_dim, time_dim * 4), nn.SiLU(), nn.Linear(time_dim * 4, time_dim))
        self.t_embed = nn.Sequential(nn.Linear(1, d_pair), nn.GELU(), nn.Linear(d_pair, d_pair))
        self.use_self_conditioning = bool(use_self_conditioning)
        self.activation_checkpoint_blocks = bool(activation_checkpoint_blocks)
        self.self_cond_embed = (
            nn.Sequential(nn.Linear(1, d_pair), nn.GELU(), nn.Linear(d_pair, d_pair))
            if self.use_self_conditioning
            else None
        )
        self.brr_to_pair = nn.Linear(d_pair, d_pair)
        self.use_enzyme_pair_context = bool(use_enzyme_pair_context)
        self.enzyme_pair_to_cond = (
            nn.Sequential(nn.LayerNorm(d_pair), nn.Linear(d_pair, d_model))
            if self.use_enzyme_pair_context
            else None
        )
        self.blocks = nn.ModuleList(
            [
                TSPairBlock(
                    d_model,
                    d_pair,
                    num_heads,
                    time_dim,
                    dropout,
                    pair_to_atom=pair_to_atom,
                    enzyme_gate_init=enzyme_gate_init,
                    atom_cross_gate_init=atom_cross_gate_init,
                )
                for _ in range(num_layers)
            ]
        )
        self.noise_head = TSNoiseHead(d_pair)
        self.use_static_bond_guidance = bool(use_static_bond_guidance)
        self.bond_guidance_num_classes = int(bond_guidance_num_classes)
        if self.use_static_bond_guidance:
            if self.bond_guidance_num_classes != REACTION_MODE_NUM_CLEAN_CLASSES:
                raise ValueError(
                    "static bond guidance must use the existing six clean edit classes"
                )
            self.bond_guidance_embedding = nn.Linear(
                self.bond_guidance_num_classes,
                d_pair,
                bias=False,
            )
            self.gamma_bond = nn.Parameter(torch.zeros(()))
        self.use_reaction_mode_diffusion = bool(use_reaction_mode_diffusion)
        self.reaction_mode_probability_mode = str(
            reaction_mode_probability_mode or "legacy"
        ).lower()
        if self.reaction_mode_probability_mode not in {"legacy", "calibrated_dual"}:
            raise ValueError(
                "reaction_mode_probability_mode must be 'legacy' or "
                f"'calibrated_dual', got {reaction_mode_probability_mode!r}"
            )
        if not self.use_reaction_mode_diffusion and self.reaction_mode_probability_mode != "legacy":
            raise ValueError(
                "reaction_mode_probability_mode='calibrated_dual' requires "
                "use_reaction_mode_diffusion=true"
            )
        if self.use_reaction_mode_diffusion:
            self.reaction_mode_state_emb = nn.Embedding(REACTION_MODE_NUM_STATES, d_pair)
            self.reaction_mode_self_cond_proj = nn.Linear(
                REACTION_MODE_NUM_CLEAN_CLASSES,
                d_pair,
                bias=False,
            )
            self.reaction_mode_head = TSReactionModeHead(
                d_pair,
                num_classes=REACTION_MODE_NUM_CLEAN_CLASSES,
            )
            self.reaction_mode_posterior_proj = nn.Linear(
                REACTION_MODE_NUM_CLEAN_CLASSES,
                d_pair,
                bias=False,
            )
            if self.reaction_mode_probability_mode == "calibrated_dual":
                # The likelihood and balanced auxiliary classifiers are
                # distinct so only the former has probability semantics.
                # Their shared adapter may teach the E+R backbone useful mode
                # features; geometry-to-mode contamination is prevented below
                # by detaching only the posterior consumed by geometry.
                self.reaction_mode_feature_adapter = nn.Sequential(
                    nn.LayerNorm(d_pair),
                    nn.Linear(d_pair, d_pair),
                    nn.GELU(),
                    nn.Linear(d_pair, d_pair),
                )
                self.reaction_mode_balanced_aux_head = TSReactionModeHead(
                    d_pair,
                    num_classes=REACTION_MODE_NUM_CLEAN_CLASSES,
                )
        self.use_static_reaction_latent = bool(use_static_reaction_latent)
        if self.use_static_reaction_latent and (
            self.use_static_bond_guidance or self.use_reaction_mode_diffusion
        ):
            raise ValueError(
                "static reaction latent is mutually exclusive with static bond "
                "guidance and reaction-mode diffusion"
            )
        if self.use_static_reaction_latent:
            self.reaction_latent_gammas = nn.ParameterList(
                [
                    nn.Parameter(torch.zeros(()))
                    for _ in range(len(self.blocks))
                ]
            )
            self.reaction_latent_time_gates = nn.ModuleList()
            self.reaction_latent_geo_projections = nn.ModuleList()
            for _ in self.blocks:
                time_gate = nn.Sequential(
                    nn.LayerNorm(time_dim),
                    nn.Linear(time_dim, time_dim),
                    nn.SiLU(),
                    nn.Linear(time_dim, 1),
                )
                # Exact zero makes the complete new path an identity at init.
                nn.init.zeros_(time_gate[-1].weight)
                nn.init.zeros_(time_gate[-1].bias)
                self.reaction_latent_time_gates.append(time_gate)
                # Keep this projection normally initialized: the zero gate,
                # rather than a zero projection, provides baseline equivalence.
                self.reaction_latent_geo_projections.append(
                    nn.Sequential(
                        nn.LayerNorm(d_pair),
                        nn.Linear(d_pair, d_pair),
                        nn.GELU(),
                        nn.Linear(d_pair, d_pair),
                    )
                )

    def _static_reaction_gate_values_from_embedding(
        self,
        t_emb: torch.Tensor,
    ) -> torch.Tensor:
        if (
            not self.use_static_reaction_latent
            or len(self.reaction_latent_gammas) == 0
        ):
            return t_emb.new_empty((t_emb.shape[0], 0))
        return torch.stack(
            [
                torch.tanh(
                    gamma + time_gate(t_emb).squeeze(-1)
                )
                for gamma, time_gate in zip(
                    self.reaction_latent_gammas,
                    self.reaction_latent_time_gates,
                )
            ],
            dim=1,
        )

    def static_reaction_gate_values(
        self,
        timestep: torch.Tensor | int | float,
    ) -> torch.Tensor:
        """Return bounded per-layer reaction coupling at arbitrary timesteps.

        The helper only evaluates existing modules: it does not increment any
        counters, mutate parameters/buffers, or consume a reaction latent.
        """

        parameter = next(self.time_mlp.parameters())
        if not torch.is_tensor(timestep):
            timestep = torch.as_tensor(
                timestep,
                device=parameter.device,
            )
        else:
            timestep = timestep.to(device=parameter.device)
        if timestep.ndim == 0:
            timestep = timestep.unsqueeze(0)
        if timestep.ndim != 1:
            raise ValueError(
                "timestep must be a scalar or rank-1 tensor, "
                f"got shape {tuple(timestep.shape)}"
            )
        t_emb = self.time_mlp(
            timestep_embedding(timestep, self.time_dim)
        )
        return self._static_reaction_gate_values_from_embedding(t_emb)

    def forward(
        self,
        t_t: torch.Tensor,
        r0: torch.Tensor,
        e_cond: torch.Tensor,
        b_rr0: torch.Tensor,
        b_re0: torch.Tensor,
        atom_mask: torch.Tensor,
        e_mask: torch.Tensor,
        timestep: torch.Tensor,
        self_condition: torch.Tensor | None = None,
        b_ee0: torch.Tensor | None = None,
        reaction_mode_state: torch.Tensor | None = None,
        reaction_mode_self_condition: torch.Tensor | None = None,
        reaction_mode_valid_mask: torch.Tensor | None = None,
        reactant_bonds: torch.Tensor | None = None,
        bond_probability: torch.Tensor | None = None,
        reaction_latent: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        pair_mask = atom_mask[:, :, None].bool() & atom_mask[:, None, :].bool()
        diagonal = torch.eye(
            pair_mask.shape[-1],
            device=pair_mask.device,
            dtype=torch.bool,
        ).unsqueeze(0)
        reaction_pair_mask = pair_mask & ~diagonal
        if self.use_static_reaction_latent:
            if reaction_latent is None:
                raise ValueError(
                    "use_static_reaction_latent=true requires one product-free "
                    "reaction_latent tensor"
                )
            expected_reaction_latent_shape = (*t_t.shape, self.d_pair)
            if tuple(reaction_latent.shape) != expected_reaction_latent_shape:
                raise ValueError(
                    "reaction_latent shape mismatch: "
                    f"expected {expected_reaction_latent_shape}, "
                    f"got {tuple(reaction_latent.shape)}"
                )
            # Do not detach: both clean-edit CE and geometry losses may train
            # the shared continuous reaction representation.
            z_reaction = reaction_latent.to(
                device=t_t.device,
                dtype=b_rr0.dtype,
            )
            z_reaction = symmetrize_zero_diagonal(z_reaction)
            z_reaction = z_reaction * reaction_pair_mask.unsqueeze(-1).to(
                dtype=z_reaction.dtype
            )
        else:
            if reaction_latent is not None:
                raise ValueError(
                    "reaction_latent was provided while "
                    "use_static_reaction_latent=false"
                )
            z_reaction = None
        t_emb = self.time_mlp(timestep_embedding(timestep, self.time_dim))
        t_pair = self.t_embed(t_t.unsqueeze(-1)) + self.brr_to_pair(b_rr0)
        if self.self_cond_embed is not None:
            if self_condition is None:
                self_condition = torch.zeros_like(t_t)
            t_pair = t_pair + self.self_cond_embed(self_condition.unsqueeze(-1).to(dtype=t_t.dtype))
        geometry_pair_state = t_pair
        bond_guidance = torch.zeros_like(t_pair)
        bond_guidance_raw = torch.zeros_like(t_pair)
        if self.use_static_bond_guidance:
            if bond_probability is None:
                raise ValueError(
                    "static bond guidance requires one product-free predicted bond probability tensor"
                )
            expected_shape = (
                t_t.shape[0],
                t_t.shape[1],
                t_t.shape[2],
                self.bond_guidance_num_classes,
            )
            if tuple(bond_probability.shape) != expected_shape:
                raise ValueError(
                    "bond_probability shape mismatch: "
                    f"expected {expected_shape}, got {tuple(bond_probability.shape)}"
                )
            # The geometry branch must never update the bond probability head.
            static_probability = bond_probability.detach().to(
                device=t_pair.device,
                dtype=t_pair.dtype,
            )
            bond_guidance_raw = self.bond_guidance_embedding(static_probability)
            bond_guidance = torch.tanh(self.gamma_bond) * bond_guidance_raw
            t_pair = t_pair + bond_guidance
        if self.use_reaction_mode_diffusion:
            if reaction_mode_state is None:
                raise ValueError(
                    "TSPairTransformer reaction-mode diffusion requires reaction_mode_state "
                    f"with shape {tuple(t_t.shape)}"
                )
            if reaction_mode_state.shape != t_t.shape:
                raise ValueError(
                    "reaction_mode_state must match the noisy residual shape: "
                    f"got {tuple(reaction_mode_state.shape)} versus {tuple(t_t.shape)}"
                )
            if reactant_bonds is not None and reactant_bonds.shape != t_t.shape:
                raise ValueError(
                    "reactant_bonds must match the noisy residual shape when provided: "
                    f"got {tuple(reactant_bonds.shape)} versus {tuple(t_t.shape)}"
                )
            if (
                reaction_mode_valid_mask is not None
                and reaction_mode_valid_mask.shape != t_t.shape
            ):
                raise ValueError(
                    "reaction_mode_valid_mask must match the noisy residual shape "
                    f"when provided: got {tuple(reaction_mode_valid_mask.shape)} "
                    f"versus {tuple(t_t.shape)}"
                )
            mode_state = reaction_mode_state.to(device=t_t.device, dtype=torch.long)
            if torch.any(mode_state < 0) or torch.any(
                mode_state > REACTION_MODE_MASK_INDEX
            ):
                raise ValueError(
                    "reaction_mode_state values must lie in [0, 6]"
                )
            mode_state_emb = self.reaction_mode_state_emb(mode_state).to(dtype=t_pair.dtype)
            t_pair = t_pair + mode_state_emb
            expected_shape = (*t_t.shape, REACTION_MODE_NUM_CLEAN_CLASSES)
            if reaction_mode_self_condition is None:
                mode_self_condition = torch.zeros(
                    expected_shape,
                    device=t_t.device,
                    dtype=t_pair.dtype,
                )
            else:
                if reaction_mode_self_condition.shape != expected_shape:
                    raise ValueError(
                        "reaction_mode_self_condition must have shape "
                        f"{expected_shape}, got {tuple(reaction_mode_self_condition.shape)}"
                    )
                # Self-conditioning comes from an earlier denoising pass.  Stop
                # gradients across that pass while leaving the current posterior
                # differentiable for geometry-to-mode-to-geometry coupling.
                mode_self_condition = reaction_mode_self_condition.detach().to(
                    device=t_t.device,
                    dtype=t_pair.dtype,
                )
            # Always execute the projection so DDP with
            # find_unused_parameters=False sees these weights on every step.
            t_pair = t_pair + self.reaction_mode_self_cond_proj(mode_self_condition)
        t_pair = symmetrize_pair(t_pair) * pair_mask.unsqueeze(-1).to(t_pair.dtype)
        t_pair_initial = t_pair
        r = r0 * atom_mask.unsqueeze(-1).to(r0.dtype)
        if self.enzyme_pair_to_cond is not None:
            if b_ee0 is None:
                raise ValueError("TSPairTransformer use_enzyme_pair_context=true requires b_ee0")
            e_pair_mask = e_mask[:, None, :].to(dtype=b_ee0.dtype)
            denom = e_pair_mask.sum(dim=2).clamp_min(1.0).unsqueeze(-1)
            e_pair_context = (b_ee0 * e_pair_mask.unsqueeze(-1)).sum(dim=2) / denom
            e_cond = e_cond + self.enzyme_pair_to_cond(e_pair_context).to(dtype=e_cond.dtype) * e_mask.unsqueeze(-1).to(e_cond.dtype)
        reaction_layer_gates: list[torch.Tensor] = []
        reaction_projected_norms: list[torch.Tensor] = []
        reaction_update_norms: list[torch.Tensor] = []
        reaction_base_norms: list[torch.Tensor] = []
        reaction_base_ratios: list[torch.Tensor] = []
        reaction_pair_weight = reaction_pair_mask.unsqueeze(-1).to(
            dtype=t_pair.dtype
        )
        reaction_pair_denom = reaction_pair_weight.sum().clamp_min(1.0)
        static_reaction_gates = (
            self._static_reaction_gate_values_from_embedding(t_emb)
            if self.use_static_reaction_latent
            else None
        )

        def _reaction_pair_norm(value: torch.Tensor) -> torch.Tensor:
            return (
                (value.square() * reaction_pair_weight).sum()
                / reaction_pair_denom
            ).sqrt()

        for block_index, block in enumerate(self.blocks):
            if self.activation_checkpoint_blocks and self.training and torch.is_grad_enabled():
                def _block_fn(
                    r_in: torch.Tensor,
                    t_pair_in: torch.Tensor,
                    e_cond_in: torch.Tensor,
                    b_rr0_in: torch.Tensor,
                    b_re0_in: torch.Tensor,
                    atom_mask_in: torch.Tensor,
                    e_mask_in: torch.Tensor,
                    pair_mask_in: torch.Tensor,
                    t_emb_in: torch.Tensor,
                    block_in: TSPairBlock = block,
                ) -> tuple[torch.Tensor, torch.Tensor]:
                    return block_in(
                        r_in,
                        t_pair_in,
                        e_cond_in,
                        b_rr0_in,
                        b_re0_in,
                        atom_mask_in,
                        e_mask_in,
                        pair_mask_in,
                        t_emb_in,
                    )

                r, t_pair = activation_checkpoint(
                    _block_fn,
                    r,
                    t_pair,
                    e_cond,
                    b_rr0,
                    b_re0,
                    atom_mask,
                    e_mask,
                    pair_mask,
                    t_emb,
                    use_reentrant=False,
                )
            else:
                r, t_pair = block(r, t_pair, e_cond, b_rr0, b_re0, atom_mask, e_mask, pair_mask, t_emb)
            if self.use_static_reaction_latent:
                assert z_reaction is not None
                base_pair = t_pair
                projected_reaction = symmetrize_zero_diagonal(
                    self.reaction_latent_geo_projections[block_index](
                        z_reaction
                    )
                )
                projected_reaction = projected_reaction * reaction_pair_weight
                assert static_reaction_gates is not None
                layer_gate = static_reaction_gates[:, block_index]
                reaction_update = (
                    layer_gate[:, None, None, None] * projected_reaction
                )
                # Both operands are symmetric and the update is off-diagonal;
                # avoiding another normalization preserves exact identity when
                # every gate is zero.
                t_pair = (base_pair + reaction_update) * pair_mask.unsqueeze(
                    -1
                ).to(dtype=base_pair.dtype)
                base_norm = _reaction_pair_norm(base_pair)
                update_norm = _reaction_pair_norm(reaction_update)
                reaction_layer_gates.append(layer_gate)
                reaction_projected_norms.append(
                    _reaction_pair_norm(projected_reaction)
                )
                reaction_update_norms.append(update_norm)
                reaction_base_norms.append(base_norm)
                reaction_base_ratios.append(
                    update_norm / base_norm.clamp_min(1.0e-12)
                )
        out = {
            "H_T": t_pair,
            "H_T_initial": t_pair_initial,
            "R_TS_final": r,
        }
        if self.use_static_bond_guidance:
            pair_weight = pair_mask.unsqueeze(-1).to(dtype=t_pair.dtype)
            denom = pair_weight.sum().clamp_min(1.0)

            def _rms(value: torch.Tensor) -> torch.Tensor:
                return ((value.square() * pair_weight).sum() / denom).sqrt()

            geometry_norm = _rms(geometry_pair_state)
            guidance_norm = _rms(bond_guidance)
            out.update(
                {
                    "gamma_bond": self.gamma_bond,
                    "bond_guidance_raw_norm": _rms(bond_guidance_raw),
                    "bond_guidance_norm": guidance_norm,
                    "geometry_pair_state_norm": geometry_norm,
                    "bond_guidance_geometry_ratio": guidance_norm
                    / geometry_norm.clamp_min(1.0e-12),
                }
            )
        if self.use_static_reaction_latent:
            assert z_reaction is not None
            batch_size = t_t.shape[0]
            num_reaction_layers = len(self.blocks)

            def _stack_layer_values(
                values: list[torch.Tensor],
                *,
                per_batch: bool,
            ) -> torch.Tensor:
                if values:
                    return torch.stack(values, dim=1 if per_batch else 0)
                shape = (
                    (batch_size, 0)
                    if per_batch
                    else (num_reaction_layers,)
                )
                return t_pair.new_empty(shape)

            out.update(
                {
                    "reaction_latent_z_norm": _reaction_pair_norm(z_reaction),
                    "reaction_latent_layer_gates": _stack_layer_values(
                        reaction_layer_gates,
                        per_batch=True,
                    ),
                    "reaction_latent_layer_gammas": torch.stack(
                        list(self.reaction_latent_gammas)
                    )
                    if num_reaction_layers
                    else t_pair.new_empty((0,)),
                    "reaction_latent_projected_norms": _stack_layer_values(
                        reaction_projected_norms,
                        per_batch=False,
                    ),
                    "reaction_latent_reaction_norms": _stack_layer_values(
                        reaction_update_norms,
                        per_batch=False,
                    ),
                    "reaction_latent_base_norms": _stack_layer_values(
                        reaction_base_norms,
                        per_batch=False,
                    ),
                    "reaction_latent_reaction_base_ratios": _stack_layer_values(
                        reaction_base_ratios,
                        per_batch=False,
                    ),
                }
            )
        if self.use_reaction_mode_diffusion:
            h_mode = t_pair
            pair_mask_f = pair_mask.unsqueeze(-1).to(dtype=h_mode.dtype)
            if reaction_mode_valid_mask is None:
                offdiag = ~torch.eye(
                    t_t.shape[-1],
                    device=t_t.device,
                    dtype=torch.bool,
                ).unsqueeze(0)
                mode_valid = pair_mask & offdiag
            else:
                mode_valid = reaction_mode_valid_mask.to(
                    device=t_t.device,
                    dtype=torch.bool,
                )
                mode_valid = mode_valid & pair_mask
            mode_valid_f = mode_valid.unsqueeze(-1).to(dtype=h_mode.dtype)

            mode_head_input = h_mode
            if self.reaction_mode_probability_mode == "calibrated_dual":
                mode_head_input = symmetrize_pair(
                    h_mode + self.reaction_mode_feature_adapter(h_mode)
                )
                mode_head_input = mode_head_input * pair_mask_f

            mode_logits = self.reaction_mode_head(mode_head_input) * mode_valid_f
            learned_posterior = torch.softmax(
                mode_logits.float(),
                dim=-1,
            ).to(dtype=mode_logits.dtype)
            learned_posterior = learned_posterior * mode_valid_f

            mode_posterior = learned_posterior
            if self.reaction_mode_probability_mode == "calibrated_dual":
                clean_state = mode_state.clamp_max(
                    REACTION_MODE_NUM_CLEAN_CLASSES - 1
                )
                revealed_one_hot = F.one_hot(
                    clean_state,
                    num_classes=REACTION_MODE_NUM_CLEAN_CLASSES,
                ).to(dtype=mode_logits.dtype)
                is_masked = mode_state.eq(
                    REACTION_MODE_MASK_INDEX
                ).unsqueeze(-1)
                # In an absorbing-mask process a revealed state is already
                # clean, so its exact posterior is a point mass.  Only MASK
                # positions use the learned categorical distribution.
                mode_posterior = torch.where(
                    is_masked,
                    learned_posterior,
                    revealed_one_hot,
                )
                mode_posterior = mode_posterior * mode_valid_f

            geometry_posterior = (
                mode_posterior.detach()
                if self.reaction_mode_probability_mode == "calibrated_dual"
                else mode_posterior
            )
            h_geometry = symmetrize_pair(
                h_mode + self.reaction_mode_posterior_proj(geometry_posterior)
            )
            h_geometry = h_geometry * pair_mask_f
            mode_outputs = {
                "H_T": h_geometry,
                "H_T_mode": h_mode,
                "H_T_geometry": h_geometry,
                "reaction_mode_logits": mode_logits,
                "reaction_mode_learned_posterior": learned_posterior,
                "reaction_mode_posterior": mode_posterior,
            }
            if self.reaction_mode_probability_mode == "calibrated_dual":
                mode_outputs["reaction_mode_balanced_aux_logits"] = (
                    self.reaction_mode_balanced_aux_head(mode_head_input)
                    * mode_valid_f
                )
            out.update(mode_outputs)
        out["eps_hat_T"] = self.noise_head(out["H_T"])
        return out

from __future__ import annotations

import torch
from torch import nn

from .symmetry import symmetrize_pair, symmetrize_zero_diagonal


class ProductEditSetDecoder(nn.Module):
    """Dense-pair edit-set decoder over the existing Product encoder features.

    This keeps the ZymPro dense encoder as the trunk. The decoder predicts graph
    edit actions and edit budgets from atom-map aligned dense tensors.
    """

    def __init__(
        self,
        d_pair: int,
        d_model: int,
        *,
        count_max: int = 16,
        dropout: float = 0.0,
        count_init_decay: float = 0.25,
        count_use_pair_summary: bool = False,
        count_summary_topk: int = 8,
        count_summary_init_scale: float = 0.0,
        count_summary_score_source: str = "decoder",
        count_summary_main_change_weight: float = 1.0,
        count_use_pair_set_encoder: bool = False,
        count_pair_set_topk: int = 32,
        count_pair_set_init_scale: float = 0.0,
        count_pair_set_score_source: str = "action_plus_main_change",
        count_pair_set_main_change_weight: float = 1.0,
        count_pair_set_fusion: str = "residual",
        count_pair_set_use_global: bool = True,
        count_pair_set_gate_init: float = 0.0,
        count_pair_set_bias_decay: float = 0.0,
        count_use_pair_histogram: bool = False,
        count_pair_histogram_topk: int = 32,
        count_pair_histogram_init_scale: float = 0.0,
        count_pair_histogram_score_source: str = "action_plus_main_change",
        count_pair_histogram_main_change_weight: float = 1.0,
        count_pair_histogram_fusion: str = "gated",
        count_pair_histogram_gate_init: float = -2.0,
        count_use_explicit_aux: bool = False,
        count_explicit_aux_ts_delta_scale_A: float = 10.0,
    ) -> None:
        super().__init__()
        self.count_max = int(count_max)
        self.count_use_pair_summary = bool(count_use_pair_summary)
        self.count_summary_topk = max(1, int(count_summary_topk))
        self.count_summary_score_source = str(count_summary_score_source or "decoder").lower()
        self.count_summary_main_change_weight = float(count_summary_main_change_weight)
        self.count_use_pair_set_encoder = bool(count_use_pair_set_encoder)
        self.count_pair_set_topk = max(1, int(count_pair_set_topk))
        self.count_pair_set_score_source = str(count_pair_set_score_source or "action_plus_main_change").lower()
        self.count_pair_set_main_change_weight = float(count_pair_set_main_change_weight)
        self.count_pair_set_fusion = str(count_pair_set_fusion or "residual").lower()
        self.count_pair_set_use_global = bool(count_pair_set_use_global)
        self.count_use_pair_histogram = bool(count_use_pair_histogram)
        self.count_pair_histogram_topk = max(1, int(count_pair_histogram_topk))
        self.count_pair_histogram_score_source = str(count_pair_histogram_score_source or "action_plus_main_change").lower()
        self.count_pair_histogram_main_change_weight = float(count_pair_histogram_main_change_weight)
        self.count_pair_histogram_fusion = str(count_pair_histogram_fusion or "gated").lower()
        self.count_use_explicit_aux = bool(count_use_explicit_aux)
        self.count_explicit_aux_ts_delta_scale_A = max(1.0e-6, float(count_explicit_aux_ts_delta_scale_A))
        if self.count_max < 1:
            raise ValueError("ProductEditSetDecoder count_max must be >= 1")
        self.action_head = nn.Sequential(
            nn.LayerNorm(d_pair),
            nn.Linear(d_pair, d_pair),
            nn.GELU(),
            nn.Dropout(float(dropout)),
            nn.Linear(d_pair, 4),
        )
        self.pair_score_head = nn.Sequential(
            nn.LayerNorm(d_pair),
            nn.Linear(d_pair, d_pair),
            nn.GELU(),
            nn.Dropout(float(dropout)),
            nn.Linear(d_pair, 1),
        )
        self.typed_count_head = nn.Sequential(
            nn.LayerNorm(d_model),
            nn.Linear(d_model, d_model),
            nn.GELU(),
            nn.Dropout(float(dropout)),
            nn.Linear(d_model, 3 * (self.count_max + 1)),
        )
        final = self.typed_count_head[-1]
        if isinstance(final, nn.Linear) and final.bias is not None and float(count_init_decay) > 0.0:
            counts = torch.arange(self.count_max + 1, dtype=final.bias.dtype)
            bias = (-float(count_init_decay) * counts).repeat(3)
            with torch.no_grad():
                final.bias.copy_(bias)
        self.count_summary_head = (
            nn.Sequential(
                nn.LayerNorm(12),
                nn.Linear(12, d_model),
                nn.GELU(),
                nn.Dropout(float(dropout)),
                nn.Linear(d_model, 3 * (self.count_max + 1)),
            )
            if self.count_use_pair_summary
            else None
        )
        if self.count_use_pair_set_encoder:
            self.count_pair_set_pair_proj = nn.Sequential(
                nn.LayerNorm(d_pair),
                nn.Linear(d_pair, d_model),
                nn.GELU(),
                nn.Dropout(float(dropout)),
            )
            self.count_pair_set_scalar_proj = nn.Sequential(
                nn.LayerNorm(4),
                nn.Linear(4, d_model),
                nn.GELU(),
                nn.Dropout(float(dropout)),
            )
            self.count_pair_set_lane_emb = nn.Embedding(3, d_model)
            self.count_pair_set_global_proj = (
                nn.Sequential(
                    nn.LayerNorm(d_model),
                    nn.Linear(d_model, d_model),
                    nn.GELU(),
                    nn.Dropout(float(dropout)),
                )
                if self.count_pair_set_use_global
                else None
            )
            self.count_pair_set_fusion_logit = nn.Parameter(
                torch.full((3, 1), float(count_pair_set_gate_init), dtype=torch.float32)
            )
            self.count_pair_set_gate = nn.Sequential(
                nn.LayerNorm(d_model),
                nn.Linear(d_model, 1),
            )
            self.count_pair_set_head = nn.Sequential(
                nn.LayerNorm(d_model),
                nn.Linear(d_model, d_model),
                nn.GELU(),
                nn.Dropout(float(dropout)),
                nn.Linear(d_model, self.count_max + 1),
            )
        else:
            self.count_pair_set_pair_proj = None
            self.count_pair_set_scalar_proj = None
            self.count_pair_set_lane_emb = None
            self.count_pair_set_global_proj = None
            self.count_pair_set_fusion_logit = None
            self.count_pair_set_gate = None
            self.count_pair_set_head = None
        if self.count_use_pair_histogram:
            # Base histogram: top-k logits, top-k probabilities, and six
            # lane-level score-mass summaries. Optional aux features expose
            # RC, degree-change, and TS-reactant geometry evidence directly.
            hist_aux_dim = 8 if self.count_use_explicit_aux else 0
            hist_dim = 2 * self.count_pair_histogram_topk + 6 + hist_aux_dim
            self.count_pair_histogram_head = nn.Sequential(
                nn.LayerNorm(hist_dim),
                nn.Linear(hist_dim, d_model),
                nn.GELU(),
                nn.Dropout(float(dropout)),
                nn.Linear(d_model, self.count_max + 1),
            )
            self.count_pair_histogram_fusion_logit = nn.Parameter(
                torch.full((3, 1), float(count_pair_histogram_gate_init), dtype=torch.float32)
            )
        else:
            self.count_pair_histogram_head = None
            self.count_pair_histogram_fusion_logit = None
        if self.count_summary_head is not None:
            summary_final = self.count_summary_head[-1]
            if isinstance(summary_final, nn.Linear):
                with torch.no_grad():
                    summary_final.weight.mul_(float(count_summary_init_scale))
                    if summary_final.bias is not None:
                        summary_final.bias.zero_()
        if self.count_pair_set_head is not None:
            pair_set_final = self.count_pair_set_head[-1]
            if isinstance(pair_set_final, nn.Linear):
                with torch.no_grad():
                    pair_set_final.weight.mul_(float(count_pair_set_init_scale))
                    if pair_set_final.bias is not None:
                        decay = float(count_pair_set_bias_decay)
                        if decay > 0.0:
                            counts = torch.arange(self.count_max + 1, dtype=pair_set_final.bias.dtype)
                            pair_set_final.bias.copy_(-decay * counts)
                        else:
                            pair_set_final.bias.zero_()
        if self.count_pair_histogram_head is not None:
            hist_final = self.count_pair_histogram_head[-1]
            if isinstance(hist_final, nn.Linear):
                with torch.no_grad():
                    hist_final.weight.mul_(float(count_pair_histogram_init_scale))
                    if hist_final.bias is not None:
                        hist_final.bias.zero_()

    def _lane_scores(
        self,
        *,
        action_logits: torch.Tensor,
        pair_score: torch.Tensor,
        main_change_score: torch.Tensor | None,
        source: str,
        main_change_weight: float,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        action_changed = torch.logsumexp(action_logits[..., 1:4], dim=-1) - action_logits[..., 0]
        lane_formed = action_logits[..., 1] - action_logits[..., 0]
        lane_broken = action_logits[..., 2] - action_logits[..., 0]
        lane_order = action_logits[..., 3] - action_logits[..., 0]
        source = str(source or "decoder").lower()
        if main_change_score is not None and source in {"main_change", "change", "change_logit", "product_change", "main"}:
            main = main_change_score.to(device=action_logits.device, dtype=action_logits.dtype)
            return main, main, main, main
        if main_change_score is not None and source in {
            "action_plus_main_change",
            "main_change_plus_action",
            "action_main",
            "main_action",
        }:
            main = main_change_score.to(device=action_logits.device, dtype=action_logits.dtype)
            return (
                action_changed + float(main_change_weight) * main,
                lane_formed + float(main_change_weight) * main,
                lane_broken + float(main_change_weight) * main,
                lane_order + float(main_change_weight) * main,
            )
        if source in {"action", "action_logits", "lane"}:
            return action_changed, lane_formed, lane_broken, lane_order
        return (
            action_changed + pair_score,
            lane_formed + pair_score,
            lane_broken + pair_score,
            lane_order + pair_score,
        )

    def _count_pair_summary(
        self,
        *,
        action_logits: torch.Tensor,
        pair_score: torch.Tensor,
        atom_mask: torch.Tensor,
        r_bond: torch.Tensor,
        main_change_score: torch.Tensor | None = None,
        rc_logits: torch.Tensor | None = None,
        degree_change: torch.Tensor | None = None,
        ts_delta: torch.Tensor | None = None,
    ) -> torch.Tensor:
        n = action_logits.shape[1]
        device = action_logits.device
        mask = atom_mask.to(device=device, dtype=torch.bool)
        pair_valid = mask.unsqueeze(1) & mask.unsqueeze(2)
        pair_valid = pair_valid & torch.triu(torch.ones((n, n), device=device, dtype=torch.bool), diagonal=1).unsqueeze(0)
        r_bond_t = r_bond.to(device=device)
        changed_score, lane_formed, lane_broken, lane_order = self._lane_scores(
            action_logits=action_logits,
            pair_score=pair_score,
            main_change_score=main_change_score,
            source=self.count_summary_score_source,
            main_change_weight=self.count_summary_main_change_weight,
        )
        lane_specs = (
            (lane_formed, pair_valid & (r_bond_t == 0)),
            (lane_broken, pair_valid & (r_bond_t > 0)),
            (lane_order, pair_valid & (r_bond_t > 0)),
        )
        summaries: list[torch.Tensor] = []
        for lane_score, lane_mask in lane_specs:
            # Blend lane-specific evidence with the generic pair score so count
            # calibration can use both typed and untyped candidate strength.
            score = 0.5 * (lane_score + changed_score)
            flat = score.flatten(1)
            flat_mask = lane_mask.flatten(1)
            lane_has_valid = flat_mask.any(dim=1)
            valid_count = flat_mask.sum(dim=1).to(dtype=score.dtype).clamp_min(1.0)
            masked = flat.masked_fill(~flat_mask, -1.0e9)
            k = min(self.count_summary_topk, masked.shape[1])
            top_vals = torch.topk(masked, k=k, dim=1, largest=True).values
            top_vals = top_vals.masked_fill(top_vals < -1.0e8, 0.0)
            max_val = top_vals[:, :1].squeeze(1)
            top_mean = top_vals.mean(dim=1)
            lse = torch.logsumexp(masked, dim=1) - valid_count.log()
            lse = torch.where(lane_has_valid & torch.isfinite(lse), lse, torch.zeros_like(lse))
            prob_sum = (torch.sigmoid(flat) * flat_mask.to(dtype=score.dtype)).sum(dim=1) / valid_count.sqrt()
            summaries.extend((max_val, top_mean, lse, prob_sum))
        return torch.stack(summaries, dim=-1)

    def _count_pair_set_summary(
        self,
        *,
        pair: torch.Tensor,
        action_logits: torch.Tensor,
        pair_score: torch.Tensor,
        atom_mask: torch.Tensor,
        r_bond: torch.Tensor,
        main_change_score: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if (
            self.count_pair_set_pair_proj is None
            or self.count_pair_set_scalar_proj is None
            or self.count_pair_set_lane_emb is None
            or self.count_pair_set_gate is None
        ):
            raise RuntimeError("pair-set count encoder is disabled")
        bsz, n, _, _ = pair.shape
        device = pair.device
        dtype = pair.dtype
        mask = atom_mask.to(device=device, dtype=torch.bool)
        pair_valid = mask.unsqueeze(1) & mask.unsqueeze(2)
        pair_valid = pair_valid & torch.triu(torch.ones((n, n), device=device, dtype=torch.bool), diagonal=1).unsqueeze(0)
        r_bond_t = r_bond.to(device=device)
        changed_score, lane_formed, lane_broken, lane_order = self._lane_scores(
            action_logits=action_logits,
            pair_score=pair_score,
            main_change_score=main_change_score,
            source=self.count_pair_set_score_source,
            main_change_weight=self.count_pair_set_main_change_weight,
        )
        lane_specs = (
            (lane_formed, pair_valid & (r_bond_t == 0)),
            (lane_broken, pair_valid & (r_bond_t > 0)),
            (lane_order, pair_valid & (r_bond_t > 0)),
        )
        pair_flat = pair.reshape(bsz, n * n, pair.shape[-1])
        summaries: list[torch.Tensor] = []
        k = min(self.count_pair_set_topk, n * n)
        for lane_id, (lane_score, lane_mask) in enumerate(lane_specs):
            score = 0.5 * (lane_score + changed_score)
            flat_score = score.flatten(1)
            flat_mask = lane_mask.flatten(1)
            masked_score = flat_score.masked_fill(~flat_mask, -1.0e9)
            top_val, top_idx = torch.topk(masked_score, k=k, dim=1, largest=True)
            valid_top = top_val > -1.0e8
            gather_idx = top_idx.unsqueeze(-1).expand(-1, -1, pair_flat.shape[-1])
            selected_pair = torch.gather(pair_flat, dim=1, index=gather_idx)
            scalar = torch.stack(
                [
                    top_val.masked_fill(~valid_top, 0.0),
                    torch.sigmoid(top_val).masked_fill(~valid_top, 0.0),
                    valid_top.to(dtype=dtype),
                    torch.full_like(top_val, float(lane_id)),
                ],
                dim=-1,
            ).to(dtype=dtype)
            token = self.count_pair_set_pair_proj(selected_pair) + self.count_pair_set_scalar_proj(scalar)
            lane_emb = self.count_pair_set_lane_emb.weight[lane_id].view(1, 1, -1).to(device=device, dtype=token.dtype)
            token = token + lane_emb
            token = token * valid_top.unsqueeze(-1).to(dtype=token.dtype)
            gate = self.count_pair_set_gate(token).squeeze(-1).masked_fill(~valid_top, -1.0e9)
            has_valid = valid_top.any(dim=1, keepdim=True)
            attn = torch.softmax(gate, dim=1)
            attn = torch.where(has_valid, attn, torch.zeros_like(attn))
            summary = (attn.unsqueeze(-1) * token).sum(dim=1)
            summaries.append(summary)
        return torch.stack(summaries, dim=1)

    def _count_pair_histogram_logits(
        self,
        *,
        action_logits: torch.Tensor,
        pair_score: torch.Tensor,
        atom_mask: torch.Tensor,
        r_bond: torch.Tensor,
        main_change_score: torch.Tensor | None = None,
        rc_logits: torch.Tensor | None = None,
        degree_change: torch.Tensor | None = None,
        ts_delta: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if self.count_pair_histogram_head is None:
            raise RuntimeError("pair-histogram count head is disabled")
        n = action_logits.shape[1]
        device = action_logits.device
        dtype = action_logits.dtype
        mask = atom_mask.to(device=device, dtype=torch.bool)
        pair_valid = mask.unsqueeze(1) & mask.unsqueeze(2)
        pair_valid = pair_valid & torch.triu(torch.ones((n, n), device=device, dtype=torch.bool), diagonal=1).unsqueeze(0)
        r_bond_t = r_bond.to(device=device)
        changed_score, lane_formed, lane_broken, lane_order = self._lane_scores(
            action_logits=action_logits,
            pair_score=pair_score,
            main_change_score=main_change_score,
            source=self.count_pair_histogram_score_source,
            main_change_weight=self.count_pair_histogram_main_change_weight,
        )
        lane_specs = (
            (lane_formed, pair_valid & (r_bond_t == 0)),
            (lane_broken, pair_valid & (r_bond_t > 0)),
            (lane_order, pair_valid & (r_bond_t > 0)),
        )
        rc_pair: torch.Tensor | None = None
        if self.count_use_explicit_aux and rc_logits is not None:
            rc = torch.sigmoid(rc_logits.to(device=device, dtype=dtype))
            rc_pair = 0.5 * (rc.unsqueeze(1) + rc.unsqueeze(2))
        degree_pair: torch.Tensor | None = None
        if self.count_use_explicit_aux and degree_change is not None:
            deg = degree_change.to(device=device, dtype=dtype).abs()
            degree_pair = deg.unsqueeze(1) + deg.unsqueeze(2)
        ts_delta_scaled: torch.Tensor | None = None
        ts_delta_abs_scaled: torch.Tensor | None = None
        if self.count_use_explicit_aux and ts_delta is not None:
            ts = ts_delta.to(device=device, dtype=dtype)
            scale = float(self.count_explicit_aux_ts_delta_scale_A)
            ts_delta_scaled = (ts / scale).clamp(-1.0, 1.0)
            ts_delta_abs_scaled = (ts.abs() / scale).clamp(0.0, 1.0)
        features: list[torch.Tensor] = []
        k = self.count_pair_histogram_topk
        for lane_score, lane_mask in lane_specs:
            score = 0.5 * (lane_score + changed_score)
            flat_score = score.flatten(1)
            flat_mask = lane_mask.flatten(1)
            masked_score = flat_score.masked_fill(~flat_mask, -1.0e9)
            valid_count = flat_mask.sum(dim=1).to(dtype=dtype).clamp_min(1.0)
            has_valid = flat_mask.any(dim=1)
            top_k = min(k, masked_score.shape[1])
            top_raw, top_idx = torch.topk(masked_score, k=top_k, dim=1, largest=True)
            valid_top = top_raw > -1.0e8
            top_vals = top_raw.masked_fill(~valid_top, 0.0)
            if top_k < k:
                pad = top_vals.new_zeros((top_vals.shape[0], k - top_k))
                top_vals = torch.cat([top_vals, pad], dim=1)
                top_idx = torch.cat([top_idx, top_idx.new_zeros((top_idx.shape[0], k - top_k))], dim=1)
                valid_top = torch.cat([valid_top, valid_top.new_zeros((valid_top.shape[0], k - top_k))], dim=1)
            top_vals_clamped = top_vals.clamp(-8.0, 8.0)
            top_probs = torch.sigmoid(top_vals_clamped).masked_fill(~valid_top, 0.0)
            prob_sum = (torch.sigmoid(flat_score).masked_fill(~flat_mask, 0.0)).sum(dim=1)
            prob_sqrt = prob_sum / valid_count.sqrt()
            max_val = top_vals_clamped[:, :1].squeeze(1)
            mean_top = top_vals_clamped.mean(dim=1)
            lse = torch.logsumexp(masked_score, dim=1) - valid_count.log()
            lse = torch.where(has_valid & torch.isfinite(lse), lse, torch.zeros_like(lse)).clamp(-8.0, 8.0)
            soft_ge0 = (torch.sigmoid(4.0 * flat_score).masked_fill(~flat_mask, 0.0)).sum(dim=1)
            lane_feat = torch.cat(
                [
                    top_vals_clamped / 4.0,
                    top_probs,
                    max_val.unsqueeze(1) / 4.0,
                    mean_top.unsqueeze(1) / 4.0,
                    lse.unsqueeze(1) / 4.0,
                    prob_sum.unsqueeze(1) / valid_count.sqrt().unsqueeze(1),
                    prob_sqrt.unsqueeze(1),
                    soft_ge0.unsqueeze(1) / valid_count.sqrt().unsqueeze(1),
                ],
                dim=1,
            )
            if self.count_use_explicit_aux:
                soft = torch.sigmoid(flat_score).masked_fill(~flat_mask, 0.0)
                sqrt_valid = valid_count.sqrt()
                top_denom = top_probs.sum(dim=1).clamp_min(1.0e-6)

                def gather_top(mat: torch.Tensor | None) -> torch.Tensor:
                    if mat is None:
                        return top_vals_clamped.new_zeros(top_vals_clamped.shape)
                    flat_mat = mat.flatten(1)
                    return torch.gather(flat_mat, dim=1, index=top_idx).masked_fill(~valid_top, 0.0)

                def top_weighted_mean(top_mat: torch.Tensor) -> torch.Tensor:
                    return (top_mat * top_probs).sum(dim=1) / top_denom

                def soft_sum(mat: torch.Tensor | None) -> torch.Tensor:
                    if mat is None:
                        return flat_score.new_zeros((flat_score.shape[0],))
                    return (soft * mat.flatten(1)).sum(dim=1) / sqrt_valid

                rc_top = gather_top(rc_pair)
                degree_top = gather_top(degree_pair)
                ts_signed_top = gather_top(ts_delta_scaled)
                ts_abs_top = gather_top(ts_delta_abs_scaled)
                aux_feat = torch.stack(
                    [
                        top_weighted_mean(rc_top),
                        soft_sum(rc_pair),
                        rc_top.max(dim=1).values,
                        top_weighted_mean(degree_top),
                        soft_sum(degree_pair),
                        top_weighted_mean(ts_signed_top),
                        top_weighted_mean(ts_abs_top),
                        soft_sum(ts_delta_abs_scaled),
                    ],
                    dim=1,
                )
                lane_feat = torch.cat([lane_feat, aux_feat], dim=1)
            features.append(lane_feat.to(dtype=dtype))
        hist = torch.stack(features, dim=1)
        logits = self.count_pair_histogram_head(hist.reshape(hist.shape[0] * 3, hist.shape[-1]))
        return logits.view(hist.shape[0], 3, self.count_max + 1)

    def forward(
        self,
        pair: torch.Tensor,
        atom: torch.Tensor,
        atom_mask: torch.Tensor,
        r_bond: torch.Tensor | None = None,
        main_change_score: torch.Tensor | None = None,
        rc_logits: torch.Tensor | None = None,
        degree_change: torch.Tensor | None = None,
        ts_delta: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        action_logits = symmetrize_pair(self.action_head(pair))
        pair_score = symmetrize_zero_diagonal(self.pair_score_head(pair).squeeze(-1))
        mask = atom_mask.to(device=atom.device, dtype=atom.dtype)
        pooled = (atom * mask.unsqueeze(-1)).sum(dim=1) / mask.sum(dim=1, keepdim=True).clamp_min(1.0)
        typed_count_raw = self.typed_count_head(pooled).view(atom.shape[0], 3, self.count_max + 1)
        base_count_logits = typed_count_raw
        pair_set_count_logits = None
        pair_histogram_count_logits = None
        if self.count_pair_set_head is not None and r_bond is not None:
            pair_set_summary = self._count_pair_set_summary(
                pair=pair,
                action_logits=action_logits,
                pair_score=pair_score,
                atom_mask=atom_mask,
                r_bond=r_bond,
                main_change_score=main_change_score,
            )
            if self.count_pair_set_global_proj is not None:
                pair_set_summary = pair_set_summary + self.count_pair_set_global_proj(pooled).unsqueeze(1)
            pair_set_count_logits = self.count_pair_set_head(pair_set_summary)
            fusion = self.count_pair_set_fusion
            if fusion in {"replace", "pair_set", "pairset", "pair_set_only", "pairset_only"}:
                zero_anchor = base_count_logits.sum() * 0.0
                if self.count_pair_set_fusion_logit is not None:
                    zero_anchor = zero_anchor + self.count_pair_set_fusion_logit.sum().to(
                        device=base_count_logits.device,
                        dtype=base_count_logits.dtype,
                    ) * 0.0
                typed_count_raw = pair_set_count_logits + zero_anchor
            elif fusion in {"gated", "gate", "learned_gate"} and self.count_pair_set_fusion_logit is not None:
                gate = torch.sigmoid(self.count_pair_set_fusion_logit).to(
                    device=typed_count_raw.device,
                    dtype=typed_count_raw.dtype,
                )
                typed_count_raw = (1.0 - gate.unsqueeze(0)) * typed_count_raw + gate.unsqueeze(0) * pair_set_count_logits
            else:
                typed_count_raw = typed_count_raw + pair_set_count_logits
        if self.count_pair_histogram_head is not None and r_bond is not None:
            pair_histogram_count_logits = self._count_pair_histogram_logits(
                action_logits=action_logits,
                pair_score=pair_score,
                atom_mask=atom_mask,
                r_bond=r_bond,
                main_change_score=main_change_score,
                rc_logits=rc_logits,
                degree_change=degree_change,
                ts_delta=ts_delta,
            )
            fusion = self.count_pair_histogram_fusion
            if fusion in {"replace", "histogram", "histogram_only", "pair_histogram"}:
                typed_count_raw = pair_histogram_count_logits + base_count_logits.sum() * 0.0
            elif fusion in {"gated", "gate", "learned_gate"} and self.count_pair_histogram_fusion_logit is not None:
                gate = torch.sigmoid(self.count_pair_histogram_fusion_logit).to(
                    device=typed_count_raw.device,
                    dtype=typed_count_raw.dtype,
                )
                typed_count_raw = (1.0 - gate.unsqueeze(0)) * typed_count_raw + gate.unsqueeze(0) * pair_histogram_count_logits
            else:
                typed_count_raw = typed_count_raw + pair_histogram_count_logits
        if self.count_summary_head is not None and r_bond is not None:
            summary = self._count_pair_summary(
                action_logits=action_logits,
                pair_score=pair_score,
                atom_mask=atom_mask,
                r_bond=r_bond,
                main_change_score=main_change_score,
            )
            typed_count_raw = typed_count_raw + self.count_summary_head(summary).view(atom.shape[0], 3, self.count_max + 1)
        typed_count_logits = typed_count_raw
        out = {
            "product_editset_action_logits": action_logits,
            "product_editset_pair_score": pair_score,
            "product_editset_typed_count_logits": typed_count_logits,
            "product_editset_base_count_logits": base_count_logits,
        }
        if pair_set_count_logits is not None:
            out["product_editset_pair_set_count_logits"] = pair_set_count_logits
            if self.count_pair_set_fusion_logit is not None:
                out["product_editset_count_pair_set_fusion_gate"] = torch.sigmoid(
                    self.count_pair_set_fusion_logit
                ).view(3)
        if pair_histogram_count_logits is not None:
            out["product_editset_pair_histogram_count_logits"] = pair_histogram_count_logits
            if self.count_pair_histogram_fusion_logit is not None:
                out["product_editset_count_pair_histogram_fusion_gate"] = torch.sigmoid(
                    self.count_pair_histogram_fusion_logit
                ).view(3)
        return out

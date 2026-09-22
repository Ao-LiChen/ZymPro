from __future__ import annotations

import math

import torch
from torch import nn

from .feature_extractors import (
    ENZYME_SEQUENCE_META_DIM,
    AtomFeatureEmbedder,
    build_atom_feature_embedding,
)
from .symmetry import symmetrize_pair


class GaussianBasisEmbedding(nn.Module):
    def __init__(self, num_bins: int = 32, min_value: float = 0.0, max_value: float = 40.0, width: float | None = None) -> None:
        super().__init__()
        centers = torch.linspace(min_value, max_value, num_bins)
        self.register_buffer("centers", centers, persistent=False)
        self.width = float(width if width is not None else (max_value - min_value) / max(num_bins - 1, 1))

    def forward(self, distances: torch.Tensor) -> torch.Tensor:
        d = torch.nan_to_num(distances.float(), nan=float(self.centers[-1]), posinf=float(self.centers[-1]))
        d = d.clamp(min=float(self.centers[0]), max=float(self.centers[-1]))
        return torch.exp(-0.5 * ((d.unsqueeze(-1) - self.centers.to(d.device)) / self.width) ** 2)


class CrossPairBiasBuilder(nn.Module):
    def __init__(self, d_pair: int, rbf_bins: int = 32, share_re_er_projection: bool = True) -> None:
        super().__init__()
        self.rbf = GaussianBasisEmbedding(rbf_bins)
        self.re_proj = nn.Sequential(nn.Linear(rbf_bins, d_pair), nn.GELU(), nn.Linear(d_pair, d_pair))
        self.er_proj = self.re_proj if share_re_er_projection else nn.Sequential(nn.Linear(rbf_bins, d_pair), nn.GELU(), nn.Linear(d_pair, d_pair))
        self.share_re_er_projection = share_re_er_projection

    def forward(self, d_re: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        rbf = self.rbf(d_re)
        b_re = self.re_proj(rbf)
        if self.share_re_er_projection:
            b_er = b_re.transpose(1, 2)
        else:
            b_er = self.er_proj(rbf).transpose(1, 2)
        return b_re, b_er


class PairBiasedAxialAttention(nn.Module):
    """Self-attention along one cross-pair axis with intra-entity pair bias."""

    def __init__(
        self,
        d_pair: int,
        num_heads: int,
        dropout: float = 0.0,
        pair_bias_max: float = 8.0,
    ) -> None:
        super().__init__()
        if int(d_pair) % int(num_heads) != 0:
            raise ValueError(f"d_pair={d_pair} must be divisible by num_heads={num_heads}")
        self.d_pair = int(d_pair)
        self.num_heads = int(num_heads)
        self.head_dim = self.d_pair // self.num_heads
        self.scale = self.head_dim**-0.5
        self.pair_bias_max = max(0.0, float(pair_bias_max))
        self.norm = nn.LayerNorm(self.d_pair)
        self.qkv = nn.Linear(self.d_pair, 3 * self.d_pair)
        self.pair_bias_proj = nn.Linear(self.d_pair, self.num_heads, bias=False)
        self.out_proj = nn.Linear(self.d_pair, self.d_pair)
        self.dropout = nn.Dropout(float(dropout))

    def project_pair_bias(self, pair: torch.Tensor) -> torch.Tensor:
        bias = self.pair_bias_proj(pair).permute(0, 3, 1, 2).contiguous()
        if self.pair_bias_max > 0.0:
            bias = bias.clamp(min=-self.pair_bias_max, max=self.pair_bias_max)
        return bias

    def forward(
        self,
        x: torch.Tensor,
        pair_bias: torch.Tensor,
        valid_mask: torch.Tensor,
    ) -> torch.Tensor:
        if x.ndim != 3:
            raise ValueError(f"x must have shape (batch, length, d_pair), got {tuple(x.shape)}")
        batch, length, _ = x.shape
        if pair_bias.shape != (batch, self.num_heads, length, length):
            raise ValueError(
                "pair_bias must have shape "
                f"{(batch, self.num_heads, length, length)}, got {tuple(pair_bias.shape)}"
            )
        if valid_mask.shape != (batch, length):
            raise ValueError(f"valid_mask must have shape {(batch, length)}, got {tuple(valid_mask.shape)}")

        qkv = self.qkv(self.norm(x))
        qkv = qkv.view(batch, length, 3, self.num_heads, self.head_dim)
        q, k, value = qkv.unbind(dim=2)
        q = q.transpose(1, 2)
        k = k.transpose(1, 2)
        value = value.transpose(1, 2)

        logits = torch.matmul(q, k.transpose(-1, -2)) * self.scale
        logits = logits + pair_bias.to(device=logits.device, dtype=logits.dtype)
        key_mask = valid_mask[:, None, None, :].to(device=logits.device)
        logits = logits.masked_fill(~key_mask, -torch.finfo(logits.dtype).max)

        has_key = valid_mask.any(dim=-1)
        if not bool(has_key.all().item()):
            logits = torch.where(has_key[:, None, None, None], logits, torch.zeros_like(logits))
        weights = torch.softmax(logits.float(), dim=-1).to(dtype=logits.dtype)
        weights = weights * key_mask.to(dtype=weights.dtype)
        weights = self.dropout(weights)

        out = torch.matmul(weights, value)
        out = out.transpose(1, 2).reshape(batch, length, self.d_pair)
        out = self.out_proj(out)
        return out * valid_mask.to(device=out.device, dtype=out.dtype).unsqueeze(-1)


class AxialCrossPairBuilder(nn.Module):
    """Construct atom-residue pair states without assuming cross geometry."""

    def __init__(
        self,
        d_model: int,
        d_pair: int,
        num_heads: int = 4,
        dropout: float = 0.0,
        gate_init: float = 0.1,
        chunk_size: int = 16,
        pair_bias_max: float = 8.0,
    ) -> None:
        super().__init__()
        if not -1.0 < float(gate_init) < 1.0:
            raise ValueError("gate_init must lie strictly between -1 and 1")
        self.d_pair = int(d_pair)
        self.chunk_size = max(1, int(chunk_size))
        self.reactant_proj = nn.Linear(int(d_model), self.d_pair)
        self.enzyme_proj = nn.Linear(int(d_model), self.d_pair)
        self.atom_axis_attention = PairBiasedAxialAttention(
            self.d_pair,
            int(num_heads),
            dropout=float(dropout),
            pair_bias_max=float(pair_bias_max),
        )
        self.residue_axis_attention = PairBiasedAxialAttention(
            self.d_pair,
            int(num_heads),
            dropout=float(dropout),
            pair_bias_max=float(pair_bias_max),
        )
        raw_gate = math.atanh(float(gate_init))
        self.atom_axis_gate = nn.Parameter(torch.tensor(raw_gate))
        self.residue_axis_gate = nn.Parameter(torch.tensor(raw_gate))
        self.atom_axis_norm = nn.LayerNorm(self.d_pair)
        self.residue_axis_norm = nn.LayerNorm(self.d_pair)

    @property
    def atom_gate_value(self) -> torch.Tensor:
        return torch.tanh(self.atom_axis_gate)

    @property
    def residue_gate_value(self) -> torch.Tensor:
        return torch.tanh(self.residue_axis_gate)

    def direct_context(
        self,
        r0: torch.Tensor,
        e0: torch.Tensor,
        atom_mask: torch.Tensor,
        residue_mask: torch.Tensor,
    ) -> torch.Tensor:
        """Product-free direct atom-residue context before axial mixing."""
        cross_mask = atom_mask[:, :, None] & residue_mask[:, None, :]
        cross_pair = (
            self.reactant_proj(r0)[:, :, None, :]
            + self.enzyme_proj(e0)[:, None, :, :]
        )
        return cross_pair * cross_mask.to(dtype=cross_pair.dtype).unsqueeze(-1)

    def _attend_over_atoms(
        self,
        cross_pair: torch.Tensor,
        b_rr: torch.Tensor,
        atom_mask: torch.Tensor,
        residue_mask: torch.Tensor,
    ) -> torch.Tensor:
        batch, num_atoms, num_residues, _ = cross_pair.shape
        base_bias = self.atom_axis_attention.project_pair_bias(b_rr)
        chunks: list[torch.Tensor] = []
        for start in range(0, num_residues, self.chunk_size):
            stop = min(start + self.chunk_size, num_residues)
            width = stop - start
            x = cross_pair[:, :, start:stop, :].permute(0, 2, 1, 3).reshape(
                batch * width, num_atoms, self.d_pair
            )
            group_mask = residue_mask[:, start:stop, None]
            valid = (atom_mask[:, None, :] & group_mask).reshape(batch * width, num_atoms)
            bias = base_bias[:, None, :, :, :].expand(
                batch, width, -1, -1, -1
            ).reshape(batch * width, base_bias.shape[1], num_atoms, num_atoms)
            out = self.atom_axis_attention(x, bias, valid)
            out = out.reshape(batch, width, num_atoms, self.d_pair).permute(0, 2, 1, 3)
            chunks.append(out)
        return torch.cat(chunks, dim=2)

    def _attend_over_residues(
        self,
        cross_pair: torch.Tensor,
        b_ee: torch.Tensor,
        atom_mask: torch.Tensor,
        residue_mask: torch.Tensor,
    ) -> torch.Tensor:
        batch, num_atoms, num_residues, _ = cross_pair.shape
        base_bias = self.residue_axis_attention.project_pair_bias(b_ee)
        chunks: list[torch.Tensor] = []
        for start in range(0, num_atoms, self.chunk_size):
            stop = min(start + self.chunk_size, num_atoms)
            width = stop - start
            x = cross_pair[:, start:stop, :, :].reshape(batch * width, num_residues, self.d_pair)
            group_mask = atom_mask[:, start:stop, None]
            valid = (residue_mask[:, None, :] & group_mask).reshape(batch * width, num_residues)
            bias = base_bias[:, None, :, :, :].expand(
                batch, width, -1, -1, -1
            ).reshape(batch * width, base_bias.shape[1], num_residues, num_residues)
            out = self.residue_axis_attention(x, bias, valid)
            chunks.append(out.reshape(batch, width, num_residues, self.d_pair))
        return torch.cat(chunks, dim=1)

    def forward(
        self,
        r0: torch.Tensor,
        e0: torch.Tensor,
        b_rr0: torch.Tensor,
        b_ee0: torch.Tensor,
        atom_mask: torch.Tensor,
        residue_mask: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        cross_mask = atom_mask[:, :, None] & residue_mask[:, None, :]
        cross_pair = self.direct_context(r0, e0, atom_mask, residue_mask)

        atom_update = self._attend_over_atoms(cross_pair, b_rr0, atom_mask, residue_mask)
        cross_pair = self.atom_axis_norm(
            cross_pair + self.atom_gate_value.to(dtype=cross_pair.dtype) * atom_update
        )
        cross_pair = cross_pair * cross_mask.to(dtype=cross_pair.dtype).unsqueeze(-1)

        residue_update = self._attend_over_residues(cross_pair, b_ee0, atom_mask, residue_mask)
        cross_pair = self.residue_axis_norm(
            cross_pair + self.residue_gate_value.to(dtype=cross_pair.dtype) * residue_update
        )
        cross_pair = cross_pair * cross_mask.to(dtype=cross_pair.dtype).unsqueeze(-1)
        return cross_pair, cross_pair.transpose(1, 2).contiguous()


class ReactantGraphPairMetadataResidual(nn.Module):
    """Zero-init additive topology and bond-detail input for ``B_RR0``."""

    # Cached UniMol2 dense edge features apply per-column offsets after the
    # raw [bond type, stereo, conjugated] categorical values.  Non-edges are 2.
    _STEREO_OFFSET = 20
    _CONJUGATION_OFFSET = 36

    def __init__(self, d_pair: int, *, max_shortest_path: int = 15) -> None:
        super().__init__()
        self.max_shortest_path = int(max_shortest_path)
        self.shortest_path_emb = nn.Embedding(self.max_shortest_path + 2, d_pair)
        # Index 0 is no bond; valid bond categories are shifted by one.
        self.bond_stereo_emb = nn.Embedding(7, d_pair)
        self.bond_conjugation_emb = nn.Embedding(3, d_pair)
        for module in (
            self.shortest_path_emb,
            self.bond_stereo_emb,
            self.bond_conjugation_emb,
        ):
            nn.init.zeros_(module.weight)

    def forward(
        self,
        features: dict[str, torch.Tensor],
        reference: torch.Tensor,
    ) -> torch.Tensor:
        required = ("R_shortest_path_matrix", "R_unimol2_edge_feat", "R_atom_mask")
        missing = [key for key in required if key not in features]
        if missing:
            raise KeyError(
                "reactant graph pair metadata requires " + ", ".join(missing)
            )
        shortest = features["R_shortest_path_matrix"].to(
            device=reference.device,
            dtype=torch.float32,
        )
        edge_feat = features["R_unimol2_edge_feat"].to(device=reference.device)
        expected_pair = tuple(reference.shape[:3])
        if tuple(shortest.shape) != expected_pair:
            raise ValueError(
                f"R_shortest_path_matrix must have shape {expected_pair}, "
                f"got={tuple(shortest.shape)}"
            )
        if tuple(edge_feat.shape[:3]) != expected_pair or int(edge_feat.shape[-1]) < 3:
            raise ValueError(
                "R_unimol2_edge_feat must have shape [batch,atom,atom,>=3], "
                f"got={tuple(edge_feat.shape)}"
            )

        atom_mask = features["R_atom_mask"].to(device=reference.device).bool()
        pair_mask = atom_mask[:, :, None] & atom_mask[:, None, :]
        diagonal = torch.eye(
            int(reference.shape[1]),
            device=reference.device,
            dtype=torch.bool,
        ).unsqueeze(0)
        pair_mask = pair_mask & ~diagonal

        disconnected = self.max_shortest_path + 1
        shortest_index = torch.nan_to_num(
            shortest,
            nan=float(disconnected),
            posinf=float(disconnected),
            neginf=0.0,
        ).round().long().clamp_min(0)
        shortest_index = torch.where(
            shortest_index <= self.max_shortest_path,
            shortest_index,
            torch.full_like(shortest_index, disconnected),
        )
        delta = self.shortest_path_emb(shortest_index)

        # Dense edge rows use >=4 for a real bond; 2 is the non-edge sentinel.
        edge_mask = (edge_feat[..., 0].long() >= 4) & pair_mask
        if "R_unimol2_raw_available" in features:
            edge_mask = edge_mask & features["R_unimol2_raw_available"].to(
                device=reference.device
            ).bool()[:, None, None]
        stereo_index = (edge_feat[..., 1].long() - self._STEREO_OFFSET).clamp(0, 5) + 1
        stereo_index = torch.where(edge_mask, stereo_index, torch.zeros_like(stereo_index))
        conjugation_index = (
            edge_feat[..., 2].long() - self._CONJUGATION_OFFSET
        ).clamp(0, 1) + 1
        conjugation_index = torch.where(
            edge_mask,
            conjugation_index,
            torch.zeros_like(conjugation_index),
        )
        bond_delta = (
            self.bond_stereo_emb(stereo_index)
            + self.bond_conjugation_emb(conjugation_index)
        ) * edge_mask.unsqueeze(-1).to(dtype=reference.dtype)
        delta = delta + bond_delta
        delta = delta.to(dtype=reference.dtype) * pair_mask.unsqueeze(-1).to(
            dtype=reference.dtype
        )
        return symmetrize_pair(delta)


class InteractionMemoryInit(nn.Module):
    def __init__(
        self,
        r_atom_dim: int,
        r_pair_dim: int,
        e_res_dim: int,
        e_pair_dim: int,
        d_model: int = 256,
        d_pair: int = 128,
        use_atom_features: bool = True,
        use_charge: bool = True,
        use_chirality: bool = False,
        use_reactant_graph_atom_metadata: bool = False,
        use_reactant_graph_pair_metadata: bool = False,
        use_enzyme_site_scores: bool = False,
        use_enzyme_global_token_context: bool = False,
        use_enzyme_sequence_meta: bool = False,
        use_enzyme_residue_meta: bool = False,
        share_re_er_projection: bool = True,
        condition_on_reactant_distance: bool = False,
        reactant_distance_rbf: bool = True,
        reactant_distance_num_rbf: int = 32,
        reactant_distance_cutoff_A: float = 40.0,
        distance_scale_A: float = 10.0,
        cross_pair_init_mode: str = "distance_rbf",
        cross_pair_num_heads: int = 4,
        cross_pair_dropout: float = 0.0,
        cross_pair_gate_init: float = 0.1,
        cross_pair_chunk_size: int = 16,
        cross_pair_bias_max: float = 8.0,
        cross_pair_log_diagnostics: bool = False,
    ) -> None:
        super().__init__()
        self.d_model = d_model
        self.d_pair = d_pair
        self.atom_feature_embedder = (
            AtomFeatureEmbedder(
                r_atom_dim,
                use_charge=use_charge,
                use_chirality=use_chirality,
                use_graph_metadata=bool(use_reactant_graph_atom_metadata),
            )
            if use_atom_features
            else None
        )
        self.proj_e = nn.Linear(e_res_dim, d_model)
        self.enzyme_site_score_proj = (
            nn.Linear(2, d_model, bias=False)
            if bool(use_enzyme_site_scores)
            else None
        )
        if self.enzyme_site_score_proj is not None:
            nn.init.zeros_(self.enzyme_site_score_proj.weight)
        self.enzyme_global_token_proj = (
            nn.Sequential(
                nn.LayerNorm(3 * int(e_res_dim)),
                nn.Linear(3 * int(e_res_dim), d_model, bias=False),
            )
            if bool(use_enzyme_global_token_context)
            else None
        )
        if self.enzyme_global_token_proj is not None:
            nn.init.zeros_(self.enzyme_global_token_proj[-1].weight)
        self.enzyme_sequence_meta_proj = (
            nn.Linear(ENZYME_SEQUENCE_META_DIM, d_model, bias=False)
            if bool(use_enzyme_sequence_meta)
            else None
        )
        if self.enzyme_sequence_meta_proj is not None:
            nn.init.zeros_(self.enzyme_sequence_meta_proj.weight)
        self.enzyme_residue_meta_proj = (
            nn.Linear(4, d_model, bias=False)
            if bool(use_enzyme_residue_meta)
            else None
        )
        if self.enzyme_residue_meta_proj is not None:
            nn.init.zeros_(self.enzyme_residue_meta_proj.weight)
        self.proj_r = nn.Linear(r_atom_dim, d_model)
        self.proj_bee = nn.Linear(e_pair_dim, d_pair)
        self.proj_brr = nn.Linear(r_pair_dim, d_pair)
        self.reactant_graph_pair_metadata = (
            ReactantGraphPairMetadataResidual(d_pair)
            if bool(use_reactant_graph_pair_metadata)
            else None
        )
        mode_aliases = {
            "rbf": "distance_rbf",
            "distance": "distance_rbf",
            "axial": "axial_attention",
            "axial_cross_pair": "axial_attention",
            "direct_axial_residual": "distance_rbf_plus_axial_residual",
            "memres": "distance_rbf_plus_axial_residual",
        }
        self.cross_pair_init_mode = mode_aliases.get(
            str(cross_pair_init_mode or "distance_rbf").lower(),
            str(cross_pair_init_mode or "distance_rbf").lower(),
        )
        self.cross_pair_log_diagnostics = bool(cross_pair_log_diagnostics)
        self.last_cross_pair_diagnostics: dict[str, torch.Tensor] = {}
        self.axial_residual_builder: AxialCrossPairBuilder | None = None
        self.register_parameter("gamma_mem", None)
        if self.cross_pair_init_mode == "distance_rbf":
            self.cross_builder: nn.Module = CrossPairBiasBuilder(
                d_pair,
                share_re_er_projection=share_re_er_projection,
            )
        elif self.cross_pair_init_mode == "axial_attention":
            self.cross_builder = AxialCrossPairBuilder(
                d_model=d_model,
                d_pair=d_pair,
                num_heads=int(cross_pair_num_heads),
                dropout=float(cross_pair_dropout),
                gate_init=float(cross_pair_gate_init),
                chunk_size=int(cross_pair_chunk_size),
                pair_bias_max=float(cross_pair_bias_max),
            )
        elif self.cross_pair_init_mode == "distance_rbf_plus_axial_residual":
            # Keep the pre-axial builder under its original module name so that
            # all public checkpoint keys remain load-compatible.
            self.cross_builder = CrossPairBiasBuilder(
                d_pair,
                share_re_er_projection=share_re_er_projection,
            )
            self.axial_residual_builder = AxialCrossPairBuilder(
                d_model=d_model,
                d_pair=d_pair,
                num_heads=int(cross_pair_num_heads),
                dropout=float(cross_pair_dropout),
                gate_init=float(cross_pair_gate_init),
                chunk_size=int(cross_pair_chunk_size),
                pair_bias_max=float(cross_pair_bias_max),
            )
            self.gamma_mem = nn.Parameter(torch.zeros((), dtype=torch.float32))
        else:
            raise ValueError(f"unsupported cross-pair initialization mode: {cross_pair_init_mode}")
        self.condition_on_reactant_distance = bool(condition_on_reactant_distance)
        self.distance_scale_A = float(distance_scale_A)
        self.reactant_distance_rbf_enabled = bool(reactant_distance_rbf)
        if self.condition_on_reactant_distance:
            rbf_bins = int(reactant_distance_num_rbf)
            if not self.reactant_distance_rbf_enabled:
                rbf_bins = 1
            self.reactant_distance_rbf = GaussianBasisEmbedding(
                num_bins=rbf_bins,
                min_value=0.0,
                max_value=float(reactant_distance_cutoff_A),
            )
            self.reactant_distance_proj = nn.Sequential(
                nn.Linear(rbf_bins, d_pair),
                nn.GELU(),
                nn.Linear(d_pair, d_pair),
            )
        else:
            self.reactant_distance_rbf = None
            self.reactant_distance_proj = None

    def forward(self, features: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
        r_atom = features["R_atom_rep"]
        atom_emb = build_atom_feature_embedding(self.atom_feature_embedder, features)
        if atom_emb is not None:
            r_atom = r_atom + atom_emb.to(dtype=r_atom.dtype)
        e_cond = self.proj_e(features["E_res_rep"])
        if self.enzyme_site_score_proj is not None:
            if "E_site_head_prob" not in features:
                raise KeyError(
                    "use_enzyme_site_scores=true requires E_site_head_prob"
                )
            site_score = features["E_site_head_prob"].to(
                device=e_cond.device,
                dtype=e_cond.dtype,
            )
            expected = (*e_cond.shape[:2], 2)
            if tuple(site_score.shape) != expected:
                raise ValueError(
                    "E_site_head_prob must have shape [batch,residue,2], "
                    f"expected={expected} got={tuple(site_score.shape)}"
                )
            site_delta = self.enzyme_site_score_proj(site_score)
            site_mask = features["E_pocket_mask"].to(device=e_cond.device).bool()
            e_cond = e_cond + site_delta * site_mask.unsqueeze(-1).to(
                dtype=e_cond.dtype
            )
        if self.enzyme_global_token_proj is not None:
            global_keys = (
                "E_global_rep",
                "E_active_global_rep",
                "E_binding_global_rep",
            )
            missing = [key for key in global_keys if key not in features]
            if missing:
                raise KeyError(
                    "use_enzyme_global_token_context=true requires "
                    + ", ".join(missing)
                )
            global_parts = [
                features[key].to(device=e_cond.device, dtype=e_cond.dtype)
                for key in global_keys
            ]
            expected_width = int(self.proj_e.in_features)
            bad_shapes = {
                key: tuple(value.shape)
                for key, value in zip(global_keys, global_parts)
                if value.ndim != 2
                or int(value.shape[0]) != int(e_cond.shape[0])
                or int(value.shape[1]) != expected_width
            }
            if bad_shapes:
                raise ValueError(
                    "enzyme global token context must contain three "
                    f"[batch,{expected_width}] tensors, got {bad_shapes}"
                )
            global_delta = self.enzyme_global_token_proj(
                torch.cat(global_parts, dim=-1)
            )
            global_mask = features["E_pocket_mask"].to(
                device=e_cond.device
            ).bool()
            e_cond = e_cond + global_delta[:, None, :] * global_mask.unsqueeze(
                -1
            ).to(dtype=e_cond.dtype)
        if self.enzyme_sequence_meta_proj is not None:
            if "E_sequence_meta" not in features:
                raise KeyError(
                    "use_enzyme_sequence_meta=true requires E_sequence_meta"
                )
            sequence_meta = features["E_sequence_meta"].to(
                device=e_cond.device,
                dtype=e_cond.dtype,
            )
            expected = (int(e_cond.shape[0]), ENZYME_SEQUENCE_META_DIM)
            if tuple(sequence_meta.shape) != expected:
                raise ValueError(
                    f"E_sequence_meta must have shape {expected}, "
                    f"got={tuple(sequence_meta.shape)}"
                )
            length_feature = torch.log1p(
                sequence_meta[:, :1].clamp_min(0.0)
            ) / math.log1p(1500.0)
            sequence_input = torch.cat(
                (length_feature, sequence_meta[:, 1:]),
                dim=-1,
            )
            sequence_delta = self.enzyme_sequence_meta_proj(sequence_input)
            sequence_mask = features["E_pocket_mask"].to(
                device=e_cond.device
            ).bool()
            e_cond = e_cond + sequence_delta[:, None, :] * sequence_mask.unsqueeze(
                -1
            ).to(dtype=e_cond.dtype)
        if self.enzyme_residue_meta_proj is not None:
            residue_keys = (
                "E_pocket_indices",
                "E_awsem_residue_energy",
                "E_sequence_meta",
            )
            missing = [key for key in residue_keys if key not in features]
            if missing:
                raise KeyError(
                    "use_enzyme_residue_meta=true requires " + ", ".join(missing)
                )
            pocket_indices = features["E_pocket_indices"].to(
                device=e_cond.device,
                dtype=e_cond.dtype,
            )
            residue_energy = features["E_awsem_residue_energy"].to(
                device=e_cond.device,
                dtype=e_cond.dtype,
            )
            expected_indices = tuple(e_cond.shape[:2])
            expected_energy = (*expected_indices, 3)
            if tuple(pocket_indices.shape) != expected_indices:
                raise ValueError(
                    f"E_pocket_indices must have shape {expected_indices}, "
                    f"got={tuple(pocket_indices.shape)}"
                )
            if tuple(residue_energy.shape) != expected_energy:
                raise ValueError(
                    f"E_awsem_residue_energy must have shape {expected_energy}, "
                    f"got={tuple(residue_energy.shape)}"
                )
            sequence_meta = features["E_sequence_meta"].to(
                device=e_cond.device,
                dtype=e_cond.dtype,
            )
            expected_sequence = (int(e_cond.shape[0]), ENZYME_SEQUENCE_META_DIM)
            if tuple(sequence_meta.shape) != expected_sequence:
                raise ValueError(
                    f"E_sequence_meta must have shape {expected_sequence}, "
                    f"got={tuple(sequence_meta.shape)}"
                )
            sequence_denominator = (sequence_meta[:, :1] - 1.0).clamp_min(1.0)
            normalized_position = pocket_indices / sequence_denominator
            residue_input = torch.cat(
                (normalized_position.unsqueeze(-1), residue_energy / 8.0),
                dim=-1,
            )
            residue_delta = self.enzyme_residue_meta_proj(residue_input)
            residue_mask = features["E_pocket_mask"].to(
                device=e_cond.device
            ).bool()
            e_cond = e_cond + residue_delta * residue_mask.unsqueeze(-1).to(
                dtype=e_cond.dtype
            )
        r0 = self.proj_r(r_atom)

        b_ee0 = symmetrize_pair(self.proj_bee(features["E_pair_rep"]))
        b_rr0 = symmetrize_pair(self.proj_brr(features["R_pair_rep"]))
        if self.reactant_graph_pair_metadata is not None:
            b_rr0 = symmetrize_pair(
                b_rr0 + self.reactant_graph_pair_metadata(features, b_rr0)
            )
        if self.condition_on_reactant_distance and self.reactant_distance_rbf is not None and "D_R" in features:
            d_r_a = features["D_R"].to(dtype=b_rr0.dtype) * self.distance_scale_A
            b_dr = self.reactant_distance_proj(self.reactant_distance_rbf(d_r_a))
            b_rr0 = symmetrize_pair(b_rr0 + b_dr)
        r_mask = features["R_atom_mask"].bool()
        e_mask = features["E_pocket_mask"].bool()
        has_enzyme = e_mask.any(dim=1)
        if "has_enzyme" in features:
            has_enzyme = has_enzyme & features["has_enzyme"].to(device=e_mask.device).bool()
        e_mask = e_mask & has_enzyme[:, None]
        direct_b_re0: torch.Tensor | None = None
        axial_residual_b_re0: torch.Tensor | None = None
        if self.cross_pair_init_mode == "axial_attention":
            b_re0, b_er0 = self.cross_builder(r0, e_cond, b_rr0, b_ee0, r_mask, e_mask)
        elif self.cross_pair_init_mode == "distance_rbf_plus_axial_residual":
            distance_direct_b_re0, _ = self.cross_builder(features["D_RE"])
            direct_b_re0 = distance_direct_b_re0
            if self.axial_residual_builder is None or self.gamma_mem is None:
                raise RuntimeError("memres cross-pair mode was not initialized correctly")
            axial_output_b_re0, _ = self.axial_residual_builder(
                r0,
                e_cond,
                b_rr0,
                b_ee0,
                r_mask,
                e_mask,
            )
            residual_scale = torch.tanh(self.gamma_mem).to(
                device=direct_b_re0.device,
                dtype=direct_b_re0.dtype,
            )
            if bool(features.get("_cross_pair_direct_axial_residual", False)):
                # With no observed E-R geometry, build a genuine direct
                # product-free context from atom/residue states and use axial
                # mixing only as its gated residual.  This preserves the
                # direct + residual semantics instead of replacing the direct
                # branch with a weak gamma-scaled axial feature.
                direct_b_re0 = self.axial_residual_builder.direct_context(
                    r0,
                    e_cond,
                    r_mask,
                    e_mask,
                )
                axial_residual_b_re0 = axial_output_b_re0 - direct_b_re0
                b_re0 = direct_b_re0 + residual_scale * axial_residual_b_re0
            elif bool(features.get("_cross_pair_axial_only", False)):
                # A missing cross distance must not be represented as an
                # artificial 0-A contact. Keep the checkpoint's learned axial
                # gate so the geometry-free branch starts at a stable scale.
                # The zero-valued direct link gives DDP a stable parameter set.
                axial_residual_b_re0 = axial_output_b_re0
                b_re0 = residual_scale * axial_residual_b_re0 + 0.0 * direct_b_re0
            else:
                axial_residual_b_re0 = axial_output_b_re0
                b_re0 = direct_b_re0 + residual_scale * axial_residual_b_re0
            # Enforce RE/ER symmetry after residual fusion. The direct B_RE path
            # remains exactly the pre-axial computation when gamma_mem == 0.
            b_er0 = b_re0.transpose(1, 2).contiguous()
        else:
            b_re0, b_er0 = self.cross_builder(features["D_RE"])
        e_gate = has_enzyme.to(dtype=e_cond.dtype)
        e_cond = e_cond * e_gate[:, None, None]
        b_ee0 = b_ee0 * e_gate[:, None, None, None].to(dtype=b_ee0.dtype)
        b_re0 = b_re0 * e_gate[:, None, None, None].to(dtype=b_re0.dtype)
        b_er0 = b_er0 * e_gate[:, None, None, None].to(dtype=b_er0.dtype)
        if (
            self.cross_pair_init_mode == "distance_rbf_plus_axial_residual"
            and self.cross_pair_log_diagnostics
        ):
            if direct_b_re0 is None or axial_residual_b_re0 is None or self.gamma_mem is None:
                raise RuntimeError("memres diagnostics require initialized direct and residual states")
            cross_mask = r_mask[:, :, None] & e_mask[:, None, :]
            diagnostic_gate = e_gate[:, None, None, None]
            direct_float = (direct_b_re0.detach().float() * diagnostic_gate.float())
            residual_float = (
                axial_residual_b_re0.detach().float() * diagnostic_gate.float()
            )
            zero = direct_float.new_zeros(())
            direct_valid = direct_float[cross_mask]
            residual_valid = residual_float[cross_mask]
            direct_norm = (
                direct_valid.norm(dim=-1).mean() if direct_valid.numel() else zero
            )
            residual_norm = (
                residual_valid.norm(dim=-1).mean() if residual_valid.numel() else zero
            )
            residual_direct_ratio = residual_norm / direct_norm.clamp_min(1.0e-12)
            effective_update_valid = (
                residual_scale.detach().float() * residual_float
            )[cross_mask]
            effective_update_norm = (
                effective_update_valid.norm(dim=-1).mean()
                if effective_update_valid.numel()
                else zero
            )
            effective_valid = b_re0.detach().float()[cross_mask]
            effective_cross_pair_norm = (
                effective_valid.norm(dim=-1).mean()
                if effective_valid.numel()
                else zero
            )
            residual_padding_abs_max = (
                residual_float.abs()
                .masked_fill(cross_mask.unsqueeze(-1), 0.0)
                .amax()
                if residual_float.numel()
                else zero
            )
            transpose_max_error = (
                b_er0.detach().float() - b_re0.detach().float().transpose(1, 2)
            ).abs().amax()
            self.last_cross_pair_diagnostics = {
                "gamma_mem": self.gamma_mem.detach().float(),
                "gamma_mem_tanh": torch.tanh(self.gamma_mem.detach().float()),
                "direct_feature_norm": direct_norm.detach(),
                "axial_residual_norm": residual_norm.detach(),
                "axial_residual_direct_norm_ratio": residual_direct_ratio.detach(),
                "effective_axial_update_norm": effective_update_norm.detach(),
                "effective_cross_pair_norm": effective_cross_pair_norm.detach(),
                "axial_residual_padding_abs_max": residual_padding_abs_max.detach(),
                "cross_pair_transpose_max_error": transpose_max_error.detach(),
            }
        elif self.cross_pair_init_mode == "axial_attention" and self.cross_pair_log_diagnostics:
            cross_mask = r_mask[:, :, None] & e_mask[:, None, :]
            b_re_float = b_re0.detach().float()
            valid_values = b_re_float[cross_mask]
            zero = b_re_float.new_zeros(())
            valid_mean = valid_values.mean() if valid_values.numel() else zero
            valid_variance = valid_values.var(unbiased=False) if valid_values.numel() else zero
            padding_abs_max = b_re_float.abs().masked_fill(cross_mask.unsqueeze(-1), 0.0).amax()
            transpose_max_error = (
                b_er0.detach().float() - b_re_float.transpose(1, 2)
            ).abs().amax()
            self.last_cross_pair_diagnostics = {
                "cross_pair_b_re_mean": valid_mean.detach(),
                "cross_pair_b_re_variance": valid_variance.detach(),
                "cross_pair_b_re_abs_mean": (
                    valid_values.abs().mean().detach() if valid_values.numel() else zero
                ),
                "cross_pair_padding_abs_max": padding_abs_max.detach(),
                "cross_pair_transpose_max_error": transpose_max_error.detach(),
            }
        return {
            "E_cond": e_cond,
            "R0": r0,
            "B_EE0": b_ee0,
            "B_RR0": b_rr0,
            "B_RE0": b_re0,
            "B_ER0": b_er0,
            "R_atom_mask": r_mask,
            "E_pocket_mask": e_mask,
            "has_enzyme": has_enzyme,
        }

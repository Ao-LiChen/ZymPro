from __future__ import annotations

from pathlib import Path
from typing import Any, Literal, Mapping

import torch
from torch import nn

from .hierarchical_interaction_set_scorer import HierarchicalInteractionSetScorer
from .q15_model import ZymProModel


PairInputMode = Literal["rglobal_only", "rglobal_ecfp6_cat"]


class ReactionGlobalInputFusion(nn.Module):
    """Fuse ECFP6 into the pair encoder's reaction-global input.

    ECFP6 is an input representation, never an independently scored scalar
    residual. ``rglobal_only`` preserves the pretrained pair input exactly.
    The concatenation mode projects ``[R_global, ECFP6]`` back to the width
    expected by the existing pair scorer.
    """

    MODES = ("rglobal_only", "rglobal_ecfp6_cat")

    def __init__(
        self,
        *,
        mode: PairInputMode,
        r_global_dim: int,
        ecfp6_dim: int = 1024,
        ecfp_hidden_dim: int = 256,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        if mode not in self.MODES:
            raise ValueError(f"unsupported pair input mode: {mode!r}")
        self.mode = mode
        self.r_global_dim = int(r_global_dim)
        self.ecfp6_dim = int(ecfp6_dim)
        if mode == "rglobal_only":
            self.ecfp_encoder = nn.Identity()
            self.output_projection = nn.Identity()
            self.output_norm = nn.Identity()
        else:
            self.ecfp_encoder = nn.Sequential(
                nn.LayerNorm(self.ecfp6_dim),
                nn.Linear(self.ecfp6_dim, int(ecfp_hidden_dim), bias=False),
                nn.SiLU(),
                nn.Dropout(float(dropout)),
                nn.LayerNorm(int(ecfp_hidden_dim)),
            )
            projection_input_dim = self.r_global_dim + int(ecfp_hidden_dim)
            self.output_projection = nn.Linear(
                projection_input_dim,
                self.r_global_dim,
                bias=False,
            )
            self.output_norm = nn.Identity()
            with torch.no_grad():
                self.output_projection.weight.zero_()
                self.output_projection.weight[:, : self.r_global_dim].copy_(
                    torch.eye(self.r_global_dim)
                )

    def forward(
        self,
        r_global: torch.Tensor,
        ecfp6: torch.Tensor,
    ) -> torch.Tensor:
        if self.mode == "rglobal_only":
            return r_global
        fp_hidden = self.ecfp_encoder(
            ecfp6.to(device=r_global.device, dtype=r_global.dtype)
        )
        fused = torch.cat([r_global, fp_hidden], dim=-1)
        return self.output_norm(self.output_projection(fused))


class FrozenTSExtractor(nn.Module):
    """Run the pretrained TS path once at ``t=0, delta=0`` without gradients."""

    def __init__(
        self,
        geometry_model: ZymProModel,
        *,
        d_model: int,
        d_pair: int,
        drop_cross_geometry: bool,
        force_full_enzyme_mask: bool,
    ) -> None:
        super().__init__()
        if (
            geometry_model.predict_type != "x0_residual"
            or not geometry_model.use_static_reaction_latent
            or not geometry_model.use_path_barrier_corrector
            or geometry_model.reaction_attention is None
            or geometry_model.path_corrector is None
        ):
            raise ValueError(
                "geometry checkpoint must enable x0_residual, static "
                "ReactionAttention, and the path-barrier corrector"
            )
        self.geometry_model = geometry_model
        self.d_model = int(d_model)
        self.d_pair = int(d_pair)
        self.drop_cross_geometry = bool(drop_cross_geometry)
        self.force_full_enzyme_mask = bool(force_full_enzyme_mask)
        self.geometry_model.requires_grad_(False)
        self.geometry_model.eval()

    @classmethod
    def from_geometry_checkpoint(
        cls,
        *,
        checkpoint_path: str | Path,
        checkpoint_key: str = "model",
    ) -> "FrozenTSExtractor":
        checkpoint = torch.load(
            Path(checkpoint_path),
            map_location="cpu",
            weights_only=False,
        )
        config = checkpoint["config"]
        model_config = dict(config["model"])
        contrastive_config = dict(config.get("ts_ec_negatives", {}))

        drop_cross_geometry = bool(
            contrastive_config.get(
                "drop_cross_geometry",
                model_config.pop("ts_drop_cross_geometry", False),
            )
        )
        # The trainer-only switch is not a ZymProModel constructor argument.
        model_config.pop("ts_drop_cross_geometry", None)
        feature_dims = dict(checkpoint["dims"])
        geometry_model = ZymProModel(**feature_dims, **ZymProModel.config_kwargs(model_config))
        state = checkpoint[checkpoint_key]
        if state and all(str(key).startswith("module.") for key in state):
            state = {str(key)[7:]: value for key, value in state.items()}
        geometry_model.load_state_dict(state, strict=True)
        return cls(
            geometry_model,
            d_model=int(model_config.get("d_model", 256)),
            d_pair=int(model_config.get("d_pair", 128)),
            drop_cross_geometry=drop_cross_geometry,
            force_full_enzyme_mask=bool(
                contrastive_config.get("force_full_enzyme_mask", False)
            ),
        )

    def train(self, mode: bool = True) -> "FrozenTSExtractor":
        # Parent ``module.train()`` calls every child recursively.  The frozen
        # trunk must retain inference-time dropout/batch-norm semantics.
        super().train(False)
        self.geometry_model.eval()
        return self

    def _prepare_batch(
        self,
        ts_batch: Mapping[str, torch.Tensor],
    ) -> dict[str, torch.Tensor]:
        batch = dict(ts_batch)
        if self.drop_cross_geometry and "D_RE" in batch:
            batch["D_RE"] = torch.zeros_like(batch["D_RE"])
        if self.force_full_enzyme_mask and "E_pocket_mask" in batch:
            if "E_res_rep" in batch:
                valid_residues = batch["E_res_rep"].detach().abs().sum(dim=-1) > 0
                has_valid_residue = valid_residues.any(dim=1, keepdim=True)
                valid_residues = torch.where(
                    has_valid_residue,
                    valid_residues,
                    batch["E_pocket_mask"].bool(),
                )
            else:
                valid_residues = batch["E_pocket_mask"].bool()
            batch["E_pocket_mask"] = valid_residues
            if "has_enzyme" in batch:
                batch["has_enzyme"] = valid_residues.any(dim=1)
        return batch

    def forward(
        self,
        ts_batch: Mapping[str, torch.Tensor],
    ) -> dict[str, torch.Tensor]:
        batch = self._prepare_batch(ts_batch)
        model = self.geometry_model
        with torch.no_grad():
            model.scheduler.to(batch["D_R"].device)
            feature_batch = model.reactant_feature_batch(batch)
            feature_batch = dict(feature_batch)
            feature_batch["_cross_pair_direct_axial_residual"] = True
            memory = model.memory(feature_batch)
            reaction = model.predict_static_reaction(
                memory=memory,
                reactant_bonds=batch["R_bond_type_matrix"],
            )
            timestep = torch.zeros(
                batch["D_R"].shape[0],
                device=batch["D_R"].device,
                dtype=torch.long,
            )
            zero_residual = torch.zeros_like(batch["D_R"])
            denoised = model.denoise_ts_state(
                batch,
                memory=memory,
                t_t=zero_residual,
                t=timestep,
                self_condition=None,
                bond_probability=None,
                reaction_latent=reaction["reaction_latent"],
            )
            return {
                "atom_residual": (
                    denoised["R_TS_final"] - memory["R0"]
                ).detach(),
                "pair_residual": (
                    denoised["H_T"] - denoised["H_T_initial"]
                ).detach(),
                "corrector_draft": denoised[
                    "path_corrector_delta_draft"
                ].detach(),
                "corrector_corrected": denoised[
                    "path_corrector_delta_corrected"
                ].detach(),
                "atom_mask": memory["R_atom_mask"].detach(),
                "valid_pair_mask": denoised[
                    "path_corrector_valid_pair_mask"
                ].detach(),
                "path_corrector_nfe": denoised["path_corrector_nfe"].detach(),
            }


class TSResidualReadout(nn.Module):
    """Map frozen reaction/denoiser/corrector states to one additive score."""

    def __init__(
        self,
        *,
        d_model: int,
        d_pair: int,
        hidden_dim: int = 192,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.readout = nn.Sequential(
            nn.LayerNorm(int(d_model) + int(d_pair) + 9),
            nn.Linear(int(d_model) + int(d_pair) + 9, int(hidden_dim)),
            nn.SiLU(),
            nn.Dropout(float(dropout)),
            nn.Linear(int(hidden_dim), 1),
        )
        # Loading the existing pair scorer therefore starts from exact
        # ``final_score == pair_score`` while the TS branch learns immediately.
        nn.init.zeros_(self.readout[-1].weight)
        nn.init.zeros_(self.readout[-1].bias)

    @staticmethod
    def _masked_mean(
        values: torch.Tensor,
        mask: torch.Tensor,
        dimensions: tuple[int, ...],
    ) -> torch.Tensor:
        weights = mask.to(device=values.device, dtype=values.dtype)
        numerator = (values * weights.unsqueeze(-1)).sum(dim=dimensions)
        denominator = weights.sum(dim=dimensions).clamp_min(1.0).unsqueeze(-1)
        return numerator / denominator

    def forward(self, frozen: Mapping[str, torch.Tensor]) -> torch.Tensor:
        draft = frozen["corrector_draft"]
        corrected = frozen["corrector_corrected"]
        pair_mask = frozen["valid_pair_mask"]

        def scalar_pair_stats(values: torch.Tensor) -> torch.Tensor:
            weights = pair_mask.to(device=values.device, dtype=values.dtype)
            count = weights.sum(dim=(1, 2)).clamp_min(1.0)
            signed_mean = (values * weights).sum(dim=(1, 2)) / count
            absolute_mean = (values.abs() * weights).sum(dim=(1, 2)) / count
            rms = (
                (values.square() * weights).sum(dim=(1, 2)) / count
            ).clamp_min(0.0).sqrt()
            return torch.stack([signed_mean, absolute_mean, rms], dim=-1)

        corrector_stats = torch.cat(
            [
                scalar_pair_stats(draft),
                scalar_pair_stats(corrected),
                scalar_pair_stats(corrected - draft),
            ],
            dim=-1,
        )
        atom_pool = self._masked_mean(
            frozen["atom_residual"],
            frozen["atom_mask"],
            (1,),
        )
        pair_pool = self._masked_mean(
            frozen["pair_residual"],
            pair_mask,
            (1, 2),
        )
        residual_features = torch.cat(
            [atom_pool, pair_pool, corrector_stats],
            dim=-1,
        )
        return self.readout(residual_features).squeeze(-1)


class PairTSContrastiveScorer(nn.Module):
    """Candidate-independent ``pair + frozen-TS`` compatibility scorer.

    The forward API consumes flat candidate-aligned batches and returns one
    scalar per candidate.  Reaction grouping belongs exclusively to the
    trainer's listwise/contrastive loss and is not visible to this module.
    """

    def __init__(
        self,
        *,
        pair_scorer: HierarchicalInteractionSetScorer,
        ts_extractor: FrozenTSExtractor,
        pair_input_mode: PairInputMode,
        ecfp6_dim: int = 1024,
        ecfp_hidden_dim: int = 256,
        ts_readout_hidden_dim: int = 192,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.pair_scorer = pair_scorer
        self.ts_extractor = ts_extractor
        self.pair_input_mode = pair_input_mode
        r_semantic_input_dim = int(pair_scorer.global_base.r_semantic[1].in_features)
        r_global_dim = r_semantic_input_dim - int(pair_scorer.r_atom_dim)
        self.reaction_global_fusion = ReactionGlobalInputFusion(
            mode=pair_input_mode,
            r_global_dim=r_global_dim,
            ecfp6_dim=int(ecfp6_dim),
            ecfp_hidden_dim=int(ecfp_hidden_dim),
            dropout=float(dropout),
        )
        self.ts_readout = TSResidualReadout(
            d_model=ts_extractor.d_model,
            d_pair=ts_extractor.d_pair,
            hidden_dim=int(ts_readout_hidden_dim),
            dropout=float(dropout),
        )

    @classmethod
    def from_checkpoints(
        cls,
        *,
        pair_checkpoint_path: str | Path,
        geometry_checkpoint_path: str | Path,
        pair_input_mode: PairInputMode,
        geometry_checkpoint_key: str = "model",
        ecfp6_dim: int = 1024,
        ecfp_hidden_dim: int = 256,
        ts_readout_hidden_dim: int = 192,
        dropout: float = 0.1,
    ) -> "PairTSContrastiveScorer":
        pair_checkpoint = torch.load(
            Path(pair_checkpoint_path),
            map_location="cpu",
            weights_only=False,
        )
        scalar_config = dict(
            pair_checkpoint["pair_encoder_config"]["scalar_encoder_config"]
        )
        pair_scorer = HierarchicalInteractionSetScorer(**scalar_config)
        pair_state = pair_checkpoint["model"]
        scalar_prefix = "pair_encoder.scalar_encoder."
        scalar_state: dict[str, torch.Tensor] = {}
        for key, value in pair_state.items():
            clean_key = str(key)
            if clean_key.startswith("module."):
                clean_key = clean_key[7:]
            if clean_key.startswith(scalar_prefix):
                scalar_state[clean_key[len(scalar_prefix) :]] = value
        pair_scorer.load_state_dict(scalar_state, strict=True)

        ts_extractor = FrozenTSExtractor.from_geometry_checkpoint(
            checkpoint_path=geometry_checkpoint_path,
            checkpoint_key=geometry_checkpoint_key,
        )
        return cls(
            pair_scorer=pair_scorer,
            ts_extractor=ts_extractor,
            pair_input_mode=pair_input_mode,
            ecfp6_dim=ecfp6_dim,
            ecfp_hidden_dim=ecfp_hidden_dim,
            ts_readout_hidden_dim=ts_readout_hidden_dim,
            dropout=dropout,
        )

    def train(self, mode: bool = True) -> "PairTSContrastiveScorer":
        super().train(mode)
        self.ts_extractor.eval()
        return self

    def trainable_state_dict(self) -> dict[str, Any]:
        """Checkpoint only trainable discriminator modules, not TS weights."""
        return {
            "format": "zympro_pair_ts_trainable_v1",
            "pair_input_mode": self.pair_input_mode,
            "pair_scorer": self.pair_scorer.state_dict(),
            "reaction_global_fusion": self.reaction_global_fusion.state_dict(),
            "ts_readout": self.ts_readout.state_dict(),
        }

    def trainable_parameters(self):
        """Return the optimizer parameter iterator, excluding frozen TS."""
        return (parameter for parameter in self.parameters() if parameter.requires_grad)

    def load_trainable_state_dict(
        self,
        state: Mapping[str, Any],
        *,
        strict: bool = True,
    ) -> None:
        if state["pair_input_mode"] != self.pair_input_mode:
            raise ValueError(
                "pair input mode mismatch: "
                f"checkpoint={state['pair_input_mode']!r}, model={self.pair_input_mode!r}"
            )
        self.pair_scorer.load_state_dict(state["pair_scorer"], strict=strict)
        self.reaction_global_fusion.load_state_dict(
            state["reaction_global_fusion"], strict=strict
        )
        self.ts_readout.load_state_dict(state["ts_readout"], strict=strict)

    def forward(
        self,
        pair_features: Mapping[str, torch.Tensor],
        ts_batch: Mapping[str, torch.Tensor],
        *,
        return_components: bool = False,
    ) -> torch.Tensor | tuple[torch.Tensor, dict[str, torch.Tensor]]:
        fused_features = dict(pair_features)
        fused_features["R_global"] = self.reaction_global_fusion(
            pair_features["R_global"],
            pair_features["R_ecfp6"],
        )
        pair_score = self.pair_scorer(fused_features).reshape(-1)
        frozen_ts = self.ts_extractor(ts_batch)
        ts_score = self.ts_readout(frozen_ts).reshape(-1)
        if pair_score.shape != ts_score.shape:
            raise ValueError(
                "pair and TS batches must be flat and candidate-aligned: "
                f"pair={tuple(pair_score.shape)}, ts={tuple(ts_score.shape)}"
            )
        final_score = pair_score + ts_score.to(
            device=pair_score.device,
            dtype=pair_score.dtype,
        )
        if not return_components:
            return final_score
        return final_score, {
            "pair_score": pair_score,
            "ts_score": ts_score,
            "path_corrector_nfe": frozen_ts["path_corrector_nfe"],
        }

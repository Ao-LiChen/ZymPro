from __future__ import annotations

import math
from pathlib import Path
from typing import Any, Literal, Mapping

import torch
from torch import nn
from torch.nn import functional as F

from .hierarchical_interaction_set_scorer import HierarchicalInteractionSetScorer
from .q15_model import ZymProModel


PairInputMode = Literal["rglobal_only", "rglobal_ecfp6_cat"]
PairScorerMode = Literal[
    "hierarchical_interaction_set",
    "rglobal_sitepool_cosine",
]


HIERARCHICAL_PAIR_SCORER_MODE = "hierarchical_interaction_set"
SITEPOOL_PAIR_SCORER_MODE = "rglobal_sitepool_cosine"


STANDARD_PAIR_SCORER_CONFIG: dict[str, Any] = {
    "r_global_dim": 768,
    "r_atom_dim": 768,
    "r_pair_dim": 512,
    "r_meta_dim": 10,
    "e_global_dim": 1024,
    "r_atom_token_dim": 1291,
    "r_atom_pair_dim": 512,
    "r_bonded_pair_dim": 0,
    "r_component_token_dim": 1284,
    "e_res_token_dim": 1030,
    "e_pair_dim": 5,
    "e_context_token_dim": 1030,
    "e_structure_meta_dim": 46,
    "e_full_token_dim": 1152,
    "rank": 96,
    "global_rank": 192,
    "hidden_dim": 192,
    "num_heads": 4,
    "dropout": 0.1,
    "residual_limit": 0.5,
    "full_sequence_residual_limit": 0.5,
    "temperature": 1.0,
}


SITEPOOL_PAIR_SCORER_CONFIG: dict[str, Any] = {
    "r_global_dim": 768,
    "e_site_pool_dim": 1024,
    "embedding_dim": 128,
    "scale_init": 5.0,
    "scale_min": 1.0,
    "scale_max": 20.0,
}


class RGlobalSitePoolCosineScorer(nn.Module):
    """Minimal pair scorer using only ``R_global`` and ``E_site_pool``.

    Each side has one bias-free projection.  The projected vectors are L2
    normalized and scored by cosine similarity with a learned, smoothly bounded
    scale.  No residue, full-sequence, context, structure, or group feature is
    inspected by this module.
    """

    REQUIRED_FEATURES = ("R_global", "E_site_pool")

    def __init__(
        self,
        *,
        r_global_dim: int = 768,
        e_site_pool_dim: int = 1024,
        embedding_dim: int = 128,
        scale_init: float = 5.0,
        scale_min: float = 1.0,
        scale_max: float = 20.0,
    ) -> None:
        super().__init__()
        if int(embedding_dim) <= 0:
            raise ValueError("embedding_dim must be positive")
        if not float(scale_min) < float(scale_init) < float(scale_max):
            raise ValueError("scale_init must lie strictly between scale_min and scale_max")
        self.r_global_dim = int(r_global_dim)
        self.e_site_pool_dim = int(e_site_pool_dim)
        self.embedding_dim = int(embedding_dim)
        self.scale_min = float(scale_min)
        self.scale_max = float(scale_max)
        self.r_projection = nn.Linear(
            self.r_global_dim,
            self.embedding_dim,
            bias=False,
        )
        self.e_projection = nn.Linear(
            self.e_site_pool_dim,
            self.embedding_dim,
            bias=False,
        )
        scale_fraction = (
            (float(scale_init) - self.scale_min)
            / (self.scale_max - self.scale_min)
        )
        self.raw_scale = nn.Parameter(
            torch.tensor(
                torch.logit(torch.tensor(scale_fraction)).item(),
                dtype=torch.float32,
            )
        )
        nn.init.xavier_uniform_(self.r_projection.weight)
        nn.init.xavier_uniform_(self.e_projection.weight)

    @property
    def scale(self) -> torch.Tensor:
        return self.scale_min + (self.scale_max - self.scale_min) * torch.sigmoid(
            self.raw_scale
        )

    def forward(self, features: Mapping[str, torch.Tensor]) -> torch.Tensor:
        reaction = features["R_global"]
        enzyme = features["E_site_pool"]
        if reaction.shape[:-1] != enzyme.shape[:-1]:
            raise ValueError(
                "R_global and E_site_pool leading dimensions must match: "
                f"{tuple(reaction.shape)} != {tuple(enzyme.shape)}"
            )
        if int(reaction.shape[-1]) != self.r_global_dim:
            raise ValueError(
                f"R_global width {reaction.shape[-1]} != {self.r_global_dim}"
            )
        if int(enzyme.shape[-1]) != self.e_site_pool_dim:
            raise ValueError(
                f"E_site_pool width {enzyme.shape[-1]} != {self.e_site_pool_dim}"
            )
        reaction_embedding = F.normalize(
            self.r_projection(reaction.float()),
            dim=-1,
        )
        enzyme_embedding = F.normalize(
            self.e_projection(enzyme.float()),
            dim=-1,
        )
        cosine = (reaction_embedding * enzyme_embedding).sum(dim=-1)
        return cosine * self.scale.to(device=cosine.device, dtype=cosine.dtype)


def build_pair_scorer(
    mode: PairScorerMode,
    config: Mapping[str, Any] | None = None,
) -> tuple[nn.Module, dict[str, Any]]:
    if mode == HIERARCHICAL_PAIR_SCORER_MODE:
        resolved = dict(config or STANDARD_PAIR_SCORER_CONFIG)
        return HierarchicalInteractionSetScorer(**resolved), resolved
    if mode == SITEPOOL_PAIR_SCORER_MODE:
        resolved = dict(config or SITEPOOL_PAIR_SCORER_CONFIG)
        return RGlobalSitePoolCosineScorer(**resolved), resolved
    raise ValueError(f"unsupported pair scorer mode: {mode!r}")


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
        geometry_model = ZymProModel(**feature_dims, **model_config)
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


class PairLogitCalibrator(nn.Module):
    """Positive affine map from an independent pair score to a logit."""

    def __init__(self, *, scale_init: float = 0.1) -> None:
        super().__init__()
        if not 0.0 < float(scale_init) < 20.0:
            raise ValueError("pair calibration scale_init must be in (0, 20)")
        inverse_softplus = math.log(math.expm1(float(scale_init)))
        self.raw_scale = nn.Parameter(torch.tensor(inverse_softplus))
        self.bias = nn.Parameter(torch.zeros(()))

    @property
    def scale(self) -> torch.Tensor:
        return F.softplus(self.raw_scale)

    def forward(self, pair_score: torch.Tensor) -> torch.Tensor:
        return self.scale.to(dtype=pair_score.dtype) * pair_score + self.bias.to(
            dtype=pair_score.dtype
        )


class PositiveTSGate(nn.Module):
    """Positive scalar controlling the TS residual in the final logit."""

    def __init__(self, *, gate_init: float = 1.0) -> None:
        super().__init__()
        if not 0.0 < float(gate_init) < 20.0:
            raise ValueError("TS gate_init must be in (0, 20)")
        inverse_softplus = math.log(math.expm1(float(gate_init)))
        self.raw_gate = nn.Parameter(torch.tensor(inverse_softplus))

    @property
    def gate(self) -> torch.Tensor:
        return F.softplus(self.raw_gate)

    def forward(self, ts_score: torch.Tensor) -> torch.Tensor:
        return self.gate.to(dtype=ts_score.dtype) * ts_score


class ZymProPairFrozenTSScorer(nn.Module):
    """Standard ZymPro discriminator with one independent pair score.

    The trainable pair scorer is initialized from scratch for the active split.
    The frozen TS trunk executes ReactionAttention, the t=0 denoiser, and the
    path Corrector on every forward.  Candidate grouping is deliberately absent
    from this module and belongs only to the trainer's listwise loss.
    """

    def __init__(
        self,
        *,
        pair_scorer: nn.Module,
        ts_extractor: FrozenTSExtractor,
        pair_scorer_mode: PairScorerMode,
        pair_scorer_config: Mapping[str, Any],
        ts_readout_hidden_dim: int = 192,
        dropout: float = 0.1,
        pair_calibration_enabled: bool = False,
        pair_calibration_scale_init: float = 0.1,
        gated_final_logit_enabled: bool = False,
        ts_gate_init: float = 1.0,
    ) -> None:
        super().__init__()
        self.pair_scorer = pair_scorer
        self.ts_extractor = ts_extractor
        self.pair_scorer_mode = pair_scorer_mode
        self.pair_scorer_config = dict(pair_scorer_config)
        self.ts_readout = TSResidualReadout(
            d_model=ts_extractor.d_model,
            d_pair=ts_extractor.d_pair,
            hidden_dim=int(ts_readout_hidden_dim),
            dropout=float(dropout),
        )
        self.pair_calibrator = (
            PairLogitCalibrator(scale_init=float(pair_calibration_scale_init))
            if pair_calibration_enabled
            else None
        )
        if gated_final_logit_enabled and self.pair_calibrator is None:
            raise ValueError("gated final logit requires pair calibration")
        self.ts_gate = (
            PositiveTSGate(gate_init=float(ts_gate_init))
            if gated_final_logit_enabled
            else None
        )

    @classmethod
    def from_geometry_and_pair_checkpoint(
        cls,
        *,
        geometry_checkpoint_path: str | Path,
        pair_checkpoint_path: str | Path,
        geometry_checkpoint_key: str = "model",
        ts_readout_hidden_dim: int = 192,
        dropout: float = 0.1,
        pair_calibration_enabled: bool = False,
        pair_calibration_scale_init: float = 0.1,
        gated_final_logit_enabled: bool = False,
        ts_gate_init: float = 1.0,
    ) -> "ZymProPairFrozenTSScorer":
        """Restore the standard pretrained independent pair scorer.

        Only ``pair_encoder.scalar_encoder`` is imported.  The old group
        residual is deliberately excluded, so candidate grouping remains a
        loss/evaluation concern rather than a model input.
        """
        checkpoint = torch.load(
            Path(pair_checkpoint_path),
            map_location="cpu",
            weights_only=False,
        )
        pair_encoder_config = dict(checkpoint["pair_encoder_config"])
        scalar_config = dict(pair_encoder_config["scalar_encoder_config"])
        pair_scorer = HierarchicalInteractionSetScorer(**scalar_config)
        prefix = "pair_encoder.scalar_encoder."
        scalar_state: dict[str, torch.Tensor] = {}
        for key, value in checkpoint["model"].items():
            clean_key = str(key)
            if clean_key.startswith("module."):
                clean_key = clean_key[7:]
            if clean_key.startswith(prefix):
                scalar_state[clean_key[len(prefix) :]] = value
        pair_scorer.load_state_dict(scalar_state, strict=True)
        ts_extractor = FrozenTSExtractor.from_geometry_checkpoint(
            checkpoint_path=geometry_checkpoint_path,
            checkpoint_key=geometry_checkpoint_key,
        )
        return cls(
            pair_scorer=pair_scorer,
            ts_extractor=ts_extractor,
            pair_scorer_mode=HIERARCHICAL_PAIR_SCORER_MODE,
            pair_scorer_config=scalar_config,
            ts_readout_hidden_dim=int(ts_readout_hidden_dim),
            dropout=float(dropout),
            pair_calibration_enabled=bool(pair_calibration_enabled),
            pair_calibration_scale_init=float(pair_calibration_scale_init),
            gated_final_logit_enabled=bool(gated_final_logit_enabled),
            ts_gate_init=float(ts_gate_init),
        )

    @classmethod
    def from_geometry_checkpoint(
        cls,
        *,
        geometry_checkpoint_path: str | Path,
        geometry_checkpoint_key: str = "model",
        pair_scorer_mode: PairScorerMode = HIERARCHICAL_PAIR_SCORER_MODE,
        pair_scorer_config: Mapping[str, Any] | None = None,
        ts_readout_hidden_dim: int = 192,
        dropout: float = 0.1,
        pair_calibration_enabled: bool = False,
        pair_calibration_scale_init: float = 0.1,
        gated_final_logit_enabled: bool = False,
        ts_gate_init: float = 1.0,
    ) -> "ZymProPairFrozenTSScorer":
        pair_scorer, config = build_pair_scorer(
            pair_scorer_mode,
            pair_scorer_config,
        )
        ts_extractor = FrozenTSExtractor.from_geometry_checkpoint(
            checkpoint_path=geometry_checkpoint_path,
            checkpoint_key=geometry_checkpoint_key,
        )
        return cls(
            pair_scorer=pair_scorer,
            ts_extractor=ts_extractor,
            pair_scorer_mode=pair_scorer_mode,
            pair_scorer_config=config,
            ts_readout_hidden_dim=int(ts_readout_hidden_dim),
            dropout=float(dropout),
            pair_calibration_enabled=bool(pair_calibration_enabled),
            pair_calibration_scale_init=float(pair_calibration_scale_init),
            gated_final_logit_enabled=bool(gated_final_logit_enabled),
            ts_gate_init=float(ts_gate_init),
        )

    def train(self, mode: bool = True) -> "ZymProPairFrozenTSScorer":
        super().train(mode)
        self.ts_extractor.eval()
        return self

    def trainable_state_dict(self) -> dict[str, Any]:
        calibrated = self.pair_calibrator is not None
        gated = self.ts_gate is not None
        return {
            "format": (
                (
                    "zympro_pair_frozen_ts_calibrated_gated_trainable_v3"
                    if gated
                    else (
                        "zympro_pair_frozen_ts_calibrated_trainable_v2"
                        if calibrated
                        else "zympro_pair_frozen_ts_trainable_v1"
                    )
                )
                if self.pair_scorer_mode == HIERARCHICAL_PAIR_SCORER_MODE
                else (
                    "zympro_sitepool_pair_frozen_ts_calibrated_gated_trainable_v3"
                    if gated
                    else (
                        "zympro_sitepool_pair_frozen_ts_calibrated_trainable_v2"
                        if calibrated
                        else "zympro_sitepool_pair_frozen_ts_trainable_v1"
                    )
                )
            ),
            "pair_scorer_mode": self.pair_scorer_mode,
            "pair_scorer": self.pair_scorer.state_dict(),
            "ts_readout": self.ts_readout.state_dict(),
            "pair_calibrator": (
                None
                if self.pair_calibrator is None
                else self.pair_calibrator.state_dict()
            ),
            "ts_gate": None if self.ts_gate is None else self.ts_gate.state_dict(),
        }

    def load_trainable_state_dict(
        self,
        state: Mapping[str, Any],
        *,
        strict: bool = True,
    ) -> None:
        calibrated = self.pair_calibrator is not None
        gated = self.ts_gate is not None
        expected_format = (
            (
                "zympro_pair_frozen_ts_calibrated_gated_trainable_v3"
                if gated
                else (
                    "zympro_pair_frozen_ts_calibrated_trainable_v2"
                    if calibrated
                    else "zympro_pair_frozen_ts_trainable_v1"
                )
            )
            if self.pair_scorer_mode == HIERARCHICAL_PAIR_SCORER_MODE
            else (
                "zympro_sitepool_pair_frozen_ts_calibrated_gated_trainable_v3"
                if gated
                else (
                    "zympro_sitepool_pair_frozen_ts_calibrated_trainable_v2"
                    if calibrated
                    else "zympro_sitepool_pair_frozen_ts_trainable_v1"
                )
            )
        )
        if state.get("format") != expected_format:
            raise ValueError(f"unsupported trainable state: {state.get('format')!r}")
        state_mode = str(
            state.get("pair_scorer_mode", HIERARCHICAL_PAIR_SCORER_MODE)
        )
        if state_mode != self.pair_scorer_mode:
            raise ValueError(
                "trainable pair scorer mode mismatch: "
                f"{state_mode!r} != {self.pair_scorer_mode!r}"
            )
        self.pair_scorer.load_state_dict(state["pair_scorer"], strict=strict)
        self.ts_readout.load_state_dict(state["ts_readout"], strict=strict)
        if self.pair_calibrator is not None:
            self.pair_calibrator.load_state_dict(
                state["pair_calibrator"], strict=strict
            )
        if self.ts_gate is not None:
            self.ts_gate.load_state_dict(state["ts_gate"], strict=strict)

    def forward(
        self,
        pair_features: Mapping[str, torch.Tensor],
        ts_batch: Mapping[str, torch.Tensor],
        *,
        return_components: bool = False,
    ) -> torch.Tensor | tuple[torch.Tensor, dict[str, torch.Tensor]]:
        pair_score = self.pair_scorer(pair_features).reshape(-1)
        pair_calibrated_logit = (
            pair_score
            if self.pair_calibrator is None
            else self.pair_calibrator(pair_score)
        )
        frozen_ts = self.ts_extractor(ts_batch)
        ts_score = self.ts_readout(frozen_ts).reshape(-1)
        if pair_score.shape != ts_score.shape:
            raise ValueError(
                "pair and TS batches must be flat and candidate-aligned: "
                f"pair={tuple(pair_score.shape)}, ts={tuple(ts_score.shape)}"
            )
        ts_score = ts_score.to(device=pair_score.device, dtype=pair_score.dtype)
        if self.ts_gate is None:
            ts_contribution = ts_score
            final_score = pair_score + ts_contribution
        else:
            ts_contribution = self.ts_gate(ts_score)
            final_score = pair_calibrated_logit + ts_contribution
        if not return_components:
            return final_score
        return final_score, {
            "pair_score": pair_score,
            "pair_calibrated_logit": pair_calibrated_logit,
            "ts_score": ts_score,
            "ts_contribution": ts_contribution,
            "final_logit": final_score,
            "probability": torch.sigmoid(final_score),
            "ts_gate": (
                final_score.new_tensor(1.0)
                if self.ts_gate is None
                else self.ts_gate.gate.to(final_score)
            ),
            "path_corrector_nfe": frozen_ts["path_corrector_nfe"],
        }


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

from __future__ import annotations

import sys
import os
from argparse import Namespace
from pathlib import Path
from typing import Any

import torch
from torch import nn


def _add_path_once(path: str | Path | None) -> None:
    if not path:
        return
    text = str(Path(path))
    if text and text not in sys.path:
        sys.path.insert(0, text)


class TrainableUniMol2ReactantEncoder(nn.Module):
    """Trainable UniMol2 reactant encoder backed by cached official graph fields.

    The zympro production data path already stores UniMol2 graph tensors separately
    from the frozen model-output cache. This wrapper replays the official
    UniMol2 forward pass and replaces `R_atom_rep` / `R_pair_rep` only for rows
    that carry complete raw fields; other rows can fall back to the existing
    cached tensors.
    """

    REQUIRED_BATCH_KEYS = (
        "R_unimol2_src_token",
        "R_unimol2_src_pos",
        "R_unimol2_atom_feat",
        "R_unimol2_atom_mask",
        "R_unimol2_edge_feat",
        "R_unimol2_shortest_path",
        "R_unimol2_degree",
        "R_unimol2_pair_type",
        "R_unimol2_attn_bias",
    )

    def __init__(
        self,
        *,
        unimol2_repo_dir: str | Path = "external/Uni-Mol/unimol2",
        unicore_repo_dir: str | Path = "external/Uni-Core",
        checkpoint_path: str | Path | None = None,
        model_size: str = "84m",
        fallback_to_cached: bool = True,
        blend_mode: str = "replace",
        adapter_hidden_dim: int = 0,
        adapter_init_scale: float = 0.0,
        train_last_n_layers: int = 0,
        train_embeddings: bool = True,
        freeze_unused_feature_only_heads: bool = True,
    ) -> None:
        super().__init__()
        _add_path_once(unicore_repo_dir)
        _add_path_once(unimol2_repo_dir)
        os.environ.setdefault("UNIMOL2_IMPORT_MODE", "models_only")
        from zympro.encoders.unimol2.model import UniMol2Model, base_architecture

        self.fallback_to_cached = bool(fallback_to_cached)
        self.blend_mode = str(blend_mode or "replace").lower()
        if self.blend_mode not in {"replace", "residual_adapter"}:
            raise ValueError(f"unsupported trainable UniMol2 blend_mode: {blend_mode}")
        args = self._make_args(str(model_size).lower())
        base_architecture(args)
        self.model = UniMol2Model(args)
        hidden_atom = int(adapter_hidden_dim) if int(adapter_hidden_dim or 0) > 0 else int(args.encoder_embed_dim)
        hidden_pair = int(adapter_hidden_dim) if int(adapter_hidden_dim or 0) > 0 else int(args.pair_embed_dim)
        self.atom_residual_adapter = self._make_residual_adapter(
            int(args.encoder_embed_dim),
            hidden_atom,
            float(adapter_init_scale),
        )
        self.pair_residual_adapter = self._make_residual_adapter(
            int(args.pair_embed_dim),
            hidden_pair,
            float(adapter_init_scale),
        )
        if checkpoint_path:
            ckpt = torch.load(str(checkpoint_path), map_location="cpu")
            state = ckpt.get("model", ckpt)
            missing, unexpected = self.model.load_state_dict(state, strict=False)
            bad_missing = [name for name in missing if not name.startswith("lm_head.")]
            bad_unexpected = [name for name in unexpected if not name.startswith("lm_head.")]
            if bad_missing or bad_unexpected:
                raise RuntimeError(
                    "UniMol2 checkpoint load mismatch: "
                    f"missing={bad_missing[:8]} unexpected={bad_unexpected[:8]}"
                )
        self._configure_trainable_body(
            train_last_n_layers=int(train_last_n_layers or 0),
            train_embeddings=bool(train_embeddings),
        )
        if bool(freeze_unused_feature_only_heads):
            self._freeze_unused_feature_only_heads()
        self.unimol2_body_trainable = any(param.requires_grad for param in self.model.parameters())

    def _configure_trainable_body(self, *, train_last_n_layers: int, train_embeddings: bool) -> None:
        if train_last_n_layers <= 0 and train_embeddings:
            return
        num_layers = len(getattr(self.model.encoder, "layers", []))
        first_trainable_layer = max(0, num_layers - int(train_last_n_layers))
        for name, param in self.model.named_parameters():
            keep_trainable = False
            if train_last_n_layers <= 0:
                keep_trainable = bool(train_embeddings)
            elif name.startswith("encoder.layers."):
                remainder = name[len("encoder.layers.") :]
                layer_text = remainder.split(".", 1)[0]
                keep_trainable = layer_text.isdigit() and int(layer_text) >= first_trainable_layer
            elif train_embeddings:
                keep_trainable = True
            param.requires_grad = bool(keep_trainable)

    def _freeze_unused_feature_only_heads(self) -> None:
        """Freeze UniMol2 heads that are not used by the features_only encoder path."""
        for name, param in self.model.named_parameters():
            if name.startswith("movement_pred_head."):
                param.requires_grad = False

    @staticmethod
    def _make_residual_adapter(dim: int, hidden_dim: int, init_scale: float) -> nn.Module:
        adapter = nn.Sequential(
            nn.LayerNorm(dim),
            nn.Linear(dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, dim),
        )
        last = adapter[-1]
        if not isinstance(last, nn.Linear):
            raise TypeError("residual adapter tail must be nn.Linear")
        if float(init_scale) == 0.0:
            nn.init.zeros_(last.weight)
            nn.init.zeros_(last.bias)
        else:
            nn.init.normal_(last.weight, mean=0.0, std=float(init_scale))
            nn.init.zeros_(last.bias)
        return adapter

    @staticmethod
    def _make_args(model_size: str) -> Namespace:
        if model_size not in {"84m", "unimol2_84m"}:
            raise ValueError("zympro currently wires only UniMol2-84M for trainable fine-tune smoke")
        return Namespace(
            mode="infer",
            encoder_layers=12,
            encoder_embed_dim=768,
            encoder_attention_heads=48,
            encoder_ffn_embed_dim=768,
            pair_embed_dim=512,
            pair_hidden_dim=64,
            droppath_prob=0.0,
            masked_token_loss=-1.0,
            masked_coord_loss=-1.0,
            masked_dist_loss=-1.0,
            masked_coord_dist_loss=-1.0,
            pooler_activation_fn="tanh",
            pooler_dropout=0.0,
        )

    def _raw_available(self, batch: dict[str, torch.Tensor]) -> torch.Tensor:
        for key in self.REQUIRED_BATCH_KEYS:
            if key not in batch:
                if self.fallback_to_cached:
                    device = batch["R_atom_rep"].device
                    return torch.zeros((batch["R_atom_rep"].shape[0],), device=device, dtype=torch.bool)
                raise KeyError(f"trainable UniMol2 requires batch[{key!r}]")
        if "R_unimol2_raw_available" in batch:
            return batch["R_unimol2_raw_available"].to(device=batch["R_atom_rep"].device).bool()
        return batch["R_unimol2_atom_mask"].to(device=batch["R_atom_rep"].device).bool().any(dim=1)

    def forward(self, batch: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
        available = self._raw_available(batch)
        if not bool(available.any()):
            if self.fallback_to_cached:
                return {
                    "R_atom_rep": batch["R_atom_rep"],
                    "R_pair_rep": batch["R_pair_rep"],
                    "R_unimol2_raw_available": available,
                    "R_unimol2_replaced": available.to(dtype=batch["R_atom_rep"].dtype).mean(),
                }
            raise RuntimeError("trainable UniMol2 is enabled but no batch rows have raw UniMol2 fields")
        if not self.fallback_to_cached and not bool(available.all()):
            missing = int((~available).detach().long().sum().item())
            total = int(available.numel())
            raise RuntimeError(
                "trainable UniMol2 fallback_to_cached=false but some batch rows are missing raw UniMol2 fields: "
                f"missing={missing} total={total}"
            )

        data: dict[str, torch.Tensor] = {
            "src_token": batch["R_unimol2_src_token"].long(),
            "src_pos": batch["R_unimol2_src_pos"].to(dtype=torch.float32),
            "atom_feat": batch["R_unimol2_atom_feat"].long(),
            "atom_mask": batch["R_unimol2_atom_mask"].long(),
            "edge_feat": batch["R_unimol2_edge_feat"].long(),
            "shortest_path": batch["R_unimol2_shortest_path"].long(),
            "degree": batch["R_unimol2_degree"].long(),
            "pair_type": batch["R_unimol2_pair_type"].long(),
            "attn_bias": batch["R_unimol2_attn_bias"].to(dtype=torch.float32),
        }
        if self.unimol2_body_trainable:
            x, pair = self.model(data, features_only=True)
        else:
            with torch.no_grad():
                x, pair = self.model(data, features_only=True)
            x = x.detach()
            pair = pair.detach()
        atom = x[:, 1:, :].to(dtype=batch["R_atom_rep"].dtype)
        pair_rep = pair[:, 1:, 1:, :].to(dtype=batch["R_pair_rep"].dtype)
        max_n = batch["R_atom_rep"].shape[1]
        atom = atom[:, :max_n, :]
        pair_rep = pair_rep[:, :max_n, :max_n, :]

        if atom.shape[-1] != batch["R_atom_rep"].shape[-1] or pair_rep.shape[-1] != batch["R_pair_rep"].shape[-1]:
            raise RuntimeError(
                "UniMol2 output dims do not match zympro cached feature dims: "
                f"atom {tuple(atom.shape)} vs {tuple(batch['R_atom_rep'].shape)}, "
                f"pair {tuple(pair_rep.shape)} vs {tuple(batch['R_pair_rep'].shape)}"
            )
        if self.blend_mode == "residual_adapter":
            atom_delta = self.atom_residual_adapter(atom)
            pair_delta = self.pair_residual_adapter(pair_rep)
            atom_out = batch["R_atom_rep"] + atom_delta
            pair_out = batch["R_pair_rep"] + pair_delta
            replaced_value = torch.zeros((), device=atom.device, dtype=batch["R_atom_rep"].dtype)
        else:
            atom_delta = atom - batch["R_atom_rep"]
            pair_delta = pair_rep - batch["R_pair_rep"]
            atom_out = atom
            pair_out = pair_rep
            replaced_value = available.to(dtype=batch["R_atom_rep"].dtype).mean()

        view_atom = available.view(-1, 1, 1)
        view_pair = available.view(-1, 1, 1, 1)
        atom_out = torch.where(view_atom, atom_out, batch["R_atom_rep"])
        pair_out = torch.where(view_pair, pair_out, batch["R_pair_rep"])
        atom_delta_count = view_atom.expand_as(atom_delta).sum().clamp_min(1.0)
        pair_delta_count = view_pair.expand_as(pair_delta).sum().clamp_min(1.0)
        return {
            "R_atom_rep": atom_out,
            "R_pair_rep": pair_out,
            "R_unimol2_raw_available": available,
            "R_unimol2_replaced": replaced_value,
            "R_unimol2_adapter_active": available.to(dtype=batch["R_atom_rep"].dtype).mean()
            if self.blend_mode == "residual_adapter"
            else torch.zeros((), device=atom.device, dtype=batch["R_atom_rep"].dtype),
            "R_unimol2_atom_delta_rms": torch.sqrt((atom_delta.square() * view_atom).sum() / atom_delta_count),
            "R_unimol2_pair_delta_rms": torch.sqrt((pair_delta.square() * view_pair).sum() / pair_delta_count),
        }

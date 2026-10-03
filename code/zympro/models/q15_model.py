from __future__ import annotations


import inspect

import torch
from torch import nn
from torch.utils.checkpoint import checkpoint as activation_checkpoint

from .interaction_memory import GaussianBasisEmbedding, InteractionMemoryInit
from .product_smiles_decoder import (
    PRODUCT_SMILES_VOCAB_SIZE,
    ProductSMILESDecoder,
    ProductSMILESSourceEncoderLayer,
    SMILES_PAD_TOKEN_ID,
)
from .scheduler import DDPMScheduler
from .symmetry import make_offdiag_mask, masked_pair_mse, symmetrize_pair, symmetrize_zero_diagonal
from .ts_pair_transformer import BoundedCorrectorTimeGate, CleanBondEditHead, StaticReactionAttention, TSPairTransformer, TwoSidedPathBarrierCorrector, clamp_pair_correction_rms


RMCD_KEEP = 0
RMCD_NUM_CLEAN_ACTIONS = 6


PATH_CORRECTOR_PER_SAMPLE_DIAGNOSTIC_KEYS = (
    "path_corrector_raw_rms_A_per_sample",
    "path_corrector_clamped_rms_A_per_sample",
    "path_corrector_applied_rms_A_per_sample",
    "path_corrector_trust_scale_per_sample",
)


def aggregate_path_corrector_sampling_chain(
    chain_outputs: list[dict[str, torch.Tensor]],
    chain_timesteps: list[torch.Tensor],
    *,
    geometry_chain_nfe: int,
    self_condition_prepass_outputs: list[dict[str, torch.Tensor]] | None = None,
) -> dict[str, torch.Tensor]:
    """Summarize Corrector updates over one sampling chain.

    ``geometry_chain_nfe`` retains the sampler's existing definition: the
    number of geometry-denoiser evaluations in the actual reverse chain.
    Optional self-conditioning prepasses are counted separately, so they can
    never silently inflate or hide the reported chain NFE.  The current DDIM
    sampler reuses the previous corrected x0 and therefore supplies no
    prepass outputs.
    """

    if int(geometry_chain_nfe) < 0:
        raise ValueError("geometry_chain_nfe must be non-negative")
    if len(chain_outputs) != len(chain_timesteps):
        raise ValueError(
            "corrector chain outputs/timesteps length mismatch: "
            f"outputs={len(chain_outputs)} timesteps={len(chain_timesteps)}"
        )
    if not chain_outputs:
        if int(geometry_chain_nfe) != 0:
            raise ValueError(
                "a non-empty geometry chain has no corrector outputs"
            )
        return {}

    required = {
        "path_corrector_nfe",
        "path_corrector_gamma",
        "path_corrector_gate",
        *PATH_CORRECTOR_PER_SAMPLE_DIAGNOSTIC_KEYS,
    }
    for step_index, output in enumerate(chain_outputs):
        missing = sorted(required.difference(output))
        if missing:
            raise KeyError(
                "corrector sampling output is missing diagnostics at step "
                f"{step_index}: {missing}"
            )

    reference = chain_outputs[0]["path_corrector_gate"]
    if reference.ndim != 1:
        raise ValueError(
            "path_corrector_gate must have shape [B] during sampling"
        )
    batch_size = int(reference.shape[0])

    def _nfe_sum(outputs: list[dict[str, torch.Tensor]]) -> torch.Tensor:
        if not outputs:
            return reference.new_zeros(())
        values = [
            output["path_corrector_nfe"].to(
                device=reference.device,
                dtype=reference.dtype,
            ).reshape(())
            for output in outputs
        ]
        return torch.stack(values).sum()

    chain_nfe = _nfe_sum(chain_outputs)
    rounded_chain_nfe = int(round(float(chain_nfe.detach().cpu().item())))
    if rounded_chain_nfe != int(geometry_chain_nfe):
        raise RuntimeError(
            "path corrector/geometry chain NFE mismatch: "
            f"corrector={rounded_chain_nfe} geometry={geometry_chain_nfe}"
        )

    prepass_outputs = list(self_condition_prepass_outputs or [])
    prepass_nfe = _nfe_sum(prepass_outputs)
    gates: list[torch.Tensor] = []
    timestep_means: list[torch.Tensor] = []
    for step_index, (output, timestep) in enumerate(
        zip(chain_outputs, chain_timesteps)
    ):
        gate = output["path_corrector_gate"].to(
            device=reference.device,
            dtype=reference.dtype,
        ).reshape(-1)
        if int(gate.numel()) != batch_size:
            raise ValueError(
                "path_corrector_gate batch size changed within the chain: "
                f"step={step_index} expected={batch_size} got={gate.numel()}"
            )
        timestep_flat = timestep.to(device=reference.device).reshape(-1)
        if int(timestep_flat.numel()) not in {1, batch_size}:
            raise ValueError(
                "sampling timestep must be scalar or contain one value per row"
            )
        gates.append(gate)
        timestep_means.append(timestep_flat.float().mean())

    gate_stack = torch.stack(gates, dim=0)
    timestep_stack = torch.stack(timestep_means, dim=0)
    high_index = int(torch.argmax(timestep_stack).item())
    low_index = int(torch.argmin(timestep_stack).item())
    midpoint = 0.5 * (
        timestep_stack[high_index] + timestep_stack[low_index]
    )
    mid_index = int(torch.argmin((timestep_stack - midpoint).abs()).item())

    gamma_stack = torch.stack(
        [
            output["path_corrector_gamma"].to(
                device=reference.device,
                dtype=reference.dtype,
            ).reshape(())
            for output in chain_outputs
        ]
    )
    if not torch.allclose(
        gamma_stack,
        gamma_stack[0].expand_as(gamma_stack),
        atol=0.0,
        rtol=0.0,
    ):
        raise RuntimeError("path corrector gamma changed within one sampling chain")

    aggregated: dict[str, torch.Tensor] = {
        "path_corrector_chain_nfe": chain_nfe,
        "path_corrector_self_condition_prepass_nfe": prepass_nfe,
        "path_corrector_total_nfe": chain_nfe + prepass_nfe,
        "path_corrector_gamma": gamma_stack[0],
        "path_corrector_gate_high": gate_stack[high_index],
        "path_corrector_gate_mid": gate_stack[mid_index],
        "path_corrector_gate_low": gate_stack[low_index],
        "path_corrector_gate_high_timestep": timestep_stack[high_index],
        "path_corrector_gate_mid_timestep": timestep_stack[mid_index],
        "path_corrector_gate_low_timestep": timestep_stack[low_index],
    }
    output_names = {
        "path_corrector_raw_rms_A_per_sample": "path_corrector_raw_rms_A",
        "path_corrector_clamped_rms_A_per_sample": (
            "path_corrector_clamped_rms_A"
        ),
        "path_corrector_applied_rms_A_per_sample": (
            "path_corrector_applied_rms_A"
        ),
        "path_corrector_trust_scale_per_sample": (
            "path_corrector_trust_scale"
        ),
    }
    for source_key, output_key in output_names.items():
        values = []
        for step_index, output in enumerate(chain_outputs):
            value = output[source_key].to(
                device=reference.device,
                dtype=reference.dtype,
            ).reshape(-1)
            if int(value.numel()) != batch_size:
                raise ValueError(
                    f"{source_key} batch size changed at step {step_index}: "
                    f"expected={batch_size} got={value.numel()}"
                )
            values.append(value)
        aggregated[output_key] = torch.stack(values, dim=0).mean(dim=0)
    return aggregated


def product_ts_guide_allowed_vector(
    batch: dict[str, torch.Tensor],
    *,
    device: torch.device,
) -> torch.Tensor | None:
    allowed = batch.get("product_ts_guide_allowed")
    if not isinstance(allowed, torch.Tensor):
        return None
    if allowed.ndim == 0:
        allowed = allowed.view(1)
    return allowed.to(device=device).bool().view(-1)


def mask_product_ts_guidance_by_source(
    batch: dict[str, torch.Tensor],
    ts_pair_bias: torch.Tensor,
    d_hat_ts: torch.Tensor | None,
) -> tuple[torch.Tensor, torch.Tensor | None, torch.Tensor]:
    allowed = product_ts_guide_allowed_vector(batch, device=ts_pair_bias.device)
    if allowed is None:
        used = torch.ones((), device=ts_pair_bias.device, dtype=ts_pair_bias.dtype)
        return ts_pair_bias, d_hat_ts, used
    if int(allowed.numel()) != int(ts_pair_bias.shape[0]):
        raise ValueError(
            "product_ts_guide_allowed batch size mismatch: "
            f"allowed={int(allowed.numel())} bias_batch={int(ts_pair_bias.shape[0])}"
        )
    bias_view = (int(allowed.numel()),) + (1,) * (ts_pair_bias.ndim - 1)
    masked_bias = ts_pair_bias * allowed.view(bias_view).to(dtype=ts_pair_bias.dtype)
    if d_hat_ts is not None:
        dist_view = (int(allowed.numel()),) + (1,) * (d_hat_ts.ndim - 1)
        if "D_R" in batch:
            fallback = batch["D_R"].to(device=d_hat_ts.device, dtype=d_hat_ts.dtype)
            d_hat_ts = torch.where(allowed.to(device=d_hat_ts.device).view(dist_view), d_hat_ts, fallback)
        else:
            d_hat_ts = d_hat_ts * allowed.to(device=d_hat_ts.device, dtype=d_hat_ts.dtype).view(dist_view)
    used = allowed.to(dtype=ts_pair_bias.dtype).mean()
    return masked_bias, d_hat_ts, used






class ProductTokenTSPairBiasProjection(nn.Module):
    """Project pooled token-pair RBF features into per-head attention bias."""

    def __init__(
        self,
        *,
        num_features: int,
        num_heads: int,
        hidden_dim: int,
        gate_init: float = 0.2,
        scale: float = 1.0,
        max_bias: float = 4.0,
    ) -> None:
        super().__init__()
        self.scale = float(scale)
        self.max_bias = max(0.0, float(max_bias))
        hidden = max(int(num_features), int(hidden_dim))
        self.net = nn.Sequential(
            nn.Linear(int(num_features), hidden),
            nn.GELU(),
            nn.Linear(hidden, int(num_heads)),
        )
        self.gate = nn.Parameter(torch.tensor(float(gate_init)))

    def gate_value(self, *, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
        return torch.tanh(self.gate).to(device=device, dtype=dtype)

    def forward(self, token_pair_feature: torch.Tensor, valid_pair: torch.Tensor | None = None) -> torch.Tensor:
        if token_pair_feature.ndim != 4:
            raise ValueError(
                "token_pair_feature must have shape (batch, length, length, features), got "
                f"{tuple(token_pair_feature.shape)}"
            )
        bias = self.net(token_pair_feature).permute(0, 3, 1, 2).contiguous()
        bias = bias * (float(self.scale) * self.gate_value(device=bias.device, dtype=bias.dtype))
        if self.max_bias > 0.0:
            bias = bias.clamp(min=-self.max_bias, max=self.max_bias)
        if valid_pair is not None:
            if valid_pair.shape != token_pair_feature.shape[:3]:
                raise ValueError(
                    "valid_pair must have shape (batch, length, length), got "
                    f"{tuple(valid_pair.shape)} for token_pair_feature {tuple(token_pair_feature.shape)}"
                )
            bias = bias * valid_pair.to(device=bias.device, dtype=bias.dtype).unsqueeze(1)
        return bias


class ProductSMILESTokenPairEncoder(nn.Module):
    """Encode MT-tokenized reactant/source SMILES as the decoder memory.

    Optionally appends enzyme pocket residue representations as extra encoder
    tokens. The decoder still sees one standard Transformer memory tensor.
    """

    def __init__(
        self,
        *,
        d_model: int,
        vocab_size: int,
        max_len: int,
        num_layers: int = 3,
        num_heads: int = 8,
        dropout: float = 0.05,
        hidden_mult: float = 4.0,
        atom_init: bool = False,
        atom_gate_init: float = 0.0,
        atom_scale: float = 1.0,
        enzyme_tokens: bool = False,
        enzyme_gate_init: float = 0.2,
        enzyme_scale: float = 1.0,
    ) -> None:
        super().__init__()
        self.d_model = int(d_model)
        self.vocab_size = int(vocab_size)
        self.max_len = int(max_len)
        self.num_heads = int(num_heads)
        self.atom_init = bool(atom_init)
        self.atom_scale = float(atom_scale)
        self.enzyme_tokens = bool(enzyme_tokens)
        self.enzyme_scale = float(enzyme_scale)
        self.token_emb = nn.Embedding(self.vocab_size, self.d_model)
        self.pos_emb = nn.Embedding(self.max_len, self.d_model)
        self.source_type = nn.Parameter(torch.zeros(self.d_model)) if self.enzyme_tokens else None
        self.enzyme_type = nn.Parameter(torch.zeros(self.d_model)) if self.enzyme_tokens else None
        self.atom_feature_proj = (
            nn.Sequential(
                nn.LayerNorm(self.d_model),
                nn.Linear(self.d_model, self.d_model),
            )
            if self.atom_init
            else None
        )
        if self.atom_feature_proj is not None:
            final = self.atom_feature_proj[-1]
            if isinstance(final, nn.Linear):
                nn.init.zeros_(final.weight)
                if final.bias is not None:
                    nn.init.zeros_(final.bias)
        self.atom_gate = nn.Parameter(torch.tensor(float(atom_gate_init))) if self.atom_init else None
        self.enzyme_feature_proj = (
            nn.Sequential(
                nn.LayerNorm(self.d_model),
                nn.Linear(self.d_model, self.d_model),
            )
            if self.enzyme_tokens
            else None
        )
        if self.enzyme_feature_proj is not None:
            final = self.enzyme_feature_proj[-1]
            if isinstance(final, nn.Linear):
                nn.init.eye_(final.weight)
                if final.bias is not None:
                    nn.init.zeros_(final.bias)
        self.enzyme_gate = nn.Parameter(torch.tensor(float(enzyme_gate_init))) if self.enzyme_tokens else None
        self.layers = nn.ModuleList(
            [
                ProductSMILESSourceEncoderLayer(
                    d_model=self.d_model,
                    num_heads=self.num_heads,
                    dropout=float(dropout),
                    hidden_mult=float(hidden_mult),
                )
                for _ in range(max(0, int(num_layers)))
            ]
        )
        self.norm = nn.LayerNorm(self.d_model)

    @staticmethod
    def token_atom_weights(
        source_token_atom_mask: torch.Tensor,
        atom_mask: torch.Tensor,
        source_valid_mask: torch.Tensor | None = None,
        *,
        dtype: torch.dtype,
        device: torch.device,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if source_token_atom_mask.ndim != 3:
            raise ValueError(
                "source_token_atom_mask must have shape (batch, length, n_atoms), got "
                f"{tuple(source_token_atom_mask.shape)}"
            )
        if atom_mask.ndim != 2:
            raise ValueError(f"atom_mask must have shape (batch, n_atoms), got {tuple(atom_mask.shape)}")
        if (
            int(source_token_atom_mask.shape[0]) != int(atom_mask.shape[0])
            or int(source_token_atom_mask.shape[2]) != int(atom_mask.shape[1])
        ):
            raise ValueError(
                "source_token_atom_mask shape mismatch: "
                f"mask={tuple(source_token_atom_mask.shape)} atom_mask={tuple(atom_mask.shape)}"
            )
        weights = source_token_atom_mask.to(device=device, dtype=dtype)
        atom_valid = atom_mask.to(device=device).bool()
        weights = weights * atom_valid.unsqueeze(1).to(dtype=dtype)
        if source_valid_mask is not None:
            if tuple(source_valid_mask.shape) != tuple(source_token_atom_mask.shape[:2]):
                raise ValueError(
                    "source_valid_mask must have shape (batch, length), got "
                    f"{tuple(source_valid_mask.shape)} for token-atom mask {tuple(source_token_atom_mask.shape)}"
                )
            weights = weights * source_valid_mask.to(device=device).bool().unsqueeze(-1).to(dtype=dtype)
        denom = weights.sum(dim=-1, keepdim=True).clamp_min(1.0)
        normalized = weights / denom
        has_atom = weights.sum(dim=-1) > 0
        return normalized, has_atom

    @classmethod
    def pool_atom_feature(
        cls,
        atom_feature: torch.Tensor,
        atom_mask: torch.Tensor,
        source_token_atom_mask: torch.Tensor,
        source_valid_mask: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        weights, has_atom = cls.token_atom_weights(
            source_token_atom_mask,
            atom_mask,
            source_valid_mask,
            dtype=atom_feature.dtype,
            device=atom_feature.device,
        )
        pooled = torch.bmm(weights, atom_feature)
        pooled = pooled * has_atom.unsqueeze(-1).to(dtype=pooled.dtype)
        return pooled, has_atom

    @classmethod
    def pool_pair_feature(
        cls,
        pair_feature: torch.Tensor,
        atom_mask: torch.Tensor,
        source_token_atom_mask: torch.Tensor,
        source_valid_mask: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if pair_feature.ndim != 4:
            raise ValueError(
                "pair_feature must have shape (batch, n_atoms, n_atoms, channels), got "
                f"{tuple(pair_feature.shape)}"
            )
        if (
            int(pair_feature.shape[0]) != int(atom_mask.shape[0])
            or int(pair_feature.shape[1]) != int(atom_mask.shape[1])
            or int(pair_feature.shape[2]) != int(atom_mask.shape[1])
        ):
            raise ValueError(
                "pair_feature shape mismatch: "
                f"pair_feature={tuple(pair_feature.shape)} atom_mask={tuple(atom_mask.shape)}"
            )
        weights, has_atom = cls.token_atom_weights(
            source_token_atom_mask,
            atom_mask,
            source_valid_mask,
            dtype=pair_feature.dtype,
            device=pair_feature.device,
        )
        left = torch.einsum("bli,bijd->bljd", weights, pair_feature)
        token_pair = torch.einsum("bljd,bmj->blmd", left, weights)
        valid_pair = has_atom.unsqueeze(2) & has_atom.unsqueeze(1)
        token_pair = token_pair * valid_pair.unsqueeze(-1).to(dtype=token_pair.dtype)
        return token_pair, valid_pair

    @classmethod
    def pool_atom_enzyme_pair_feature(
        cls,
        pair_feature: torch.Tensor,
        atom_mask: torch.Tensor,
        enzyme_mask: torch.Tensor,
        source_token_atom_mask: torch.Tensor,
        source_valid_mask: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if pair_feature.ndim != 4:
            raise ValueError(
                "pair_feature must have shape (batch, n_atoms, n_residues, channels), got "
                f"{tuple(pair_feature.shape)}"
            )
        if atom_mask.ndim != 2:
            raise ValueError(f"atom_mask must have shape (batch, n_atoms), got {tuple(atom_mask.shape)}")
        if enzyme_mask.ndim != 2:
            raise ValueError(f"enzyme_mask must have shape (batch, n_residues), got {tuple(enzyme_mask.shape)}")
        if (
            int(pair_feature.shape[0]) != int(atom_mask.shape[0])
            or int(pair_feature.shape[0]) != int(enzyme_mask.shape[0])
            or int(pair_feature.shape[1]) != int(atom_mask.shape[1])
            or int(pair_feature.shape[2]) != int(enzyme_mask.shape[1])
        ):
            raise ValueError(
                "pair_feature shape mismatch: "
                f"pair_feature={tuple(pair_feature.shape)} atom_mask={tuple(atom_mask.shape)} "
                f"enzyme_mask={tuple(enzyme_mask.shape)}"
            )
        weights, has_atom = cls.token_atom_weights(
            source_token_atom_mask,
            atom_mask,
            source_valid_mask,
            dtype=pair_feature.dtype,
            device=pair_feature.device,
        )
        token_residue = torch.einsum("bli,bird->blrd", weights, pair_feature)
        residue_valid = enzyme_mask.to(device=pair_feature.device).bool()
        valid_pair = has_atom.unsqueeze(2) & residue_valid.unsqueeze(1)
        token_residue = token_residue * valid_pair.unsqueeze(-1).to(dtype=token_residue.dtype)
        return token_residue, valid_pair

    def forward(
        self,
        source_token_ids: torch.Tensor,
        source_valid_mask: torch.Tensor | None = None,
        *,
        atom_memory: torch.Tensor | None = None,
        atom_mask: torch.Tensor | None = None,
        source_token_atom_mask: torch.Tensor | None = None,
        enzyme_memory: torch.Tensor | None = None,
        enzyme_mask: torch.Tensor | None = None,
        attn_bias: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        if source_token_ids.ndim != 2:
            raise ValueError(
                f"source_token_ids must have shape (batch, length), got {tuple(source_token_ids.shape)}"
            )
        if int(source_token_ids.shape[1]) > self.max_len:
            raise RuntimeError(
                f"SMILES source length {int(source_token_ids.shape[1])} exceeds max_len={self.max_len}"
            )
        source_ids = source_token_ids.long().clamp(0, self.vocab_size - 1)
        if source_valid_mask is None:
            source_mask = source_ids.ne(SMILES_PAD_TOKEN_ID)
        else:
            source_mask = source_valid_mask.to(device=source_ids.device).bool()
        batch_size, seq_len = source_ids.shape
        pos = torch.arange(seq_len, device=source_ids.device).unsqueeze(0).expand(batch_size, seq_len)
        x = self.token_emb(source_ids) + self.pos_emb(pos)
        if self.source_type is not None:
            x = x + self.source_type.to(device=x.device, dtype=x.dtype).view(1, 1, -1)
        has_aligned_atom = torch.zeros_like(source_mask)
        if self.atom_init:
            if atom_memory is None or atom_mask is None or source_token_atom_mask is None:
                raise RuntimeError(
                    "ProductSMILESTokenPairEncoder atom_init=true requires atom_memory, atom_mask, and source_token_atom_mask"
                )
            if int(atom_memory.shape[-1]) != self.d_model:
                raise ValueError(
                    f"atom_memory last dim must be d_model={self.d_model}, got {tuple(atom_memory.shape)}"
                )
            pooled_atom, has_aligned_atom = self.pool_atom_feature(
                atom_memory.to(device=x.device, dtype=x.dtype),
                atom_mask.to(device=x.device),
                source_token_atom_mask.to(device=x.device),
                source_mask,
            )
            assert self.atom_feature_proj is not None and self.atom_gate is not None
            atom_delta = self.atom_feature_proj(pooled_atom)
            x = x + float(self.atom_scale) * torch.tanh(self.atom_gate).to(dtype=x.dtype) * atom_delta
        elif source_token_atom_mask is not None and atom_mask is not None:
            _, has_aligned_atom = self.token_atom_weights(
                source_token_atom_mask.to(device=x.device),
                atom_mask.to(device=x.device),
                source_mask,
                dtype=x.dtype,
                device=x.device,
            )
        encoder_valid_mask = source_mask
        enzyme_valid_mask = None
        enzyme_token_fraction = torch.zeros((), device=x.device, dtype=x.dtype)
        if self.enzyme_tokens:
            if enzyme_memory is None or enzyme_mask is None:
                raise RuntimeError(
                    "ProductSMILESTokenPairEncoder enzyme_tokens=true requires enzyme_memory and enzyme_mask"
                )
            if enzyme_memory.ndim != 3 or int(enzyme_memory.shape[-1]) != self.d_model:
                raise ValueError(
                    f"enzyme_memory must have shape (batch, n_residues, d_model={self.d_model}), got "
                    f"{tuple(enzyme_memory.shape)}"
                )
            if tuple(enzyme_mask.shape) != tuple(enzyme_memory.shape[:2]):
                raise ValueError(
                    "enzyme_mask must have shape (batch, n_residues), got "
                    f"{tuple(enzyme_mask.shape)} for enzyme_memory {tuple(enzyme_memory.shape)}"
                )
            assert self.enzyme_feature_proj is not None and self.enzyme_gate is not None
            enzyme_valid_mask = enzyme_mask.to(device=x.device).bool()
            enzyme_x = self.enzyme_feature_proj(enzyme_memory.to(device=x.device, dtype=x.dtype))
            enzyme_x = (
                float(self.enzyme_scale)
                * torch.tanh(self.enzyme_gate).to(device=x.device, dtype=x.dtype)
                * enzyme_x
            )
            if self.enzyme_type is not None:
                enzyme_x = enzyme_x + self.enzyme_type.to(device=x.device, dtype=x.dtype).view(1, 1, -1)
            enzyme_x = enzyme_x * enzyme_valid_mask.unsqueeze(-1).to(dtype=x.dtype)
            x = torch.cat([x, enzyme_x], dim=1)
            encoder_valid_mask = torch.cat([source_mask, enzyme_valid_mask], dim=1)
            valid_count_all = encoder_valid_mask.float().sum().clamp_min(1.0)
            enzyme_token_fraction = (enzyme_valid_mask.float().sum() / valid_count_all).to(dtype=x.dtype)
            if attn_bias is not None and int(attn_bias.shape[-1]) != int(x.shape[1]):
                raise ValueError(
                    "attn_bias length must match concatenated token+enzyme memory length, got "
                    f"bias={tuple(attn_bias.shape)} memory_length={int(x.shape[1])}"
                )
        elif attn_bias is not None and int(attn_bias.shape[-1]) != int(x.shape[1]):
            raise ValueError(
                "attn_bias length must match source token memory length when enzyme_tokens=false, got "
                f"bias={tuple(attn_bias.shape)} memory_length={int(x.shape[1])}"
            )
        source_mask.any(dim=1)
        has_any_token = encoder_valid_mask.any(dim=1)
        if not bool(has_any_token.all().item()):
            mask_for_attn = encoder_valid_mask.clone()
            mask_for_attn[~has_any_token, 0] = True
        else:
            mask_for_attn = encoder_valid_mask
        key_padding_mask = ~mask_for_attn
        for layer in self.layers:
            x = layer(x, key_padding_mask=key_padding_mask, attn_bias=attn_bias)
        x = self.norm(x) * encoder_valid_mask.unsqueeze(-1).to(dtype=x.dtype)
        valid_count = source_mask.float().sum().clamp_min(1.0)
        aligned_fraction = ((has_aligned_atom & source_mask).float().sum() / valid_count).to(dtype=x.dtype)
        out: dict[str, torch.Tensor] = {
            "memory": x,
            "memory_key_padding_mask": ~encoder_valid_mask,
            "encoder_valid_mask": encoder_valid_mask,
            "source_valid_mask": source_mask,
            "source_has_aligned_atom": has_aligned_atom.to(device=x.device),
            "token_atom_aligned_fraction": aligned_fraction,
            "enzyme_token_fraction": enzyme_token_fraction,
        }
        if enzyme_valid_mask is not None:
            out["enzyme_valid_mask"] = enzyme_valid_mask
        if self.atom_gate is not None:
            out["token_atom_init_gate"] = torch.tanh(self.atom_gate).to(device=x.device, dtype=x.dtype)
        if self.enzyme_gate is not None:
            out["token_enzyme_gate"] = torch.tanh(self.enzyme_gate).to(device=x.device, dtype=x.dtype)
        return out


class TSPairQualityHead(nn.Module):
    """Candidate-level TS quality scorer using pair hidden states and geometry summaries."""

    def __init__(
        self,
        d_pair: int,
        num_scalar_features: int = 8,
        dropout: float = 0.0,
        num_domains: int = 0,
        domain_embedding_dim: int = 16,
    ) -> None:
        super().__init__()
        self.num_scalar_features = int(num_scalar_features)
        self.num_domains = max(0, int(num_domains))
        self.domain_embedding_dim = int(domain_embedding_dim) if self.num_domains > 0 else 0
        self.domain_embedding = (
            nn.Embedding(self.num_domains, self.domain_embedding_dim) if self.num_domains > 0 else None
        )
        if self.domain_embedding is not None:
            nn.init.zeros_(self.domain_embedding.weight)
        in_dim = int(d_pair) * 3 + self.num_scalar_features + self.domain_embedding_dim
        self.net = nn.Sequential(
            nn.LayerNorm(in_dim),
            nn.Linear(in_dim, int(d_pair)),
            nn.GELU(),
            nn.Dropout(float(dropout)),
            nn.Linear(int(d_pair), 1),
        )

    @staticmethod
    def _masked_pair_mean(values: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        weights = mask.to(device=values.device, dtype=values.dtype)
        while weights.ndim < values.ndim:
            weights = weights.unsqueeze(-1)
        dims = tuple(range(1, values.ndim - 1)) if values.ndim == 4 else tuple(range(1, values.ndim))
        denom = weights.sum(dim=dims).clamp_min(1.0)
        return (values * weights).sum(dim=dims) / denom

    @staticmethod
    def _masked_scalar_mean(values: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        weights = mask.to(device=values.device, dtype=values.dtype)
        denom = weights.sum(dim=(1, 2)).clamp_min(1.0)
        return (values * weights).sum(dim=(1, 2)) / denom

    @staticmethod
    def _masked_scalar_std(values: torch.Tensor, mask: torch.Tensor, mean: torch.Tensor) -> torch.Tensor:
        weights = mask.to(device=values.device, dtype=values.dtype)
        denom = weights.sum(dim=(1, 2)).clamp_min(1.0)
        centered = (values - mean.view(-1, 1, 1)).pow(2)
        return ((centered * weights).sum(dim=(1, 2)) / denom).clamp_min(0.0).sqrt()

    @staticmethod
    def _masked_scalar_max(values: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        masked = values.masked_fill(~mask.to(device=values.device).bool(), -1.0e6)
        return masked.amax(dim=(1, 2)).clamp_min(0.0)

    def _fit_scalar_features(self, scalars: torch.Tensor) -> torch.Tensor:
        if scalars.shape[-1] == self.num_scalar_features:
            return scalars
        if scalars.shape[-1] > self.num_scalar_features:
            return scalars[..., : self.num_scalar_features]
        pad = scalars.new_zeros((*scalars.shape[:-1], self.num_scalar_features - scalars.shape[-1]))
        return torch.cat([scalars, pad], dim=-1)

    def forward(
        self,
        pair_hidden: torch.Tensor,
        candidate_d: torch.Tensor,
        reactant_d: torch.Tensor,
        atom_mask: torch.Tensor,
        *,
        distance_scale_A: float,
        source_domain_id: torch.Tensor | None = None,
        extra_scalar_features: torch.Tensor | None = None,
    ) -> torch.Tensor:
        valid = make_offdiag_mask(atom_mask).to(device=pair_hidden.device)
        cand_A = candidate_d.to(device=pair_hidden.device, dtype=pair_hidden.dtype) * float(distance_scale_A)
        react_A = reactant_d.to(device=pair_hidden.device, dtype=pair_hidden.dtype) * float(distance_scale_A)
        delta_A = (cand_A - react_A).abs()
        local = valid & ((cand_A < 8.0) | (react_A < 8.0))
        active_like = valid & (delta_A > 0.25) & (cand_A < 15.0)
        pair_all = self._masked_pair_mean(pair_hidden, valid)
        pair_local = self._masked_pair_mean(pair_hidden, local)
        pair_active = self._masked_pair_mean(pair_hidden, active_like)
        delta_mean = self._masked_scalar_mean(delta_A, valid)
        delta_std = self._masked_scalar_std(delta_A, valid, delta_mean)
        delta_max = self._masked_scalar_max(delta_A, valid)
        delta_local = self._masked_scalar_mean(delta_A, local)
        delta_active = self._masked_scalar_mean(delta_A, active_like)
        cand_local = self._masked_scalar_mean(cand_A, local)
        react_local = self._masked_scalar_mean(react_A, local)
        active_frac = active_like.to(dtype=pair_hidden.dtype).sum(dim=(1, 2)) / valid.to(dtype=pair_hidden.dtype).sum(dim=(1, 2)).clamp_min(1.0)
        base_scalars = torch.stack(
            [
                delta_mean / 5.0,
                delta_std / 5.0,
                delta_max / 10.0,
                delta_local / 5.0,
                delta_active / 5.0,
                cand_local / 15.0,
                react_local / 15.0,
                active_frac,
            ],
            dim=-1,
        )
        if extra_scalar_features is not None:
            extra = extra_scalar_features.to(device=pair_hidden.device, dtype=pair_hidden.dtype)
            if extra.ndim != 2 or extra.shape[0] != pair_hidden.shape[0]:
                raise ValueError(
                    f"extra_scalar_features must be [B,F], got {tuple(extra.shape)} for batch {pair_hidden.shape[0]}"
                )
            scalars = torch.cat([base_scalars, extra], dim=-1)
        else:
            scalars = base_scalars
        scalars = self._fit_scalar_features(scalars)
        features = [pair_all, pair_local, pair_active, scalars]
        if self.domain_embedding is not None:
            if source_domain_id is None:
                domain_id = torch.zeros((pair_hidden.shape[0],), device=pair_hidden.device, dtype=torch.long)
            else:
                domain_id = source_domain_id.to(device=pair_hidden.device, dtype=torch.long).view(-1)
                if domain_id.shape[0] != pair_hidden.shape[0]:
                    raise ValueError(
                        f"source_domain_id batch mismatch: {tuple(domain_id.shape)} vs {tuple(pair_hidden.shape)}"
                    )
            domain_id = domain_id.clamp(0, self.num_domains - 1)
            features.append(self.domain_embedding(domain_id).to(dtype=pair_hidden.dtype))
        return self.net(torch.cat(features, dim=-1)).squeeze(-1)


class EnzymeConditionAuxHead(nn.Module):
    """Predict a hashed enzyme identity from enzyme-conditioned TS atom/pair states."""

    def __init__(self, d_model: int, d_pair: int, num_buckets: int = 1024, dropout: float = 0.0) -> None:
        super().__init__()
        self.num_buckets = int(num_buckets)
        if self.num_buckets < 2:
            raise ValueError("enzyme condition aux head requires at least 2 buckets")
        hidden = max(int(d_model), int(d_pair))
        self.net = nn.Sequential(
            nn.LayerNorm(int(d_model) + int(d_pair)),
            nn.Linear(int(d_model) + int(d_pair), hidden),
            nn.GELU(),
            nn.Dropout(float(dropout)),
            nn.Linear(hidden, self.num_buckets),
        )

    @staticmethod
    def _masked_atom_mean(values: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        weights = mask.to(device=values.device, dtype=values.dtype)
        denom = weights.sum(dim=1, keepdim=True).clamp_min(1.0)
        return (values * weights.unsqueeze(-1)).sum(dim=1) / denom

    @staticmethod
    def _masked_pair_mean(values: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        weights = mask.to(device=values.device, dtype=values.dtype)
        denom = weights.sum(dim=(1, 2), keepdim=False).clamp_min(1.0)
        return (values * weights.unsqueeze(-1)).sum(dim=(1, 2)) / denom.unsqueeze(-1)

    def forward(self, atom_hidden: torch.Tensor, pair_hidden: torch.Tensor, atom_mask: torch.Tensor) -> torch.Tensor:
        valid_pair = make_offdiag_mask(atom_mask).to(device=pair_hidden.device)
        atom_pool = self._masked_atom_mean(atom_hidden, atom_mask.to(device=atom_hidden.device).bool())
        pair_pool = self._masked_pair_mean(pair_hidden, valid_pair)
        return self.net(torch.cat([atom_pool, pair_pool], dim=-1))


class ZymProModel(nn.Module):
    """Residual TS diffusion and complete-SMILES product generation."""

    @classmethod
    def config_kwargs(cls, config):
        parameters = inspect.signature(cls).parameters
        return {key: value for key, value in config.items() if key in parameters}

    def __init__(
        self,
        r_atom_dim: int,
        r_pair_dim: int,
        e_res_dim: int,
        e_pair_dim: int,
        d_model: int = 256,
        d_pair: int = 128,
        num_layers: int = 4,
        num_heads: int = 8,
        timesteps: int = 1000,
        beta_schedule: str = "linear",
        beta_start: float = 1e-4,
        beta_end: float = 2e-2,
        timestep_sampling: str = "uniform",
        logit_normal_mean: float = 0.8,
        logit_normal_std: float = 1.7,
        uniform_mix_prob: float = 0.0,
        ddim_grid_steps: int = 25,
        ddim_grid_jitter: int = 0,
        high_noise_mix_prob: float = 0.0,
        high_noise_min_t: int | None = None,
        dropout: float = 0.0,
        use_atom_features: bool = True,
        use_charge: bool = True,
        use_chirality: bool = False,
        use_reactant_graph_atom_metadata: bool = False,
        use_reactant_graph_pair_metadata: bool = False,
        use_enzyme_site_scores: bool = False,
        use_enzyme_global_token_context: bool = False,
        use_enzyme_sequence_meta: bool = False,
        use_enzyme_residue_meta: bool = False,
        use_reaction_center_head: bool = False,
        condition_on_reactant_distance: bool = False,
        reactant_distance_rbf: bool = True,
        reactant_distance_num_rbf: int = 32,
        reactant_distance_cutoff_A: float = 40.0,
        cross_pair_init_mode: str = "distance_rbf",
        cross_pair_num_heads: int = 4,
        cross_pair_dropout: float = 0.0,
        cross_pair_gate_init: float = 0.1,
        cross_pair_chunk_size: int = 16,
        cross_pair_bias_max: float = 8.0,
        cross_pair_log_diagnostics: bool = False,
        predict_type: str = "x0_residual",
        residual_target_scale_A: float = 2.0,
        distance_scale_A: float = 10.0,
        use_self_conditioning: bool = False,
        self_condition_prob: float = 0.5,
        rollout_self_conditioning: bool = False,
        rollout_self_condition_prob: float = 0.0,
        rollout_self_condition_steps: int = 25,
        use_static_reaction_latent: bool = False,
        static_reaction_dropout: float | None = None,
        use_path_barrier_corrector: bool = False,
        path_corrector_hidden_dim: int | None = None,
        path_corrector_dropout: float | None = None,
        path_corrector_time_hidden_dim: int | None = None,
        path_corrector_trust_radius_A: float = 1.0,
        path_corrector_query_noise_A: float = 0.15,
        path_corrector_energy_profile_supervision: bool = False,
        path_corrector_energy_auxiliary_only: bool = False,
        path_corrector_progress_temperature: float = 0.25,
        path_corrector_tangent_amplitude_max: float = 2.5,
        path_corrector_energy_profile_scale_max_delta: float = 0.10,
        path_corrector_energy_min_range_eV: float = 0.01,
        path_corrector_energy_slope_flat_fraction: float = 0.01,
        path_corrector_gate_max_abs: float = 1.0,
        path_corrector_time_offset_scale: float = 1.0,
        path_corrector_gate_init_effective: float = 0.0,
        path_corrector_time_gate_final_weight_std: float = 0.0,
        path_corrector_time_gate_final_bias: float = 0.0,
        ts_geometry_scope: str = "global",
        ts_geometry_process: str | None = None,
        ts_diffusion_process: str = "ddpm",
        use_quality_head: bool = False,
        use_pair_quality_head: bool = False,
        pair_quality_dropout: float = 0.0,
        pair_quality_num_scalar_features: int = 8,
        pair_quality_num_domains: int = 0,
        pair_quality_domain_dim: int = 16,
        use_enzyme_condition_aux_head: bool = False,
        enzyme_condition_aux_num_buckets: int = 1024,
        enzyme_condition_aux_dropout: float = 0.0,
        ts_enzyme_gate_init: float = 0.0,
        ts_atom_cross_gate_init: float = 0.0,
        ts_use_enzyme_pair_context: bool = False,
        enzyme_cond: dict | None = None,
        use_coord_residual_head: bool = False,
        coord_residual_scale_A: float = 2.0,
        use_product_smiles_decoder: bool = False,
        product_smiles_vocab_size: int = PRODUCT_SMILES_VOCAB_SIZE,
        product_smiles_max_len: int = 512,
        product_smiles_dropout: float = 0.05,
        product_smiles_hidden_mult: float = 4.0,
        product_smiles_num_layers: int = 4,
        product_smiles_num_heads: int = 8,
        product_smiles_memory_mode: str = "atom_only",
        product_smiles_source_num_layers: int = 2,
        product_smiles_source_copy_logit_bias: float = 0.0,
        product_smiles_source_copy_mode: str = "bias",
        product_smiles_source_copy_gate_init: float = 0.0,
        product_smiles_source_copy_gate_cap_start: float = 1.0,
        product_smiles_source_copy_gate_cap_end: float = 1.0,
        product_smiles_source_copy_gate_cap_warmup_steps: int = 0,
        product_smiles_source_copy_step_offset: int = 0,
        product_smiles_atom_memory_scale: float = 1.0,
        product_smiles_pair_memory_scale: float = 1.0,
        product_smiles_atom_memory_unmask_start_step: int = 0,
        product_smiles_atom_memory_unmask_warmup_steps: int = 0,
        product_smiles_source_graph_gate_init: float = 0.0,
        product_smiles_source_graph_scale: float = 1.0,
        product_smiles_source_pair_bias: bool = False,
        product_smiles_source_pair_bias_gate_init: float = 0.0,
        product_smiles_source_pair_bias_scale: float = 1.0,
        product_smiles_source_pair_bias_max: float = 4.0,
        use_product_smiles_candidate_scorer: bool = False,
        product_smiles_candidate_scorer_dropout: float = 0.05,
        product_smiles_candidate_scorer_hidden_mult: float = 2.0,
        use_product_smiles_token_encoder: bool = False,
        product_smiles_token_encoder_num_layers: int = 3,
        product_smiles_token_encoder_num_heads: int | None = None,
        product_smiles_token_encoder_dropout: float | None = None,
        product_smiles_token_encoder_hidden_mult: float | None = None,
        product_smiles_token_encoder_atom_init: bool = False,
        product_smiles_token_encoder_atom_gate_init: float = 0.0,
        product_smiles_token_encoder_atom_scale: float = 1.0,
        product_smiles_token_ts_pair_bias: bool = False,
        product_smiles_token_ts_bias_gate_init: float = 0.5,
        product_smiles_token_ts_bias_scale: float = 1.0,
        product_smiles_token_ts_bias_max: float = 4.0,
        product_smiles_token_enzyme_tokens: bool = False,
        product_smiles_token_enzyme_gate_init: float = 0.2,
        product_smiles_token_enzyme_scale: float = 1.0,
        product_smiles_token_enzyme_pair_bias: bool = False,
        product_smiles_token_enzyme_pair_bias_gate_init: float = 0.2,
        product_smiles_token_enzyme_pair_bias_scale: float = 1.0,
        product_smiles_token_enzyme_pair_bias_max: float = 4.0,
        product_smiles_token_ee_pair_bias: bool = False,
        product_ts_guide_mode: str = "none",
        product_ts_guide_detach: bool = True,
        product_ts_guide_activation_checkpoint: bool = False,
        product_ts_guide_num_rbf: int = 32,
        product_ts_guide_cutoff_A: float = 40.0,
        product_ts_guide_bias_scale: float = 1.0,
        product_ts_reactant_delta_bias: bool = False,
        product_ts_delta_num_rbf: int = 32,
        product_ts_delta_cutoff_A: float = 10.0,
        product_ts_delta_abs: bool = False,
        reactant_encoder_mode: str = "cached",
    ) -> None:
        super().__init__()
        self.reactant_encoder_mode = str(reactant_encoder_mode or "cached").lower()
        self.reactant_unimol2_encoder = (
            (None)
        )
        self.predict_type = str(predict_type).lower()
        self.residual_target_scale_A = float(residual_target_scale_A)
        self.distance_scale_A = float(distance_scale_A)
        self.use_self_conditioning = bool(use_self_conditioning)
        self.self_condition_prob = float(self_condition_prob)
        self.rollout_self_conditioning = bool(rollout_self_conditioning)
        self.rollout_self_condition_prob = float(rollout_self_condition_prob)
        self.rollout_self_condition_steps = int(rollout_self_condition_steps)
        self.use_static_reaction_latent = bool(use_static_reaction_latent)
        self.use_path_barrier_corrector = bool(use_path_barrier_corrector)
        self.path_corrector_trust_radius_A = float(path_corrector_trust_radius_A)
        self.path_corrector_query_noise_A = float(path_corrector_query_noise_A)
        self.path_corrector_energy_profile_supervision = bool(
            path_corrector_energy_profile_supervision
        )
        self.path_corrector_energy_auxiliary_only = bool(
            path_corrector_energy_auxiliary_only
        )
        self.path_corrector_energy_min_range_eV = float(
            path_corrector_energy_min_range_eV
        )
        self.path_corrector_energy_slope_flat_fraction = float(
            path_corrector_energy_slope_flat_fraction
        )
        self.path_corrector_tangent_amplitude_max = float(
            path_corrector_tangent_amplitude_max
        )
        # DDP with ``find_unused_parameters=True`` wraps every tensor returned
        # from ``forward`` in an independent _DDPSink node.  Keep the exact
        # pre-wrapper z_ER tensor for the geometry-only gradient audit; the
        # public output remains unchanged and is still used for metrics.
        self._reaction_latent_gradient_probe_tensor: torch.Tensor | None = None
        self._path_corrector_raw_gradient_probe_tensor: torch.Tensor | None = None
        self._path_corrector_gate_gradient_probe_tensor: torch.Tensor | None = None
        if self.use_path_barrier_corrector:
            if not self.use_static_reaction_latent:
                raise ValueError(
                    "path barrier corrector requires the static product-free "
                    "reaction latent for TS generation"
                )
            if self.path_corrector_trust_radius_A <= 0.0:
                raise ValueError("path_corrector_trust_radius_A must be positive")
            if self.path_corrector_query_noise_A < 0.0:
                raise ValueError("path_corrector_query_noise_A must be non-negative")
            if self.path_corrector_energy_profile_supervision:
                if self.path_corrector_energy_min_range_eV <= 0.0:
                    raise ValueError(
                        "path_corrector_energy_min_range_eV must be positive"
                    )
                if not 0.0 < self.path_corrector_energy_slope_flat_fraction < 1.0:
                    raise ValueError(
                        "path_corrector_energy_slope_flat_fraction must be in (0, 1)"
                    )
                if self.path_corrector_tangent_amplitude_max <= 0.0:
                    raise ValueError(
                        "path_corrector_tangent_amplitude_max must be positive"
                    )
        self.ts_geometry_scope = str(ts_geometry_scope or "global").lower()
        if self.ts_geometry_scope not in {"global", "all", "intra_component", "intra-component", "component"}:
            raise ValueError(f"unsupported ts_geometry_scope: {ts_geometry_scope}")
        requested_process = ts_geometry_process if ts_geometry_process is not None else ts_diffusion_process
        self.ts_geometry_process = str(requested_process or "ddpm").lower()
        if self.ts_geometry_process != "ddpm":
            raise ValueError("TS generation uses residual DDPM")
        # Kept for old checkpoints and downstream code that reads this attribute.
        self.ts_diffusion_process = self.ts_geometry_process
        if enzyme_cond is not None:
            if not isinstance(enzyme_cond, dict):
                raise TypeError("model.enzyme_cond must be a mapping when provided")
            if "inject_bee" in enzyme_cond:
                ts_use_enzyme_pair_context = bool(enzyme_cond["inject_bee"])
        self.ts_use_enzyme_pair_context = bool(ts_use_enzyme_pair_context)
        self.use_coord_residual_head = bool(use_coord_residual_head)
        self.coord_residual_scale_A = float(coord_residual_scale_A)
        self.use_product_smiles_decoder = bool(use_product_smiles_decoder)
        self.use_product_smiles_token_encoder = bool(use_product_smiles_token_encoder)
        if self.use_product_smiles_token_encoder and not self.use_product_smiles_decoder:
            raise ValueError("use_product_smiles_token_encoder=true requires use_product_smiles_decoder=true")
        self.use_product_smiles_token_ts_pair_bias = bool(product_smiles_token_ts_pair_bias)
        self.use_product_smiles_token_enzyme_tokens = bool(product_smiles_token_enzyme_tokens)
        self.use_product_smiles_token_enzyme_pair_bias = bool(product_smiles_token_enzyme_pair_bias)
        self.use_product_smiles_token_ee_pair_bias = bool(product_smiles_token_ee_pair_bias)
        if self.use_product_smiles_token_enzyme_pair_bias and not self.use_product_smiles_token_enzyme_tokens:
            raise ValueError(
                "product_smiles_token_enzyme_pair_bias=true requires product_smiles_token_enzyme_tokens=true"
            )
        if self.use_product_smiles_token_ee_pair_bias and not self.use_product_smiles_token_enzyme_tokens:
            raise ValueError("product_smiles_token_ee_pair_bias=true requires product_smiles_token_enzyme_tokens=true")
        self.product_smiles_token_encoder_num_heads = int(
            product_smiles_token_encoder_num_heads
            if product_smiles_token_encoder_num_heads is not None
            else product_smiles_num_heads
        )
        self.product_ts_guide_mode = str(product_ts_guide_mode or "none").lower()
        if self.product_ts_guide_mode not in {"none", "static_pair_bias", "static_pair_bias_plus_hidden"}:
            raise ValueError(f"unsupported product_ts_guide_mode: {product_ts_guide_mode}")
        self.product_ts_guide_detach = bool(product_ts_guide_detach)
        self.product_ts_guide_activation_checkpoint = bool(product_ts_guide_activation_checkpoint)
        self.product_ts_guide_bias_scale = float(product_ts_guide_bias_scale)
        self.product_ts_reactant_delta_bias = bool(product_ts_reactant_delta_bias)
        self.product_ts_delta_abs = bool(product_ts_delta_abs)
        self.memory = InteractionMemoryInit(
            r_atom_dim=r_atom_dim,
            r_pair_dim=r_pair_dim,
            e_res_dim=e_res_dim,
            e_pair_dim=e_pair_dim,
            d_model=d_model,
            d_pair=d_pair,
            use_atom_features=use_atom_features,
            use_charge=use_charge,
            use_chirality=use_chirality,
            use_reactant_graph_atom_metadata=use_reactant_graph_atom_metadata,
            use_reactant_graph_pair_metadata=use_reactant_graph_pair_metadata,
            use_enzyme_site_scores=use_enzyme_site_scores,
            use_enzyme_global_token_context=use_enzyme_global_token_context,
            use_enzyme_sequence_meta=use_enzyme_sequence_meta,
            use_enzyme_residue_meta=use_enzyme_residue_meta,
            condition_on_reactant_distance=condition_on_reactant_distance,
            reactant_distance_rbf=reactant_distance_rbf,
            reactant_distance_num_rbf=reactant_distance_num_rbf,
            reactant_distance_cutoff_A=reactant_distance_cutoff_A,
            distance_scale_A=distance_scale_A,
            cross_pair_init_mode=cross_pair_init_mode,
            cross_pair_num_heads=cross_pair_num_heads,
            cross_pair_dropout=cross_pair_dropout,
            cross_pair_gate_init=cross_pair_gate_init,
            cross_pair_chunk_size=cross_pair_chunk_size,
            cross_pair_bias_max=cross_pair_bias_max,
            cross_pair_log_diagnostics=cross_pair_log_diagnostics,
        )
        self.one_shot_bond_head = (
            (None)
        )
        static_reaction_dropout_value = (
            float(dropout)
            if static_reaction_dropout is None
            else float(static_reaction_dropout)
        )
        self.reaction_attention = (
            StaticReactionAttention(
                d_model=d_model,
                d_pair=d_pair,
                num_heads=num_heads,
                dropout=static_reaction_dropout_value,
            )
            if self.use_static_reaction_latent
            else None
        )
        self.bond_head = (
            CleanBondEditHead(
                d_pair=d_pair,
                num_classes=RMCD_NUM_CLEAN_ACTIONS,
                dropout=static_reaction_dropout_value,
            )
            if self.use_static_reaction_latent
            else None
        )
        corrector_dropout_value = (
            float(dropout)
            if path_corrector_dropout is None
            else float(path_corrector_dropout)
        )
        self.path_corrector = (
            TwoSidedPathBarrierCorrector(
                d_pair=d_pair,
                hidden_dim=path_corrector_hidden_dim,
                dropout=corrector_dropout_value,
                energy_profile_supervision=path_corrector_energy_profile_supervision,
                energy_auxiliary_only=path_corrector_energy_auxiliary_only,
                progress_temperature=path_corrector_progress_temperature,
                tangent_amplitude_max=path_corrector_tangent_amplitude_max,
                energy_profile_scale_max_delta=(
                    path_corrector_energy_profile_scale_max_delta
                ),
            )
            if self.use_path_barrier_corrector
            else None
        )
        self.path_corrector_time_gate = (
            BoundedCorrectorTimeGate(
                time_dim=d_model,
                hidden_dim=path_corrector_time_hidden_dim,
                max_abs_gate=path_corrector_gate_max_abs,
                time_offset_scale=path_corrector_time_offset_scale,
                initial_effective_gate=path_corrector_gate_init_effective,
                final_weight_std=path_corrector_time_gate_final_weight_std,
                final_bias=path_corrector_time_gate_final_bias,
            )
            if self.use_path_barrier_corrector
            else None
        )
        self.ts = TSPairTransformer(
            d_model=d_model,
            d_pair=d_pair,
            num_layers=num_layers,
            num_heads=num_heads,
            time_dim=d_model,
            dropout=dropout,
            pair_to_atom=True,
            use_self_conditioning=use_self_conditioning,
            enzyme_gate_init=ts_enzyme_gate_init,
            atom_cross_gate_init=ts_atom_cross_gate_init,
            use_enzyme_pair_context=self.ts_use_enzyme_pair_context,
            use_reaction_mode_diffusion=False,
            reaction_mode_probability_mode='legacy',
            use_static_bond_guidance=False,
            bond_guidance_num_classes=RMCD_NUM_CLEAN_ACTIONS,
            use_static_reaction_latent=self.use_static_reaction_latent,
        )
        self.scheduler = DDPMScheduler(
            num_timesteps=timesteps,
            beta_start=beta_start,
            beta_end=beta_end,
            schedule=beta_schedule,
            timestep_sampling=timestep_sampling,
            logit_normal_mean=logit_normal_mean,
            logit_normal_std=logit_normal_std,
            uniform_mix_prob=uniform_mix_prob,
            ddim_grid_steps=ddim_grid_steps,
            ddim_grid_jitter=ddim_grid_jitter,
            high_noise_mix_prob=high_noise_mix_prob,
            high_noise_min_t=high_noise_min_t,
        )
        self.reaction_center_head = (
            nn.Sequential(nn.LayerNorm(d_model), nn.Linear(d_model, d_model), nn.GELU(), nn.Linear(d_model, 1))
            if use_reaction_center_head
            else None
        )
        self.quality_head = (
            nn.Sequential(nn.LayerNorm(d_model), nn.Linear(d_model, d_model), nn.GELU(), nn.Linear(d_model, 1))
            if use_quality_head
            else None
        )
        self.pair_quality_head = (
            TSPairQualityHead(
                d_pair=d_pair,
                num_scalar_features=int(pair_quality_num_scalar_features),
                dropout=float(pair_quality_dropout),
                num_domains=int(pair_quality_num_domains),
                domain_embedding_dim=int(pair_quality_domain_dim),
            )
            if use_pair_quality_head
            else None
        )
        self.enzyme_condition_aux_head = (
            EnzymeConditionAuxHead(
                d_model=d_model,
                d_pair=d_pair,
                num_buckets=int(enzyme_condition_aux_num_buckets),
                dropout=float(enzyme_condition_aux_dropout),
            )
            if use_enzyme_condition_aux_head
            else None
        )
        self.coord_residual_head = (
            nn.Sequential(nn.LayerNorm(d_model), nn.Linear(d_model, d_model), nn.GELU(), nn.Linear(d_model, 3))
            if use_coord_residual_head
            else None
        )
        self.product_smiles_decoder = (
            ProductSMILESDecoder(
                d_model=d_model,
                d_pair=d_pair,
                vocab_size=int(product_smiles_vocab_size),
                max_len=int(product_smiles_max_len),
                dropout=float(product_smiles_dropout),
                hidden_mult=float(product_smiles_hidden_mult),
                num_layers=int(product_smiles_num_layers),
                num_heads=int(product_smiles_num_heads),
                memory_mode=str(product_smiles_memory_mode),
                source_num_layers=int(product_smiles_source_num_layers),
                source_copy_logit_bias=float(product_smiles_source_copy_logit_bias),
                source_copy_mode=str(product_smiles_source_copy_mode),
                source_copy_gate_init=float(product_smiles_source_copy_gate_init),
                source_copy_gate_cap_start=float(product_smiles_source_copy_gate_cap_start),
                source_copy_gate_cap_end=float(product_smiles_source_copy_gate_cap_end),
                source_copy_gate_cap_warmup_steps=int(product_smiles_source_copy_gate_cap_warmup_steps),
                source_copy_step_offset=int(product_smiles_source_copy_step_offset),
                atom_memory_scale=float(product_smiles_atom_memory_scale),
                pair_memory_scale=float(product_smiles_pair_memory_scale),
                atom_memory_unmask_start_step=int(product_smiles_atom_memory_unmask_start_step),
                atom_memory_unmask_warmup_steps=int(product_smiles_atom_memory_unmask_warmup_steps),
                source_graph_gate_init=float(product_smiles_source_graph_gate_init),
                source_graph_scale=float(product_smiles_source_graph_scale),
                source_pair_bias=bool(product_smiles_source_pair_bias),
                source_pair_bias_gate_init=float(product_smiles_source_pair_bias_gate_init),
                source_pair_bias_scale=float(product_smiles_source_pair_bias_scale),
                source_pair_bias_max=float(product_smiles_source_pair_bias_max),
                use_candidate_scorer=bool(use_product_smiles_candidate_scorer),
                candidate_scorer_dropout=float(product_smiles_candidate_scorer_dropout),
                candidate_scorer_hidden_mult=float(product_smiles_candidate_scorer_hidden_mult),
            )
            if self.use_product_smiles_decoder
            else None
        )
        self.product_smiles_token_encoder = (
            ProductSMILESTokenPairEncoder(
                d_model=int(d_model),
                vocab_size=int(product_smiles_vocab_size),
                max_len=int(product_smiles_max_len),
                num_layers=int(product_smiles_token_encoder_num_layers),
                num_heads=int(self.product_smiles_token_encoder_num_heads),
                dropout=float(
                    product_smiles_token_encoder_dropout
                    if product_smiles_token_encoder_dropout is not None
                    else product_smiles_dropout
                ),
                hidden_mult=float(
                    product_smiles_token_encoder_hidden_mult
                    if product_smiles_token_encoder_hidden_mult is not None
                    else product_smiles_hidden_mult
                ),
                atom_init=bool(product_smiles_token_encoder_atom_init),
                atom_gate_init=float(product_smiles_token_encoder_atom_gate_init),
                atom_scale=float(product_smiles_token_encoder_atom_scale),
                enzyme_tokens=bool(product_smiles_token_enzyme_tokens),
                enzyme_gate_init=float(product_smiles_token_enzyme_gate_init),
                enzyme_scale=float(product_smiles_token_enzyme_scale),
            )
            if self.use_product_smiles_token_encoder
            else None
        )
        if self.product_ts_guide_mode != "none":
            self.product_ts_distance_rbf = GaussianBasisEmbedding(
                num_bins=int(product_ts_guide_num_rbf),
                min_value=0.0,
                max_value=float(product_ts_guide_cutoff_A),
            )
            self.product_ts_distance_proj = nn.Sequential(
                nn.Linear(int(product_ts_guide_num_rbf), d_pair),
                nn.GELU(),
                nn.Linear(d_pair, d_pair),
            )
            self.product_ts_hidden_proj = (
                nn.Sequential(nn.LayerNorm(d_pair), nn.Linear(d_pair, d_pair), nn.GELU(), nn.Linear(d_pair, d_pair))
                if self.product_ts_guide_mode == "static_pair_bias_plus_hidden"
                else None
            )
            if self.product_ts_reactant_delta_bias:
                delta_cutoff = float(product_ts_delta_cutoff_A)
                self.product_ts_delta_rbf = GaussianBasisEmbedding(
                    num_bins=int(product_ts_delta_num_rbf),
                    min_value=0.0 if self.product_ts_delta_abs else -delta_cutoff,
                    max_value=delta_cutoff,
                )
                self.product_ts_delta_proj = nn.Sequential(
                    nn.Linear(int(product_ts_delta_num_rbf), d_pair),
                    nn.GELU(),
                    nn.Linear(d_pair, d_pair),
                )
            else:
                self.product_ts_delta_rbf = None
                self.product_ts_delta_proj = None
        else:
            self.product_ts_distance_rbf = None
            self.product_ts_distance_proj = None
            self.product_ts_hidden_proj = None
            self.product_ts_delta_rbf = None
            self.product_ts_delta_proj = None
        if (
            self.use_product_smiles_token_encoder
            and self.use_product_smiles_token_ts_pair_bias
            and self.product_ts_guide_mode != "none"
        ):
            self.product_token_ts_distance_rbf = GaussianBasisEmbedding(
                num_bins=int(product_ts_guide_num_rbf),
                min_value=0.0,
                max_value=float(product_ts_guide_cutoff_A),
            )
            self.product_token_ts_distance_proj = ProductTokenTSPairBiasProjection(
                num_features=int(product_ts_guide_num_rbf),
                num_heads=int(self.product_smiles_token_encoder_num_heads),
                hidden_dim=int(d_pair),
                gate_init=float(product_smiles_token_ts_bias_gate_init),
                scale=float(product_smiles_token_ts_bias_scale),
                max_bias=float(product_smiles_token_ts_bias_max),
            )
            if self.product_ts_reactant_delta_bias:
                delta_cutoff = float(product_ts_delta_cutoff_A)
                self.product_token_ts_delta_rbf = GaussianBasisEmbedding(
                    num_bins=int(product_ts_delta_num_rbf),
                    min_value=0.0 if self.product_ts_delta_abs else -delta_cutoff,
                    max_value=delta_cutoff,
                )
                self.product_token_ts_delta_proj = ProductTokenTSPairBiasProjection(
                    num_features=int(product_ts_delta_num_rbf),
                    num_heads=int(self.product_smiles_token_encoder_num_heads),
                    hidden_dim=int(d_pair),
                    gate_init=float(product_smiles_token_ts_bias_gate_init),
                    scale=float(product_smiles_token_ts_bias_scale),
                    max_bias=float(product_smiles_token_ts_bias_max),
                )
            else:
                self.product_token_ts_delta_rbf = None
                self.product_token_ts_delta_proj = None
        else:
            self.product_token_ts_distance_rbf = None
            self.product_token_ts_distance_proj = None
            self.product_token_ts_delta_rbf = None
            self.product_token_ts_delta_proj = None
        if (
            self.use_product_smiles_token_encoder
            and self.use_product_smiles_token_enzyme_tokens
            and self.use_product_smiles_token_enzyme_pair_bias
        ):
            self.product_token_enzyme_pair_proj = ProductTokenTSPairBiasProjection(
                num_features=int(d_pair),
                num_heads=int(self.product_smiles_token_encoder_num_heads),
                hidden_dim=int(d_pair),
                gate_init=float(product_smiles_token_enzyme_pair_bias_gate_init),
                scale=float(product_smiles_token_enzyme_pair_bias_scale),
                max_bias=float(product_smiles_token_enzyme_pair_bias_max),
            )
        else:
            self.product_token_enzyme_pair_proj = None
        if (
            self.use_product_smiles_token_encoder
            and self.use_product_smiles_token_enzyme_tokens
            and self.use_product_smiles_token_ee_pair_bias
        ):
            self.product_token_enzyme_ee_pair_proj = ProductTokenTSPairBiasProjection(
                num_features=int(d_pair),
                num_heads=int(self.product_smiles_token_encoder_num_heads),
                hidden_dim=int(d_pair),
                gate_init=float(product_smiles_token_enzyme_pair_bias_gate_init),
                scale=float(product_smiles_token_enzyme_pair_bias_scale),
                max_bias=float(product_smiles_token_enzyme_pair_bias_max),
            )
        else:
            self.product_token_enzyme_ee_pair_proj = None
        self.product_rc_head = (
            (None)
        )
        self.product_change_count_head = (
            (None)
        )
        self.product_typed_change_count_head = (
            (None)
        )
        self.product_degree_change_head = (
            (None)
        )
        self.product_geometry_head = None

    @property
    def residual_scale_norm(self) -> float:
        return self.residual_target_scale_A / max(self.distance_scale_A, 1.0e-8)


    def reactant_feature_batch(self, batch: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
        return batch

    def diffusion_target(self, batch: dict[str, torch.Tensor]) -> torch.Tensor:
        intra_scope = self.ts_geometry_scope in {"intra_component", "intra-component", "component"}
        if "D_R" not in batch:
            raise KeyError(f"{self.predict_type} predict_type requires batch['D_R']")
        target = (batch["D_TS"] - batch["D_R"]) / self.residual_scale_norm
        if intra_scope:
            if "R_same_component_pair_mask" not in batch:
                raise KeyError("ts_geometry_scope=intra_component requires batch['R_same_component_pair_mask']")
            same = batch["R_same_component_pair_mask"].to(device=target.device).bool()
            target = torch.where(same, target, torch.zeros_like(target))
        return symmetrize_zero_diagonal(target)


    @staticmethod
    def one_shot_bond_pair_mask(atom_mask: torch.Tensor) -> torch.Tensor:
        """Valid unordered-bond domain derived only from reactant atom padding.

        In particular this must not consume ``bond_valid_mask`` because some
        historical Product pipelines derived that tensor from target-side
        information.
        """
        atom_valid = atom_mask.bool()
        valid = atom_valid[:, :, None] & atom_valid[:, None, :]
        diagonal = torch.eye(
            valid.shape[-1],
            device=valid.device,
            dtype=torch.bool,
        ).unsqueeze(0)
        return valid & ~diagonal


    def _clean_bond_matrix(self, bonds: torch.Tensor, *, num_classes: int | None = None) -> torch.Tensor:
        max_class = int(num_classes if num_classes is not None else max(int(self.product_charge_max), 4))
        out = bonds.to(device=bonds.device).long().clamp(0, max_class)
        n = out.shape[-1]
        out = torch.maximum(out, out.transpose(1, 2))
        eye = torch.eye(n, device=out.device, dtype=torch.bool).view(1, n, n)
        return out.masked_fill(eye, 0)


    def reaction_mode_target_from_bonds(
        self,
        reactant_bonds: torch.Tensor,
        product_bonds: torch.Tensor,
    ) -> torch.Tensor:
        """Encode aligned R->P bond edits as the six clean RMCD actions."""
        reactant = self._clean_bond_matrix(reactant_bonds, num_classes=4)
        product = self._clean_bond_matrix(product_bonds, num_classes=4)
        if reactant.shape != product.shape:
            raise ValueError(
                "RMCD reactant/product bond shape mismatch: "
                f"{tuple(reactant.shape)} vs {tuple(product.shape)}"
            )
        actions = torch.where(product == reactant, torch.zeros_like(product), product + 1)
        return torch.maximum(actions, actions.transpose(1, 2))


    def build_one_shot_bond_targets(
        self,
        batch: dict[str, torch.Tensor],
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Build clean R->P edit supervision without exposing it to the head."""
        missing = [
            key
            for key in ("R_bond_type_matrix", "P_bond_type_matrix", "R_atom_mask")
            if key not in batch
        ]
        if missing:
            raise KeyError(
                "one-shot clean bond supervision is missing required tensors: "
                f"{missing}"
            )
        has_product = batch.get("has_product_bond")
        if isinstance(has_product, torch.Tensor):
            has_product = has_product.to(
                device=batch["R_atom_mask"].device
            ).bool().reshape(-1)
            if has_product.numel() != batch["R_atom_mask"].shape[0] or not bool(
                has_product.all().item()
            ):
                raise ValueError(
                    "one-shot bond training requires Product bond labels for every row"
                )
        targets = self.reaction_mode_target_from_bonds(
            batch["R_bond_type_matrix"],
            batch["P_bond_type_matrix"],
        )
        valid = self.one_shot_bond_pair_mask(batch["R_atom_mask"])
        targets = targets.to(device=valid.device).masked_fill(~valid, RMCD_KEEP)
        if torch.any(targets < 0) or torch.any(
            targets >= 6
        ):
            raise ValueError("one-shot clean target contains an action outside [0, 5]")
        return targets, valid


    def predict_static_reaction(
        self,
        *,
        memory: dict[str, torch.Tensor],
        reactant_bonds: torch.Tensor,
    ) -> dict[str, torch.Tensor]:
        """Encode one continuous, product-free E+R reaction representation.

        The returned ``reaction_latent`` is the only reaction signal consumed
        by geometry.  Clean bond probabilities are an auxiliary readout and are
        never fed back into the denoiser.
        """
        if self.reaction_attention is None or self.bond_head is None:
            raise RuntimeError(
                "static reaction latent is disabled; set "
                "use_static_reaction_latent=true"
            )
        before = int(self.reaction_attention.forward_calls)
        encoded = self.reaction_attention(
            r0=memory["R0"],
            e_cond=memory["E_cond"],
            b_rr0=memory["B_RR0"],
            b_re0=memory["B_RE0"],
            atom_mask=memory["R_atom_mask"],
            e_mask=memory["E_pocket_mask"],
            reactant_bonds=reactant_bonds,
        )
        calls = int(self.reaction_attention.forward_calls) - before
        if calls != 1:
            raise RuntimeError(
                "static ReactionAttention forward-count invariant failed: "
                f"{calls}"
            )
        bond = self.bond_head(
            encoded["reaction_latent"],
            encoded["valid_pair_mask"],
        )
        reference = bond["logits"]
        return {
            **encoded,
            **bond,
            "forward_count": reference.new_tensor(float(calls)),
            "reaction_attention_forward_count": reference.new_tensor(float(calls)),
            "bond_diffusion_nfe": reference.new_zeros(()),
        }


    @staticmethod
    def _gather_corrector_path_frame(
        path: torch.Tensor,
        frame_index: torch.Tensor,
    ) -> torch.Tensor:
        if path.ndim < 2 or frame_index.ndim != 1 or path.shape[0] != frame_index.shape[0]:
            raise ValueError("path/frame_index batch shape mismatch")
        batch_index = torch.arange(path.shape[0], device=path.device)
        return path[batch_index, frame_index]

    @staticmethod
    @torch.no_grad()
    def _project_corrector_path_polyline(
        path_xyz_A: torch.Tensor,
        draft_query: torch.Tensor,
        reactant_distance_A: torch.Tensor,
        path_arc_A: torch.Tensor,
        frame_mask: torch.Tensor,
        atom_mask: torch.Tensor,
        pair_mask: torch.Tensor,
        barrier_index: torch.Tensor,
        *,
        residual_target_scale_A: float,
        coarse_points: int = 9,
        refinement_levels: int = 2,
        tangent_step_A: float = 1.0,
    ) -> dict[str, torch.Tensor]:
        """Build an fp32 coordinate-EDM teacher for the path Corrector.

        Each adjacent GSM frame is independently put into the left frame's
        pose with a *proper* Kabsch transform.  Candidate structures are then
        interpolated in Cartesian coordinates and converted to distances with
        ``cdist``.  Consequently every teacher point is a realizable 3-D EDM;
        the old elementwise interpolation between two distance matrices is
        deliberately not used.

        Projection uses nine coarse fractions followed by two three-point
        local refinements by default.  The tangent endpoint advances along the
        cached structural arc by at most one Angstrom toward the barrier and
        never crosses it.  GSM energy remains absent from this routine and is
        used only by the separate auxiliary-label builder.
        """
        if path_xyz_A.ndim != 4 or path_xyz_A.shape[-1] != 3:
            raise ValueError("path_xyz_A must have shape [B,K,N,3]")
        if draft_query.ndim != 3:
            raise ValueError("draft_query must have shape [B,N,N]")
        batch_size, frame_count, atom_count = path_xyz_A.shape[:3]
        expected_pair_shape = (batch_size, atom_count, atom_count)
        if tuple(draft_query.shape) != expected_pair_shape:
            raise ValueError("path_xyz_A/draft_query shape mismatch")
        if tuple(reactant_distance_A.shape) != expected_pair_shape:
            raise ValueError("reactant_distance_A must match draft_query")
        if tuple(path_arc_A.shape) != (batch_size, frame_count):
            raise ValueError("path_arc_A must match path_xyz_A [B,K]")
        if tuple(frame_mask.shape) != (batch_size, frame_count):
            raise ValueError("frame_mask must match path_xyz_A [B,K]")
        if tuple(atom_mask.shape) != (batch_size, atom_count):
            raise ValueError("atom_mask must match path_xyz_A [B,N]")
        if tuple(pair_mask.shape) != expected_pair_shape:
            raise ValueError("pair_mask must match draft_query [B,N,N]")
        if tuple(barrier_index.shape) != (batch_size,):
            raise ValueError("barrier_index must have shape [B]")
        if float(residual_target_scale_A) <= 0.0:
            raise ValueError("residual_target_scale_A must be positive")
        if int(coarse_points) != 9:
            raise ValueError("coordinate-EDM teacher requires exactly 9 coarse points")
        if int(refinement_levels) != 2:
            raise ValueError("coordinate-EDM teacher requires exactly 2 refinement levels")
        if float(tangent_step_A) <= 0.0:
            raise ValueError("tangent_step_A must be positive")

        device = path_xyz_A.device
        # This routine is called from a bf16-autocast training forward.  Merely
        # casting inputs is insufficient because autocast could still lower
        # cdist/SVD intermediates, so explicitly disable it for the complete
        # privileged teacher calculation.
        with torch.autocast(device_type=device.type, enabled=False):
            path_xyz = torch.nan_to_num(
                path_xyz_A.detach().to(device=device, dtype=torch.float32)
            )
            draft = symmetrize_zero_diagonal(
                draft_query.detach().to(device=device, dtype=torch.float32)
            )
            reactant_distance = symmetrize_zero_diagonal(
                reactant_distance_A.detach().to(device=device, dtype=torch.float32)
            )
            path_arc = path_arc_A.detach().to(device=device, dtype=torch.float32)
            frames = frame_mask.detach().to(device=device, dtype=torch.bool)
            atoms = atom_mask.detach().to(device=device, dtype=torch.bool)
            pairs = pair_mask.detach().to(device=device, dtype=torch.bool)
            off_diagonal = ~torch.eye(
                atom_count,
                device=device,
                dtype=torch.bool,
            ).unsqueeze(0)
            pairs = pairs & atoms[:, :, None] & atoms[:, None, :] & off_diagonal
            pair_weight = pairs.to(dtype=torch.float32)
            pair_count_raw = pair_weight.sum(dim=(1, 2))
            pair_count = pair_count_raw.clamp_min(1.0)
            barrier = barrier_index.detach().to(
                device=device,
                dtype=torch.long,
            ).clamp(0, max(frame_count - 1, 0))

            def _empty_projection() -> dict[str, torch.Tensor]:
                zero_pair = torch.zeros(
                    expected_pair_shape,
                    device=device,
                    dtype=torch.float32,
                )
                zero_scalar = torch.zeros(
                    (batch_size,),
                    device=device,
                    dtype=torch.float32,
                )
                return {
                    "projected_delta": zero_pair,
                    "tangent_endpoint_delta": zero_pair.clone(),
                    "selected_segment": torch.zeros(
                        (batch_size,),
                        device=device,
                        dtype=torch.long,
                    ),
                    "selected_fraction": zero_scalar,
                    "projected_coordinate": zero_scalar.clone(),
                    "target_coordinate": zero_scalar.clone(),
                    "projection_error": zero_scalar.clone(),
                    "projection_available": torch.zeros(
                        (batch_size,),
                        device=device,
                        dtype=torch.bool,
                    ),
                }

            # All-ineligible collate shards intentionally carry K=1.  They
            # have no path segment but must still execute the ordinary DDPM.
            if frame_count < 2 or atom_count < 2:
                return _empty_projection()

            # Proper-Kabsch align every right endpoint into its left
            # endpoint's pose, using only valid atoms.  Invalid/padded rows
            # are kept numerically finite for the batched SVD and masked out
            # before segment selection.
            left = path_xyz[:, :-1]
            right = path_xyz[:, 1:]
            atom_weight = atoms[:, None, :, None].to(dtype=torch.float32)
            valid_atom_count = atom_weight.sum(dim=2).clamp_min(1.0)
            left_center = (left * atom_weight).sum(dim=2) / valid_atom_count
            right_center = (right * atom_weight).sum(dim=2) / valid_atom_count
            left_centered = (left - left_center[:, :, None, :]) * atom_weight
            right_centered = (right - right_center[:, :, None, :]) * atom_weight
            covariance = right_centered.transpose(-1, -2) @ left_centered
            u, _singular_values, vh = torch.linalg.svd(
                covariance,
                full_matrices=False,
            )
            unrestricted_rotation = u @ vh
            handedness = torch.where(
                torch.linalg.det(unrestricted_rotation) < 0.0,
                unrestricted_rotation.new_tensor(-1.0),
                unrestricted_rotation.new_tensor(1.0),
            )
            correction_diagonal = torch.ones(
                (*handedness.shape, 3),
                device=device,
                dtype=torch.float32,
            )
            correction_diagonal[..., -1] = handedness
            rotation = u @ torch.diag_embed(correction_diagonal) @ vh
            right_aligned = (
                (right - right_center[:, :, None, :]) @ rotation
                + left_center[:, :, None, :]
            )

            original_finite = torch.isfinite(path_xyz_A.detach()).all(dim=-1)
            frame_xyz_finite = (original_finite | ~atoms[:, None, :]).all(dim=-1)
            arc_finite = torch.isfinite(path_arc)
            segment_arc = path_arc[:, 1:] - path_arc[:, :-1]
            segment_valid = (
                frames[:, :-1]
                & frames[:, 1:]
                & frame_xyz_finite[:, :-1]
                & frame_xyz_finite[:, 1:]
                & arc_finite[:, :-1]
                & arc_finite[:, 1:]
                & (segment_arc > 1.0e-8)
                & (atoms.sum(dim=1, keepdim=True) >= 2)
                & (pair_count_raw[:, None] > 0.0)
            )
            barrier_valid = (
                frames.gather(1, barrier[:, None]).squeeze(1)
                & arc_finite.gather(1, barrier[:, None]).squeeze(1)
                & frame_xyz_finite.gather(1, barrier[:, None]).squeeze(1)
            )
            projection_available = segment_valid.any(dim=1) & barrier_valid
            draft_distance = reactant_distance + (
                draft * float(residual_target_scale_A)
            )

            segment_count = frame_count - 1
            pair_eye = torch.eye(
                atom_count,
                device=device,
                dtype=torch.bool,
            ).view(1, 1, 1, atom_count, atom_count)

            def _candidate_distances(fractions: torch.Tensor) -> torch.Tensor:
                # fractions: [B,S,C].  Cartesian interpolation after alignment
                # is the operation that guarantees a rank<=3 Euclidean EDM.
                candidate_xyz = left[:, :, None] + fractions[
                    :, :, :, None, None
                ] * (right_aligned - left)[:, :, None]
                candidate_distance = torch.cdist(
                    candidate_xyz.reshape(-1, atom_count, 3),
                    candidate_xyz.reshape(-1, atom_count, 3),
                    p=2.0,
                    compute_mode="donot_use_mm_for_euclid_dist",
                ).reshape(
                    batch_size,
                    segment_count,
                    fractions.shape[2],
                    atom_count,
                    atom_count,
                )
                return candidate_distance.masked_fill(pair_eye, 0.0)

            def _candidate_errors(candidate_distance: torch.Tensor) -> torch.Tensor:
                error = (
                    (candidate_distance - draft_distance[:, None, None]).square()
                    * pair_weight[:, None, None]
                ).sum(dim=(-2, -1)) / pair_count[:, None, None]
                return error.masked_fill(~segment_valid[:, :, None], torch.inf)

            coarse_fraction = torch.linspace(
                0.0,
                1.0,
                steps=int(coarse_points),
                device=device,
                dtype=torch.float32,
            ).view(1, 1, -1).expand(batch_size, segment_count, -1)
            coarse_error = _candidate_errors(_candidate_distances(coarse_fraction))
            best_coarse = coarse_error.argmin(dim=2, keepdim=True)
            best_fraction = coarse_fraction.gather(2, best_coarse).squeeze(2)
            best_error = coarse_error.gather(2, best_coarse).squeeze(2)

            refinement_radius = 1.0 / float(int(coarse_points) - 1)
            for _ in range(int(refinement_levels)):
                refinement_radius *= 0.5
                local_offset = best_fraction.new_tensor(
                    [-refinement_radius, 0.0, refinement_radius]
                )
                local_fraction = (
                    best_fraction[:, :, None] + local_offset.view(1, 1, 3)
                ).clamp(0.0, 1.0)
                local_error = _candidate_errors(
                    _candidate_distances(local_fraction)
                )
                best_local = local_error.argmin(dim=2, keepdim=True)
                best_fraction = local_fraction.gather(
                    2,
                    best_local,
                ).squeeze(2)
                best_error = local_error.gather(2, best_local).squeeze(2)

            selected_segment = best_error.argmin(dim=1)
            selected_fraction = best_fraction.gather(
                1,
                selected_segment[:, None],
            ).squeeze(1)
            selected_error = best_error.gather(
                1,
                selected_segment[:, None],
            ).squeeze(1)
            selected_left = ZymProModel._gather_corrector_path_frame(
                left,
                selected_segment,
            )
            selected_right = ZymProModel._gather_corrector_path_frame(
                right_aligned,
                selected_segment,
            )
            projected_xyz = selected_left + selected_fraction[:, None, None] * (
                selected_right - selected_left
            )
            projected_distance = torch.cdist(
                projected_xyz,
                projected_xyz,
                p=2.0,
                compute_mode="donot_use_mm_for_euclid_dist",
            )
            projected_distance = symmetrize_zero_diagonal(projected_distance)
            projected_delta = symmetrize_zero_diagonal(
                (projected_distance - reactant_distance)
                / float(residual_target_scale_A)
            )

            selected_arc_left = path_arc[:, :-1].gather(
                1,
                selected_segment[:, None],
            ).squeeze(1)
            selected_arc_step = segment_arc.gather(
                1,
                selected_segment[:, None],
            ).squeeze(1)
            projected_arc = selected_arc_left + selected_fraction * selected_arc_step
            barrier_arc = path_arc.gather(1, barrier[:, None]).squeeze(1)
            arc_to_barrier = barrier_arc - projected_arc
            target_arc = projected_arc + arc_to_barrier.clamp(
                min=-float(tangent_step_A),
                max=float(tangent_step_A),
            )

            # Locate the target on the same ordered arc.  Minimizing the
            # clamped arc reconstruction error is robust to padded or gapped
            # frame masks and is deterministic at shared segment endpoints.
            target_fraction_bank = (
                (target_arc[:, None] - path_arc[:, :-1])
                / segment_arc.clamp_min(1.0e-8)
            ).clamp(0.0, 1.0)
            reconstructed_arc = (
                path_arc[:, :-1] + target_fraction_bank * segment_arc
            )
            target_arc_error = (reconstructed_arc - target_arc[:, None]).abs()
            target_arc_error = target_arc_error.masked_fill(
                ~segment_valid,
                torch.inf,
            )
            target_segment = target_arc_error.argmin(dim=1)
            target_fraction = target_fraction_bank.gather(
                1,
                target_segment[:, None],
            ).squeeze(1)
            target_left = ZymProModel._gather_corrector_path_frame(
                left,
                target_segment,
            )
            target_right = ZymProModel._gather_corrector_path_frame(
                right_aligned,
                target_segment,
            )
            target_xyz = target_left + target_fraction[:, None, None] * (
                target_right - target_left
            )
            target_distance = torch.cdist(
                target_xyz,
                target_xyz,
                p=2.0,
                compute_mode="donot_use_mm_for_euclid_dist",
            )
            target_distance = symmetrize_zero_diagonal(target_distance)

            # A projected point at the barrier is an exact fixed point.  Copy
            # the projected distance tensor rather than recomputing the same
            # endpoint through a neighbouring segment, so the tangent target
            # is bitwise zero rather than merely close to zero.
            at_peak = arc_to_barrier.abs() <= 1.0e-7
            target_distance = torch.where(
                at_peak[:, None, None],
                projected_distance,
                target_distance,
            )
            target_arc = torch.where(at_peak, projected_arc, target_arc)
            tangent_endpoint_delta = symmetrize_zero_diagonal(
                (target_distance - reactant_distance)
                / float(residual_target_scale_A)
            )

            # No arbitrary argmin fallback value may leak from unavailable
            # rows into labels or diagnostics.
            available_pair = projection_available[:, None, None]
            projected_delta = torch.where(
                available_pair,
                projected_delta,
                torch.zeros_like(projected_delta),
            )
            tangent_endpoint_delta = torch.where(
                available_pair,
                tangent_endpoint_delta,
                torch.zeros_like(tangent_endpoint_delta),
            )
            selected_segment = torch.where(
                projection_available,
                selected_segment,
                torch.zeros_like(selected_segment),
            )
            selected_fraction = torch.where(
                projection_available,
                selected_fraction,
                torch.zeros_like(selected_fraction),
            )
            projected_arc = torch.where(
                projection_available,
                projected_arc,
                torch.zeros_like(projected_arc),
            )
            target_arc = torch.where(
                projection_available,
                target_arc,
                torch.zeros_like(target_arc),
            )
            selected_error = torch.where(
                projection_available,
                selected_error,
                torch.zeros_like(selected_error),
            )
            return {
                "projected_delta": projected_delta,
                "tangent_endpoint_delta": tangent_endpoint_delta,
                "selected_segment": selected_segment,
                "selected_fraction": selected_fraction,
                # Coordinate values are now physical structural arc lengths in
                # Angstrom rather than fractional GSM frame indices.
                "projected_coordinate": projected_arc,
                "target_coordinate": target_arc,
                # Mean squared valid-pair distance error, already in A^2.
                "projection_error": selected_error,
                "projection_available": projection_available,
            }

    def _build_path_energy_profile_targets(
        self,
        *,
        path_delta: torch.Tensor,
        path_energy_eV: torch.Tensor,
        path_arc_A: torch.Tensor,
        frame_mask: torch.Tensor,
        barrier_index: torch.Tensor,
        selected_segment: torch.Tensor,
        selected_fraction: torch.Tensor,
        projection_available: torch.Tensor,
        pair_mask: torch.Tensor,
        tangent_target: torch.Tensor,
        sample_mask: torch.Tensor,
    ) -> dict[str, torch.Tensor]:
        """Create detached training-only reaction energy/profile labels.

        GSM energy is privileged supervision and is never consumed by the
        Corrector forward path.  MolecularGSM endpoint energies in this data
        include zero sentinels, so every quantitative energy label below is
        computed from internal frames only.  Structural progress and the
        canonical path tangent still use both halves of the full trajectory.
        """
        if path_delta.ndim != 4:
            raise ValueError("path_delta must have shape [B,K,N,N]")
        batch_size, frame_count = path_delta.shape[:2]
        if path_energy_eV.shape != (batch_size, frame_count):
            raise ValueError("path_energy_eV must match path_delta [B,K]")
        if path_arc_A.shape != (batch_size, frame_count):
            raise ValueError("path_arc_A must match path_delta [B,K]")

        device = path_delta.device
        # Privileged teacher labels remain fp32 even when the surrounding
        # denoiser forward runs under bf16 autocast.
        dtype = torch.float32
        scalar_zero = torch.zeros(
            (batch_size,),
            device=device,
            dtype=dtype,
        )
        progress = scalar_zero.clone()
        peak_distance = scalar_zero.clone()
        energy_gap = scalar_zero.clone()
        slope_target = torch.full(
            (batch_size,),
            1,
            device=device,
            dtype=torch.long,
        )
        sharpness = scalar_zero.clone()
        confidence = scalar_zero.clone()
        structural_mask = torch.zeros((batch_size,), device=device, dtype=torch.bool)
        energy_segment_mask = torch.zeros_like(structural_mask)
        energy_profile_mask = torch.zeros_like(structural_mask)
        sharpness_mask = torch.zeros_like(structural_mask)
        confidence_mask = torch.zeros_like(structural_mask)

        valid_pair = pair_mask.to(device=device, dtype=torch.bool)

        # K is at most nine in the verified cache.  A short per-sample loop is
        # clearer and safer than vectorizing variable endpoint/internal masks,
        # and all constructed tensors are detached below.
        energy_f32 = path_energy_eV.to(device=device, dtype=torch.float32)
        arc_f32 = path_arc_A.to(device=device, dtype=torch.float32)
        frame_valid = frame_mask.to(device=device, dtype=torch.bool)
        min_range = float(self.path_corrector_energy_min_range_eV)
        flat_fraction = float(self.path_corrector_energy_slope_flat_fraction)
        for row in range(batch_size):
            if not bool(sample_mask[row]) or not bool(projection_available[row]):
                continue
            valid_indices = torch.nonzero(frame_valid[row], as_tuple=False).flatten()
            if valid_indices.numel() < 2:
                continue
            first = int(valid_indices[0].item())
            last = int(valid_indices[-1].item())
            barrier = int(barrier_index[row].item())
            segment_index = int(selected_segment[row].item())
            fraction = selected_fraction[row].to(dtype=torch.float32).clamp(0.0, 1.0)
            if not (first <= segment_index < last):
                continue

            left_arc = arc_f32[row, segment_index]
            right_arc = arc_f32[row, segment_index + 1]
            query_arc = left_arc + fraction * (right_arc - left_arc)
            barrier_arc = arc_f32[row, barrier]
            if query_arc <= barrier_arc:
                denominator = barrier_arc - arc_f32[row, first]
            else:
                denominator = arc_f32[row, last] - barrier_arc
            if bool(torch.isfinite(denominator)) and float(denominator) > 1.0e-8:
                signed_global = (
                    (query_arc - barrier_arc) / denominator
                ).clamp(-1.0, 1.0)
                signed_local = (
                    selected_segment[row].to(dtype=torch.float32)
                    + fraction
                    - float(barrier)
                ).clamp(-1.0, 1.0)
                progress[row] = signed_local.to(dtype=dtype)
                peak_distance[row] = signed_global.abs().to(dtype=dtype)
                structural_mask[row] = True

            # Quantitative energy labels intentionally exclude both endpoints.
            internal = valid_indices[1:-1]
            if internal.numel() < 2 or not bool((internal == barrier).any()):
                continue
            internal_energy = energy_f32[row, internal]
            barrier_energy = energy_f32[row, barrier]
            energy_range = barrier_energy - internal_energy.min()
            if (
                not bool(torch.isfinite(energy_range))
                or float(energy_range) < min_range
                or float(barrier_energy) + 1.0e-6
                < float(internal_energy.max())
            ):
                continue
            energy_profile_mask[row] = True
            internal_set = {int(index.item()) for index in internal}

            if segment_index in internal_set and (segment_index + 1) in internal_set:
                left_energy = energy_f32[row, segment_index]
                right_energy = energy_f32[row, segment_index + 1]
                query_energy = left_energy + fraction * (right_energy - left_energy)
                gap = ((barrier_energy - query_energy) / energy_range).clamp(0.0, 1.0)
                energy_gap[row] = gap.to(dtype=dtype)
                delta_energy = right_energy - left_energy
                flat_threshold = max(1.0e-6, flat_fraction * float(energy_range))
                if float(delta_energy) > flat_threshold:
                    slope_target[row] = 2  # UP
                elif float(delta_energy) < -flat_threshold:
                    slope_target[row] = 0  # DOWN
                else:
                    slope_target[row] = 1  # FLAT
                energy_segment_mask[row] = True

            if (barrier - 1) in internal_set and (barrier + 1) in internal_set:
                left_drop = barrier_energy - energy_f32[row, barrier - 1]
                right_drop = barrier_energy - energy_f32[row, barrier + 1]
                peak_sharpness = (
                    torch.minimum(left_drop, right_drop) / energy_range
                ).clamp(0.0, 1.0)
                sharpness[row] = peak_sharpness.to(dtype=dtype)
                sharpness_mask[row] = True

            non_barrier = internal[internal != barrier]
            if non_barrier.numel() > 0:
                second_energy = energy_f32[row, non_barrier].max()
                uniqueness = (
                    (barrier_energy - second_energy) / energy_range
                ).clamp(0.0, 1.0)
                correct_segments = 0
                nonflat_segments = 0
                flat_threshold = max(1.0e-6, flat_fraction * float(energy_range))
                for segment in range(int(internal[0]), int(internal[-1])):
                    if segment not in internal_set or (segment + 1) not in internal_set:
                        continue
                    delta_energy = float(
                        energy_f32[row, segment + 1] - energy_f32[row, segment]
                    )
                    if abs(delta_energy) <= flat_threshold:
                        continue
                    nonflat_segments += 1
                    if (segment < barrier and delta_energy > 0.0) or (
                        segment >= barrier and delta_energy < 0.0
                    ):
                        correct_segments += 1
                consistency = (
                    float(correct_segments) / float(nonflat_segments)
                    if nonflat_segments > 0
                    else 0.0
                )
                confidence[row] = (
                    uniqueness * uniqueness.new_tensor(consistency)
                ).to(dtype=dtype)
                confidence_mask[row] = True

        # The v3 amplitude is the *actual* arc-limited teacher displacement,
        # measured once over valid unordered pairs.  Its canonical basis must
        # retain the Reactant->Product sign: before the peak the teacher moves
        # forward, while after the peak it moves backward, so removing the
        # toward-peak sign yields the same canonical orientation on both
        # sides.  At the peak the displacement and amplitude are exactly zero.
        upper_triangle = torch.triu(
            torch.ones(
                path_delta.shape[-2:],
                device=device,
                dtype=torch.bool,
            ),
            diagonal=1,
        ).unsqueeze(0)
        valid_unordered = valid_pair & upper_triangle
        unordered_weight = valid_unordered.to(dtype=torch.float32)
        unordered_count = unordered_weight.sum(dim=(1, 2)).clamp_min(1.0)
        tangent_f32 = symmetrize_zero_diagonal(tangent_target.float())
        tangent_amplitude_f32 = torch.sqrt(
            (
                tangent_f32.square() * unordered_weight
            ).sum(dim=(1, 2))
            / unordered_count
        )
        toward_peak_direction = -torch.sign(progress.float())
        basis_mask = (
            sample_mask.bool()
            & projection_available.bool()
            & structural_mask
            & (tangent_amplitude_f32 > 1.0e-8)
        )
        tangent_basis = (
            tangent_f32
            * toward_peak_direction[:, None, None]
            / tangent_amplitude_f32.clamp_min(1.0e-8)[:, None, None]
        )
        tangent_basis = tangent_basis * valid_pair.to(dtype=torch.float32)
        tangent_basis = torch.where(
            basis_mask[:, None, None],
            tangent_basis,
            torch.zeros_like(tangent_basis),
        ).to(dtype=dtype)
        tangent_amplitude = torch.where(
            structural_mask,
            tangent_amplitude_f32,
            torch.zeros_like(tangent_amplitude_f32),
        ).to(dtype=dtype)

        output = {
            "signed_progress_target": progress,
            "peak_distance_target": peak_distance,
            "energy_gap_target": energy_gap,
            "slope_target": slope_target,
            "peak_sharpness_target": sharpness,
            "profile_confidence_target": confidence,
            "structural_profile_mask": structural_mask,
            "energy_segment_mask": energy_segment_mask,
            "energy_profile_mask": energy_profile_mask,
            "peak_sharpness_mask": sharpness_mask,
            "profile_confidence_mask": confidence_mask,
            "tangent_basis_target": tangent_basis,
            "tangent_basis_mask": basis_mask,
            "tangent_amplitude_target": tangent_amplitude,
            "tangent_amplitude_mask": structural_mask,
        }
        return {name: value.detach() for name, value in output.items()}

    def _run_path_corrector(
        self,
        *,
        delta0_draft: torch.Tensor,
        reaction_latent: torch.Tensor | None,
        b_rr0: torch.Tensor,
        atom_mask: torch.Tensor,
        timestep: torch.Tensor,
    ) -> dict[str, torch.Tensor]:
        if self.path_corrector is None or self.path_corrector_time_gate is None:
            raise RuntimeError("path barrier corrector is disabled")
        if reaction_latent is None:
            raise ValueError("path barrier corrector requires static reaction_latent")
        # The correction is an end-to-end function of the live DDPM draft.
        # Teacher assignment below still treats a detached copy as a label,
        # but both geometry and Corrector auxiliary losses may update the DDPM
        # through this branch.
        core = self.path_corrector(
            delta0_draft=delta0_draft,
            reaction_latent=reaction_latent,
            b_rr0=b_rr0,
            atom_mask=atom_mask,
        )
        trust_radius = self.path_corrector_trust_radius_A / max(
            self.residual_target_scale_A,
            1.0e-8,
        )
        clamped = clamp_pair_correction_rms(
            core["correction_raw"],
            core["valid_pair_mask"],
            trust_radius,
        )
        gate = self.path_corrector_time_gate(timestep).to(
            device=delta0_draft.device,
            dtype=delta0_draft.dtype,
        )
        # Preserve the exact intermediates used by geometry.  Public forward
        # outputs acquire independent DDP sink nodes, which are unsuitable for
        # proving that geometry (rather than teacher losses) reaches the new
        # branch.
        self._path_corrector_raw_gradient_probe_tensor = core["correction_raw"]
        self._path_corrector_gate_gradient_probe_tensor = gate
        applied = symmetrize_zero_diagonal(
            gate[:, None, None] * clamped["correction"].to(
                dtype=delta0_draft.dtype
            )
        )
        corrected = symmetrize_zero_diagonal(delta0_draft + applied)
        residual_scale_A = float(self.residual_target_scale_A)
        raw_rms_A_per_sample = clamped["rms_before"] * residual_scale_A
        clamped_rms_A_per_sample = clamped["rms_after"] * residual_scale_A
        applied_rms_A_per_sample = (
            clamped["rms_after"] * gate.abs() * residual_scale_A
        )
        result = {
            "path_corrector_delta_draft": delta0_draft,
            "path_corrector_return_raw": core["return_raw"],
            "path_corrector_tangent_raw": core["tangent_raw"],
            "path_corrector_raw": core["correction_raw"],
            "path_corrector_clamped": clamped["correction"],
            "path_corrector_valid_pair_mask": core["valid_pair_mask"],
            "path_corrector_gate": gate,
            "path_corrector_gate_mean": gate.mean(),
            "path_corrector_gate_abs_mean": gate.abs().mean(),
            "path_corrector_gamma": self.path_corrector_time_gate.gamma_corrector,
            "path_corrector_raw_rms": clamped["rms_before"].mean(),
            "path_corrector_clamped_rms": clamped["rms_after"].mean(),
            "path_corrector_raw_rms_A": raw_rms_A_per_sample.mean(),
            "path_corrector_clamped_rms_A": (
                clamped_rms_A_per_sample.mean()
            ),
            "path_corrector_trust_scale_mean": clamped["scale"].mean(),
            "path_corrector_applied_rms_A": (
                applied_rms_A_per_sample.mean()
            ),
            "path_corrector_raw_rms_A_per_sample": raw_rms_A_per_sample,
            "path_corrector_clamped_rms_A_per_sample": (
                clamped_rms_A_per_sample
            ),
            "path_corrector_applied_rms_A_per_sample": (
                applied_rms_A_per_sample
            ),
            "path_corrector_trust_scale_per_sample": clamped["scale"],
            "path_corrector_nfe": delta0_draft.new_ones(()),
            "path_corrector_delta_corrected": corrected,
        }
        for name in (
            "signed_progress_pred",
            "peak_distance_pred",
            "energy_gap_pred",
            "slope_logits",
            "slope_probability",
            "peak_sharpness_pred",
            "profile_confidence_pred",
            "tangent_amplitude_pred",
            "tangent_basis_raw",
            "tangent_basis_unit",
            "energy_profile_gamma",
            "energy_profile_signal",
            "energy_profile_scale",
            "energy_blend_weight",
            "tangent_direction",
            "tangent_magnitude",
            "tangent_profile_scale",
            "tangent_step",
        ):
            if name in core:
                result[f"path_corrector_{name}"] = core[name]
        return result

    def _build_path_corrector_training_supervision(
        self,
        batch: dict[str, torch.Tensor],
        *,
        main_corrector: dict[str, torch.Tensor],
        reaction_latent: torch.Tensor,
        memory: dict[str, torch.Tensor],
    ) -> dict[str, torch.Tensor]:
        required = (
            "corrector_path_xyz_A",
            "corrector_path_delta",
            "corrector_path_arc_A",
            "corrector_path_frame_mask",
            "corrector_path_barrier_index",
            "corrector_path_supervision_mask",
        )
        if self.path_corrector_energy_profile_supervision:
            required = required + (
                "corrector_path_energy_eV",
            )
        missing = [name for name in required if name not in batch]
        if missing:
            raise KeyError(
                "path corrector training requires verified path cache tensors: "
                f"missing={missing}"
            )
        assert self.path_corrector is not None
        path_delta = batch["corrector_path_delta"].to(
            device=main_corrector["path_corrector_delta_draft"].device,
            dtype=main_corrector["path_corrector_delta_draft"].dtype,
        )
        path_xyz_A = batch["corrector_path_xyz_A"].to(
            device=path_delta.device,
            dtype=torch.float32,
        )
        frame_mask = batch["corrector_path_frame_mask"].to(
            device=path_delta.device,
            dtype=torch.bool,
        )
        path_energy_eV = batch.get("corrector_path_energy_eV")
        path_arc_A = batch.get("corrector_path_arc_A")
        assert path_arc_A is not None
        path_arc_A = path_arc_A.to(
            device=path_delta.device,
            dtype=torch.float32,
        )
        if self.path_corrector_energy_profile_supervision:
            assert path_energy_eV is not None
            path_energy_eV = path_energy_eV.to(
                device=path_delta.device,
                dtype=torch.float32,
            )
        sample_mask = batch["corrector_path_supervision_mask"].to(
            device=path_delta.device,
            dtype=torch.bool,
        )
        barrier_index = batch["corrector_path_barrier_index"].to(
            device=path_delta.device,
            dtype=torch.long,
        ).clamp(0, path_delta.shape[1] - 1)
        atom_mask = memory["R_atom_mask"].to(device=path_delta.device).bool()
        pair_mask = main_corrector["path_corrector_valid_pair_mask"].to(
            device=path_delta.device,
            dtype=torch.bool,
        )
        sample_mask = sample_mask & frame_mask.any(dim=1)

        draft_query = main_corrector["path_corrector_delta_draft"].detach()
        reactant_distance_A = batch["D_R"].to(
            device=path_delta.device,
            dtype=torch.float32,
        ) * float(self.distance_scale_A)
        on_policy_projection = self._project_corrector_path_polyline(
            path_xyz_A=path_xyz_A,
            draft_query=draft_query,
            reactant_distance_A=reactant_distance_A,
            path_arc_A=path_arc_A,
            frame_mask=frame_mask,
            atom_mask=atom_mask,
            pair_mask=pair_mask,
            barrier_index=barrier_index,
            residual_target_scale_A=float(self.residual_target_scale_A),
        )
        sample_mask = sample_mask & on_policy_projection["projection_available"]
        supervised_pair_mask = pair_mask & sample_mask[:, None, None]
        on_policy_return_target = symmetrize_zero_diagonal(
            on_policy_projection["projected_delta"] - draft_query
        )
        on_policy_tangent_target = symmetrize_zero_diagonal(
            on_policy_projection["tangent_endpoint_delta"]
            - on_policy_projection["projected_delta"]
        )

        sampling_weight = frame_mask.to(dtype=torch.float32)
        sampling_weight = torch.where(
            sample_mask[:, None],
            sampling_weight,
            torch.nn.functional.one_hot(
                torch.zeros_like(barrier_index),
                num_classes=path_delta.shape[1],
            ).to(dtype=sampling_weight.dtype),
        )
        sampled_index = torch.multinomial(
            sampling_weight.clamp_min(0.0),
            num_samples=1,
        ).squeeze(1)
        # Synthetic off-path queries are part of the detached coordinate
        # teacher too.  Keep their coordinate noise and EDM construction in
        # explicit fp32 even when the surrounding model forward is autocast.
        with torch.no_grad(), torch.autocast(
            device_type=path_xyz_A.device.type,
            enabled=False,
        ):
            sampled_xyz_A = self._gather_corrector_path_frame(
                path_xyz_A,
                sampled_index,
            ).float()
            coordinate_noise = torch.randn_like(sampled_xyz_A) * float(
                self.path_corrector_query_noise_A
            )
            coordinate_noise = coordinate_noise * atom_mask.unsqueeze(-1).to(
                dtype=coordinate_noise.dtype
            )
            noisy_xyz_A = sampled_xyz_A + coordinate_noise
            query_distance_A = torch.cdist(
                noisy_xyz_A,
                noisy_xyz_A,
                p=2.0,
                compute_mode="donot_use_mm_for_euclid_dist",
            )
            synthetic_query_f32 = symmetrize_zero_diagonal(
                (query_distance_A - reactant_distance_A)
                / float(self.residual_target_scale_A)
            )
        synthetic_query = synthetic_query_f32.to(dtype=path_delta.dtype)
        synthetic_projection = self._project_corrector_path_polyline(
            path_xyz_A=path_xyz_A,
            draft_query=synthetic_query,
            reactant_distance_A=reactant_distance_A,
            path_arc_A=path_arc_A,
            frame_mask=frame_mask,
            atom_mask=atom_mask,
            pair_mask=pair_mask,
            barrier_index=barrier_index,
            residual_target_scale_A=float(self.residual_target_scale_A),
        )
        synthetic_return_target = symmetrize_zero_diagonal(
            synthetic_projection["projected_delta"] - synthetic_query
        )
        synthetic_tangent_target = symmetrize_zero_diagonal(
            synthetic_projection["tangent_endpoint_delta"]
            - synthetic_projection["projected_delta"]
        )
        synthetic_prediction = self.path_corrector(
            delta0_draft=synthetic_query,
            reaction_latent=reaction_latent,
            b_rr0=memory["B_RR0"],
            atom_mask=atom_mask,
        )

        barrier_delta = self._gather_corrector_path_frame(
            path_delta,
            barrier_index,
        )
        fixed_prediction = self.path_corrector(
            delta0_draft=barrier_delta,
            reaction_latent=reaction_latent,
            b_rr0=memory["B_RR0"],
            atom_mask=atom_mask,
        )
        profile_supervision: dict[str, torch.Tensor] = {}
        if self.path_corrector_energy_profile_supervision:
            assert path_energy_eV is not None and path_arc_A is not None
            on_policy_profile = self._build_path_energy_profile_targets(
                path_delta=path_delta,
                path_energy_eV=path_energy_eV,
                path_arc_A=path_arc_A,
                frame_mask=frame_mask,
                barrier_index=barrier_index,
                selected_segment=on_policy_projection["selected_segment"],
                selected_fraction=on_policy_projection["selected_fraction"],
                projection_available=on_policy_projection[
                    "projection_available"
                ],
                pair_mask=pair_mask,
                tangent_target=on_policy_tangent_target,
                sample_mask=sample_mask,
            )
            synthetic_profile = self._build_path_energy_profile_targets(
                path_delta=path_delta,
                path_energy_eV=path_energy_eV,
                path_arc_A=path_arc_A,
                frame_mask=frame_mask,
                barrier_index=barrier_index,
                selected_segment=synthetic_projection["selected_segment"],
                selected_fraction=synthetic_projection["selected_fraction"],
                projection_available=synthetic_projection[
                    "projection_available"
                ],
                pair_mask=pair_mask,
                tangent_target=synthetic_tangent_target,
                sample_mask=sample_mask,
            )
            for name in (
                "signed_progress_pred",
                "peak_distance_pred",
                "energy_gap_pred",
                "slope_logits",
                "slope_probability",
                "peak_sharpness_pred",
                "profile_confidence_pred",
                "tangent_amplitude_pred",
                "tangent_basis_raw",
                "tangent_basis_unit",
            ):
                main_name = f"path_corrector_{name}"
                if main_name not in main_corrector:
                    raise RuntimeError(
                        "energy-profile Corrector did not return required "
                        f"prediction {main_name!r}"
                    )
                if name not in synthetic_prediction or name not in fixed_prediction:
                    raise RuntimeError(
                        "energy-profile auxiliary Corrector calls did not return "
                        f"required prediction {name!r}"
                    )
                profile_supervision[f"path_corrector_on_policy_{name}"] = (
                    main_corrector[main_name]
                )
                profile_supervision[f"path_corrector_synthetic_{name}"] = (
                    synthetic_prediction[name]
                )
                profile_supervision[f"path_corrector_fixed_{name}"] = (
                    fixed_prediction[name]
                )
            for name, value in on_policy_profile.items():
                profile_supervision[f"path_corrector_on_policy_{name}"] = value
            for name, value in synthetic_profile.items():
                profile_supervision[f"path_corrector_synthetic_{name}"] = value
            fixed_structural_mask = sample_mask & frame_mask.gather(
                1,
                barrier_index[:, None],
            ).squeeze(1)
            fixed_energy_mask = (
                on_policy_profile["energy_profile_mask"] & fixed_structural_mask
            )
            profile_supervision.update(
                {
                    "path_corrector_fixed_signed_progress_target": torch.zeros(
                        path_delta.shape[0],
                        device=path_delta.device,
                        dtype=torch.float32,
                    ),
                    "path_corrector_fixed_peak_distance_target": torch.zeros(
                        path_delta.shape[0],
                        device=path_delta.device,
                        dtype=torch.float32,
                    ),
                    "path_corrector_fixed_energy_gap_target": torch.zeros(
                        path_delta.shape[0],
                        device=path_delta.device,
                        dtype=torch.float32,
                    ),
                    "path_corrector_fixed_tangent_amplitude_target": torch.zeros(
                        path_delta.shape[0],
                        device=path_delta.device,
                        dtype=torch.float32,
                    ),
                    "path_corrector_fixed_tangent_amplitude_mask": fixed_structural_mask.detach(),
                    "path_corrector_fixed_structural_profile_mask": fixed_structural_mask.detach(),
                    "path_corrector_fixed_energy_profile_mask": fixed_energy_mask.detach(),
                }
            )
        nearest_rms_A = torch.sqrt(
            on_policy_projection["projection_error"].clamp_min(0.0)
        )
        nearest_rms_A = torch.where(
            sample_mask,
            nearest_rms_A,
            torch.zeros_like(nearest_rms_A),
        )
        return {
            "path_corrector_supervised_pair_mask": supervised_pair_mask,
            "path_corrector_sample_mask": sample_mask,
            "path_corrector_nearest_segment": on_policy_projection[
                "selected_segment"
            ],
            "path_corrector_projection_fraction": on_policy_projection[
                "selected_fraction"
            ],
            "path_corrector_projected_coordinate": on_policy_projection[
                "projected_coordinate"
            ],
            "path_corrector_tangent_target_coordinate": on_policy_projection[
                "target_coordinate"
            ],
            "path_corrector_sampled_index": sampled_index,
            "path_corrector_barrier_index": barrier_index,
            "path_corrector_on_policy_return_target": on_policy_return_target,
            "path_corrector_on_policy_tangent_target": on_policy_tangent_target,
            "path_corrector_synthetic_return_raw": synthetic_prediction[
                "return_raw"
            ],
            "path_corrector_synthetic_tangent_raw": synthetic_prediction[
                "tangent_raw"
            ],
            "path_corrector_synthetic_return_target": synthetic_return_target,
            "path_corrector_synthetic_tangent_target": synthetic_tangent_target,
            "path_corrector_fixed_return_raw": fixed_prediction["return_raw"],
            "path_corrector_fixed_tangent_raw": fixed_prediction["tangent_raw"],
            "path_corrector_nearest_path_rms_A": nearest_rms_A.sum()
            / sample_mask.to(dtype=nearest_rms_A.dtype).sum().clamp_min(1.0),
            "path_corrector_supervision_fraction": sample_mask.to(
                dtype=path_delta.dtype
            ).mean(),
            # These are the three raw-vector teacher calls used only while
            # training (on-policy, synthetic off-path, and TS fixed-point).
            # Do not label them NFE: inference NFE is tracked separately by
            # ``path_corrector_nfe`` in the denoising/sampling path.
            "path_corrector_supervised_forward_count": path_delta.new_tensor(3.0),
            **profile_supervision,
        }

    def denoise_ts_state(
        self,
        batch: dict[str, torch.Tensor],
        *,
        memory: dict[str, torch.Tensor],
        t_t: torch.Tensor,
        t: torch.Tensor,
        self_condition: torch.Tensor | None = None,
        reaction_mode_state: torch.Tensor | None = None,
        reaction_mode_self_condition: torch.Tensor | None = None,
        bond_probability: torch.Tensor | None = None,
        reaction_latent: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        reaction_mode_kwargs: dict[str, torch.Tensor] = {}
        out = self.ts(
            t_t=t_t,
            r0=memory["R0"],
            e_cond=memory["E_cond"],
            b_rr0=memory["B_RR0"],
            b_re0=memory["B_RE0"],
            atom_mask=memory["R_atom_mask"],
            e_mask=memory["E_pocket_mask"],
            timestep=t,
            self_condition=self_condition,
            b_ee0=memory.get("B_EE0"),
            bond_probability=bond_probability,
            reaction_latent=reaction_latent,
            **reaction_mode_kwargs,
        )
        delta_hat0 = symmetrize_zero_diagonal(out["eps_hat_T"])
        if self.use_path_barrier_corrector:
            corrector = self._run_path_corrector(
                delta0_draft=delta_hat0,
                reaction_latent=reaction_latent,
                b_rr0=memory["B_RR0"],
                atom_mask=memory["R_atom_mask"],
                timestep=t,
            )
            delta_hat0 = corrector["path_corrector_delta_corrected"]
            out.update(corrector)
        alpha_bar = self.scheduler.alpha_bar(t).to(dtype=t_t.dtype).clamp(0.0, 1.0)
        view = (t_t.shape[0],) + (1,) * (t_t.ndim - 1)
        denom = (1.0 - alpha_bar).sqrt().view(view).clamp_min(1.0e-4)
        eps_hat = (t_t - alpha_bar.sqrt().view(view) * delta_hat0) / denom
        eps_hat = symmetrize_zero_diagonal(eps_hat)
        t_hat0 = symmetrize_zero_diagonal(batch["D_R"] + self.residual_scale_norm * delta_hat0)
        out["delta_hat_0"] = delta_hat0
        out["diffusion_x0_hat"] = delta_hat0
        out["eps_hat_T"] = eps_hat
        out["T_hat_0"] = t_hat0
        return out

    @staticmethod
    def _reactant_only_ts_encoder_batch(batch: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
        out = dict(batch)
        for key in ("E_res_rep", "E_pair_rep", "E_pocket_mask", "E_coords", "D_RE", "has_enzyme"):
            value = out.get(key)
            if torch.is_tensor(value):
                out[key] = torch.zeros_like(value)
        return out

    def forward(
        self, batch, t=None, noise=None, *, task="ts",
        product_ts_guide_source="predicted", product_ts_guide_mode=None,
        product_ts_guide_oracle_prob=0.0,
    ):
        if task == "ts":
            return self.forward_ts(batch, t=t, noise=noise)
        if task == "product_smiles":
            return self.forward_product_smiles(
                batch, t=t, ts_guide_source=product_ts_guide_source,
                ts_guide_mode=product_ts_guide_mode,
                ts_guide_oracle_prob=product_ts_guide_oracle_prob,
            )
        raise ValueError(f"unsupported task: {task}")


    def _predict_ts_guidance_once(
        self,
        batch: dict[str, torch.Tensor],
        memory: dict[str, torch.Tensor],
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        guide_t = (0)
        t0 = torch.full((batch["D_R"].shape[0],), guide_t, device=batch["D_R"].device, dtype=torch.long)
        ts_state = torch.zeros_like(batch["D_R"])
        bond_probability = None
        reaction_latent = None
        if self.use_static_reaction_latent:
            if "R_bond_type_matrix" not in batch:
                raise KeyError(
                    "static-reaction TS guidance requires reactant bond features"
                )
            reaction_prediction = self.predict_static_reaction(
                memory=memory,
                reactant_bonds=batch["R_bond_type_matrix"],
            )
            reaction_latent = reaction_prediction["reaction_latent"]
        grad_enabled = bool(torch.is_grad_enabled() and not self.product_ts_guide_detach)
        with torch.set_grad_enabled(grad_enabled):
            if (
                self.product_ts_guide_activation_checkpoint
                and self.training


                and not False
                and not self.use_static_reaction_latent
            ):
                def _ts_fn(
                    t_t_in: torch.Tensor,
                    r0_in: torch.Tensor,
                    e_cond_in: torch.Tensor,
                    b_rr0_in: torch.Tensor,
                    b_re0_in: torch.Tensor,
                ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
                    ts_out = self.ts(
                        t_t=t_t_in,
                        r0=r0_in,
                        e_cond=e_cond_in,
                        b_rr0=b_rr0_in,
                        b_re0=b_re0_in,
                        atom_mask=memory["R_atom_mask"],
                        e_mask=memory["E_pocket_mask"],
                        timestep=t0,
                        self_condition=None,
                        bond_probability=bond_probability,
                        reaction_latent=reaction_latent,
                    )
                    return ts_out["H_T"], ts_out["R_TS_final"], ts_out["eps_hat_T"]

                h_t, r_final, eps_raw = activation_checkpoint(
                    _ts_fn,
                    ts_state,
                    memory["R0"],
                    memory["E_cond"],
                    memory["B_RR0"],
                    memory["B_RE0"],
                    use_reentrant=True,
                )
                out = {"H_T": h_t, "R_TS_final": r_final, "eps_hat_T": eps_raw}
                delta_hat0 = symmetrize_zero_diagonal(out["eps_hat_T"])
                alpha_bar = self.scheduler.alpha_bar(t0).to(dtype=ts_state.dtype).clamp(0.0, 1.0)
                view = (ts_state.shape[0],) + (1,) * (ts_state.ndim - 1)
                denom = (1.0 - alpha_bar).sqrt().view(view).clamp_min(1.0e-4)
                eps_hat = (ts_state - alpha_bar.sqrt().view(view) * delta_hat0) / denom
                out["delta_hat_0"] = delta_hat0
                out["diffusion_x0_hat"] = delta_hat0
                out["eps_hat_T"] = symmetrize_zero_diagonal(eps_hat)
                out["T_hat_0"] = symmetrize_zero_diagonal(batch["D_R"] + self.residual_scale_norm * delta_hat0)
            else:
                out = self.denoise_ts_state(
                    batch,
                    memory=memory,
                    t_t=ts_state,
                    t=t0,
                    self_condition=None,
                    bond_probability=bond_probability,
                    reaction_latent=reaction_latent,
                    **(
                        ({})
                    ),
                )
        d_hat_ts = out["T_hat_0"]
        hidden = out.get("H_T", None)
        if self.product_ts_guide_detach:
            d_hat_ts = d_hat_ts.detach()
            hidden = hidden.detach() if hidden is not None else None
        return d_hat_ts, hidden

    def product_ts_guidance_distance(
        self,
        batch: dict[str, torch.Tensor],
        memory: dict[str, torch.Tensor],
        *,
        source: str = "predicted",
        oracle_prob: float = 0.0,
        ts_distance: torch.Tensor | None = None,
        ts_pair_hidden: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        source_name = str(source or "predicted").lower()
        hidden = ts_pair_hidden
        allowed = product_ts_guide_allowed_vector(batch, device=batch["D_R"].device)
        if (
            source_name in {"cache", "cached", "precomputed"}
            and "D_TS_GUIDE" not in batch
            and allowed is not None
            and not bool(allowed.any().item())
        ):
            return batch["D_R"].to(device=batch["D_R"].device, dtype=batch["D_R"].dtype), hidden
        if ts_distance is not None:
            d_hat_ts = ts_distance.to(device=batch["D_R"].device, dtype=batch["D_R"].dtype)
            if self.product_ts_guide_detach:
                d_hat_ts = d_hat_ts.detach()
        elif source_name in {"cache", "cached", "precomputed"}:
            if "D_TS_GUIDE" not in batch:
                raise KeyError("cached Product TS guidance requires batch['D_TS_GUIDE']")
            d_hat_ts = batch["D_TS_GUIDE"].to(device=batch["D_R"].device, dtype=batch["D_R"].dtype)
            if self.product_ts_guide_detach:
                d_hat_ts = d_hat_ts.detach()
        elif source_name in {"oracle", "target", "ground_truth"}:
            if "D_TS" not in batch:
                raise KeyError("oracle Product TS guidance requires batch['D_TS']")
            d_hat_ts = batch["D_TS"]
            if self.product_ts_guide_detach:
                d_hat_ts = d_hat_ts.detach()
        elif source_name == "mixed":
            predicted, hidden = self._predict_ts_guidance_once(batch, memory)
            if "D_TS" not in batch:
                d_hat_ts = predicted
            else:
                use_oracle = torch.rand((predicted.shape[0],), device=predicted.device) < float(oracle_prob)
                view = (predicted.shape[0],) + (1,) * (predicted.ndim - 1)
                oracle = batch["D_TS"].to(device=predicted.device, dtype=predicted.dtype)
                if self.product_ts_guide_detach:
                    oracle = oracle.detach()
                d_hat_ts = torch.where(use_oracle.view(view), oracle, predicted)
        elif source_name in {"predicted", "predicted_one_step"}:
            d_hat_ts, hidden = self._predict_ts_guidance_once(batch, memory)
        else:
            raise ValueError(f"unsupported product.ts_guide_source: {source}")
        d_hat_ts = symmetrize_zero_diagonal(d_hat_ts)
        if self.product_ts_guide_detach:
            d_hat_ts = d_hat_ts.detach()
            hidden = hidden.detach() if hidden is not None else None
        return d_hat_ts, hidden

    def product_ts_guidance_pair_bias(
        self,
        batch: dict[str, torch.Tensor],
        memory: dict[str, torch.Tensor],
        *,
        source: str = "predicted",
        mode: str | None = None,
        oracle_prob: float = 0.0,
        ts_distance: torch.Tensor | None = None,
        ts_pair_hidden: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor | None, torch.Tensor | None]:
        guide_mode = str(mode or self.product_ts_guide_mode or "none").lower()
        if guide_mode == "none":
            return None, None
        if self.product_ts_distance_rbf is None or self.product_ts_distance_proj is None:
            raise RuntimeError("Product TS guidance modules are disabled")
        d_hat_ts, hidden = self.product_ts_guidance_distance(
            batch,
            memory,
            source=source,
            oracle_prob=oracle_prob,
            ts_distance=ts_distance,
            ts_pair_hidden=ts_pair_hidden,
        )
        allowed = product_ts_guide_allowed_vector(batch, device=batch["D_R"].device)
        if allowed is not None and not bool(allowed.any().item()):
            zero_bias = memory["B_RR0"].new_zeros(memory["B_RR0"].shape)
            return zero_bias, d_hat_ts
        d_ts_a = d_hat_ts.to(dtype=memory["B_RR0"].dtype) * self.distance_scale_A
        bias = self.product_ts_distance_proj(self.product_ts_distance_rbf(d_ts_a))
        if self.product_ts_delta_rbf is not None and self.product_ts_delta_proj is not None:
            d_r_a = batch["D_R"].to(device=d_hat_ts.device, dtype=memory["B_RR0"].dtype) * self.distance_scale_A
            delta_a = d_ts_a - d_r_a
            if self.product_ts_delta_abs:
                delta_a = delta_a.abs()
            bias = bias + self.product_ts_delta_proj(self.product_ts_delta_rbf(symmetrize_zero_diagonal(delta_a)))
        if guide_mode == "static_pair_bias_plus_hidden" and self.product_ts_hidden_proj is not None and hidden is not None:
            hidden_for_bias = hidden.to(dtype=bias.dtype)
            if self.product_ts_guide_detach:
                hidden_for_bias = hidden_for_bias.detach()
            bias = bias + self.product_ts_hidden_proj(hidden_for_bias)
        bias = bias * float(self.product_ts_guide_bias_scale)
        return symmetrize_zero_diagonal(bias), d_hat_ts

    def product_smiles_token_ts_pair_attn_bias(
        self,
        batch: dict[str, torch.Tensor],
        memory: dict[str, torch.Tensor],
        *,
        source_valid_mask: torch.Tensor,
        source_token_atom_mask: torch.Tensor,
        source: str = "predicted",
        mode: str | None = None,
        oracle_prob: float = 0.0,
        ts_distance: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor | None, torch.Tensor | None, dict[str, torch.Tensor]]:
        guide_mode = str(mode or self.product_ts_guide_mode or "none").lower()
        if guide_mode == "none" or not self.use_product_smiles_token_ts_pair_bias:
            return None, None, {}
        if (
            self.product_token_ts_distance_rbf is None
            or self.product_token_ts_distance_proj is None
            or self.product_smiles_token_encoder is None
        ):
            raise RuntimeError("Product SMILES token TS pair-bias modules are disabled")
        d_hat_ts, _hidden = self.product_ts_guidance_distance(
            batch,
            memory,
            source=source,
            oracle_prob=oracle_prob,
            ts_distance=ts_distance,
        )
        d_ts_a = d_hat_ts.to(device=memory["R0"].device, dtype=memory["R0"].dtype) * self.distance_scale_A
        token_rbf, valid_pair = ProductSMILESTokenPairEncoder.pool_pair_feature(
            self.product_token_ts_distance_rbf(d_ts_a),
            memory["R_atom_mask"],
            source_token_atom_mask.to(device=memory["R0"].device),
            source_valid_mask.to(device=memory["R0"].device),
        )
        bias = self.product_token_ts_distance_proj(token_rbf, valid_pair)
        if self.product_token_ts_delta_rbf is not None and self.product_token_ts_delta_proj is not None:
            d_r_a = batch["D_R"].to(device=d_hat_ts.device, dtype=memory["R0"].dtype) * self.distance_scale_A
            delta_a = d_ts_a - d_r_a
            if self.product_ts_delta_abs:
                delta_a = delta_a.abs()
            token_delta_rbf, delta_valid_pair = ProductSMILESTokenPairEncoder.pool_pair_feature(
                self.product_token_ts_delta_rbf(symmetrize_zero_diagonal(delta_a)),
                memory["R_atom_mask"],
                source_token_atom_mask.to(device=memory["R0"].device),
                source_valid_mask.to(device=memory["R0"].device),
            )
            bias = bias + self.product_token_ts_delta_proj(token_delta_rbf, delta_valid_pair)
            valid_pair = valid_pair & delta_valid_pair
        allowed = product_ts_guide_allowed_vector(batch, device=bias.device)
        if allowed is not None:
            view = (int(allowed.numel()),) + (1,) * (bias.ndim - 1)
            bias = bias * allowed.view(view).to(device=bias.device, dtype=bias.dtype)
            dist_view = (int(allowed.numel()),) + (1,) * (d_hat_ts.ndim - 1)
            fallback = batch["D_R"].to(device=d_hat_ts.device, dtype=d_hat_ts.dtype)
            d_hat_ts = torch.where(allowed.to(device=d_hat_ts.device).view(dist_view), d_hat_ts, fallback)
        valid_pair_f = valid_pair.to(device=bias.device)
        denom = valid_pair_f.float().sum().clamp_min(1.0)
        pair_abs = bias.detach().float().abs().mean(dim=1)
        stats = {
            "token_ts_bias_abs_mean": (pair_abs.masked_select(valid_pair_f).sum() / denom).to(
                device=bias.device,
                dtype=bias.dtype,
            ),
            "token_ts_bias_gate": self.product_token_ts_distance_proj.gate_value(
                device=bias.device,
                dtype=bias.dtype,
            ),
            "token_ts_valid_pair_fraction": valid_pair_f.float().mean().to(device=bias.device, dtype=bias.dtype),
        }
        return bias, d_hat_ts, stats

    def product_smiles_token_enzyme_pair_attn_bias(
        self,
        memory: dict[str, torch.Tensor],
        *,
        source_valid_mask: torch.Tensor,
        source_token_atom_mask: torch.Tensor,
    ) -> tuple[torch.Tensor | None, dict[str, torch.Tensor]]:
        if (
            not self.use_product_smiles_token_enzyme_tokens
            or not self.use_product_smiles_token_enzyme_pair_bias
        ):
            return None, {}
        if self.product_token_enzyme_pair_proj is None:
            raise RuntimeError("Product SMILES token-enzyme pair-bias module is disabled")
        token_residue_feature, valid_pair = ProductSMILESTokenPairEncoder.pool_atom_enzyme_pair_feature(
            memory["B_RE0"].to(device=memory["R0"].device, dtype=memory["R0"].dtype),
            memory["R_atom_mask"],
            memory["E_pocket_mask"],
            source_token_atom_mask.to(device=memory["R0"].device),
            source_valid_mask.to(device=memory["R0"].device),
        )
        bias = self.product_token_enzyme_pair_proj(token_residue_feature, valid_pair)
        valid_pair_f = valid_pair.to(device=bias.device)
        denom = valid_pair_f.float().sum().clamp_min(1.0)
        pair_abs = bias.detach().float().abs().mean(dim=1)
        stats = {
            "token_enzyme_bias_abs_mean": (pair_abs.masked_select(valid_pair_f).sum() / denom).to(
                device=bias.device,
                dtype=bias.dtype,
            ),
            "token_enzyme_bias_gate": self.product_token_enzyme_pair_proj.gate_value(
                device=bias.device,
                dtype=bias.dtype,
            ),
            "token_enzyme_valid_pair_fraction": valid_pair_f.float().mean().to(
                device=bias.device,
                dtype=bias.dtype,
            ),
        }
        return bias, stats

    def product_smiles_token_enzyme_ee_attn_bias(
        self,
        memory: dict[str, torch.Tensor],
    ) -> tuple[torch.Tensor | None, dict[str, torch.Tensor]]:
        if not self.use_product_smiles_token_enzyme_tokens or not self.use_product_smiles_token_ee_pair_bias:
            return None, {}
        if self.product_token_enzyme_ee_pair_proj is None:
            raise RuntimeError("Product SMILES token enzyme-enzyme pair-bias module is disabled")
        if "B_EE0" not in memory:
            raise KeyError("Product SMILES token enzyme-enzyme pair-bias requires memory['B_EE0']")
        e_mask = memory["E_pocket_mask"].to(device=memory["R0"].device).bool()
        valid_pair = e_mask[:, :, None] & e_mask[:, None, :]
        ee_feature = memory["B_EE0"].to(device=memory["R0"].device, dtype=memory["R0"].dtype)
        ee_feature = ee_feature * valid_pair.unsqueeze(-1).to(dtype=ee_feature.dtype)
        bias = self.product_token_enzyme_ee_pair_proj(ee_feature, valid_pair)
        valid_pair_f = valid_pair.to(device=bias.device)
        denom = valid_pair_f.float().sum().clamp_min(1.0)
        pair_abs = bias.detach().float().abs().mean(dim=1)
        stats = {
            "token_enzyme_ee_bias_abs_mean": (pair_abs.masked_select(valid_pair_f).sum() / denom).to(
                device=bias.device,
                dtype=bias.dtype,
            ),
            "token_enzyme_ee_bias_gate": self.product_token_enzyme_ee_pair_proj.gate_value(
                device=bias.device,
                dtype=bias.dtype,
            ),
            "token_enzyme_ee_valid_pair_fraction": valid_pair_f.float().mean().to(
                device=bias.device,
                dtype=bias.dtype,
            ),
        }
        return bias, stats

    def forward_product_encoder_memory(
        self,
        batch: dict[str, torch.Tensor],
        *,
        t: torch.Tensor | None = None,
        ts_pair_bias: torch.Tensor | None = None,
        ts_guide_distance: torch.Tensor | None = None,
        ts_guide_source: str = "predicted",
        ts_guide_mode: str | None = None,
        ts_guide_oracle_prob: float = 0.0,
    ) -> dict[str, torch.Tensor]:
        feature_batch = self.reactant_feature_batch(batch)
        memory = self.memory(feature_batch)
        encoder = (self.ts)
        timestep = (
            t.to(device=batch["D_R"].device, dtype=torch.long)
            if t is not None
            else torch.zeros((batch["D_R"].shape[0],), device=batch["D_R"].device, dtype=torch.long)
        )
        r0 = memory["R0"]
        b_rr0 = memory["B_RR0"]
        used_ts_guidance = torch.zeros((), device=batch["D_R"].device, dtype=batch["D_R"].dtype)
        d_hat_ts = ts_guide_distance
        if ts_pair_bias is None and str(ts_guide_mode or self.product_ts_guide_mode or "none").lower() != "none":
            ts_pair_bias, d_hat_ts = self.product_ts_guidance_pair_bias(
                batch,
                memory,
                source=ts_guide_source,
                mode=ts_guide_mode,
                oracle_prob=ts_guide_oracle_prob,
                ts_distance=ts_guide_distance,
            )
        if ts_pair_bias is not None:
            ts_pair_bias, d_hat_ts, used_ts_guidance = mask_product_ts_guidance_by_source(batch, ts_pair_bias, d_hat_ts)
            b_rr0 = symmetrize_pair(b_rr0 + ts_pair_bias.to(device=b_rr0.device, dtype=b_rr0.dtype))
            used_ts_guidance = used_ts_guidance.to(device=batch["D_R"].device, dtype=batch["D_R"].dtype)
        enc_out = encoder(
            t_t=batch["D_R"],
            r0=r0,
            e_cond=memory["E_cond"],
            b_rr0=b_rr0,
            b_re0=memory["B_RE0"],
            atom_mask=memory["R_atom_mask"],
            e_mask=memory["E_pocket_mask"],
            timestep=timestep,
            self_condition=None,
        )
        out: dict[str, torch.Tensor] = {
            **memory,
            **enc_out,
            "B_RR_product": b_rr0,
            "product_t": timestep,
            "product_ts_guidance_used": used_ts_guidance,
        }
        if d_hat_ts is not None:
            out["product_ts_guidance_distance"] = d_hat_ts
        return out

    def forward_product_smiles_decode_memory(
        self,
        batch: dict[str, torch.Tensor],
        *,
        t: torch.Tensor | None = None,
        ts_pair_bias: torch.Tensor | None = None,
        ts_guide_distance: torch.Tensor | None = None,
        ts_guide_source: str = "predicted",
        ts_guide_mode: str | None = None,
        ts_guide_oracle_prob: float = 0.0,
    ) -> dict[str, torch.Tensor]:
        if self.product_smiles_decoder is None:
            raise RuntimeError("set model.use_product_smiles_decoder=true for Product SMILES decoder")
        if self.product_smiles_token_encoder is None:
            out = self.forward_product_encoder_memory(
                batch,
                t=t,
                ts_pair_bias=ts_pair_bias,
                ts_guide_distance=ts_guide_distance,
                ts_guide_source=ts_guide_source,
                ts_guide_mode=ts_guide_mode,
                ts_guide_oracle_prob=ts_guide_oracle_prob,
            )
            source_token_ids = batch.get("reactant_smiles_token_id")
            source_valid_mask = batch.get("reactant_smiles_valid_mask")
            source_token_atom_mask = batch.get("reactant_smiles_token_atom_mask")
            decode_memory = self.product_smiles_decoder.prepare_decode_memory(
                out["R_TS_final"],
                out["R_atom_mask"],
                pair_memory=out["H_T"],
                source_token_ids=source_token_ids,
                source_valid_mask=source_valid_mask,
                source_token_atom_mask=source_token_atom_mask,
            )
            out["product_smiles_decode_memory"] = decode_memory
            return out
        if ts_pair_bias is not None:
            raise RuntimeError("Product SMILES token encoder path does not consume atom-level ts_pair_bias")
        source_token_ids = batch.get("reactant_smiles_token_id")
        if not isinstance(source_token_ids, torch.Tensor):
            raise KeyError("Product SMILES token encoder requires batch['reactant_smiles_token_id']")
        feature_batch = self.reactant_feature_batch(batch)
        memory = self.memory(feature_batch)
        device = memory["R0"].device
        source_ids = source_token_ids.to(device=device).long()
        source_valid_raw = batch.get("reactant_smiles_valid_mask")
        source_valid = (
            source_valid_raw.to(device=device).bool()
            if isinstance(source_valid_raw, torch.Tensor)
            else source_ids.ne(SMILES_PAD_TOKEN_ID)
        )
        source_token_atom_mask_raw = batch.get("reactant_smiles_token_atom_mask")
        source_token_atom_mask = (
            source_token_atom_mask_raw.to(device=device).bool()
            if isinstance(source_token_atom_mask_raw, torch.Tensor)
            else None
        )
        need_atom_mask = bool(self.product_smiles_token_encoder.atom_init) or (
            self.use_product_smiles_token_ts_pair_bias
            and str(ts_guide_mode or self.product_ts_guide_mode or "none").lower() != "none"
        ) or (
            self.use_product_smiles_token_enzyme_tokens
            and self.use_product_smiles_token_enzyme_pair_bias
        )
        if need_atom_mask and source_token_atom_mask is None:
            raise KeyError("Product SMILES token encoder requires batch['reactant_smiles_token_atom_mask']")
        token_attn_bias = None
        d_hat_ts = ts_guide_distance
        token_stats: dict[str, torch.Tensor] = {}
        used_ts_guidance = torch.zeros((), device=device, dtype=memory["R0"].dtype)
        if self.use_product_smiles_token_ts_pair_bias and str(ts_guide_mode or self.product_ts_guide_mode or "none").lower() != "none":
            assert source_token_atom_mask is not None
            token_attn_bias, d_hat_ts, token_stats = self.product_smiles_token_ts_pair_attn_bias(
                batch,
                memory,
                source_valid_mask=source_valid,
                source_token_atom_mask=source_token_atom_mask,
                source=ts_guide_source,
                mode=ts_guide_mode,
                oracle_prob=ts_guide_oracle_prob,
                ts_distance=ts_guide_distance,
            )
            if token_attn_bias is not None:
                allowed = product_ts_guide_allowed_vector(batch, device=device)
                used_ts_guidance = (
                    allowed.to(device=device, dtype=memory["R0"].dtype).mean()
                    if allowed is not None
                    else torch.ones((), device=device, dtype=memory["R0"].dtype)
                )
        token_enzyme_attn_bias = None
        if self.use_product_smiles_token_enzyme_tokens and self.use_product_smiles_token_enzyme_pair_bias:
            assert source_token_atom_mask is not None
            token_enzyme_attn_bias, enzyme_stats = self.product_smiles_token_enzyme_pair_attn_bias(
                memory,
                source_valid_mask=source_valid,
                source_token_atom_mask=source_token_atom_mask,
            )
            token_stats.update(enzyme_stats)
        token_enzyme_ee_attn_bias = None
        if self.use_product_smiles_token_enzyme_tokens and self.use_product_smiles_token_ee_pair_bias:
            token_enzyme_ee_attn_bias, enzyme_ee_stats = self.product_smiles_token_enzyme_ee_attn_bias(memory)
            token_stats.update(enzyme_ee_stats)
        if self.use_product_smiles_token_enzyme_tokens and (
            token_attn_bias is not None
            or token_enzyme_attn_bias is not None
            or token_enzyme_ee_attn_bias is not None
        ):
            source_len = int(source_ids.shape[1])
            enzyme_len = int(memory["E_cond"].shape[1])
            total_len = source_len + enzyme_len
            heads = int(self.product_smiles_token_encoder_num_heads)
            full_bias = memory["R0"].new_zeros((int(source_ids.shape[0]), heads, total_len, total_len))
            if token_attn_bias is not None:
                if tuple(token_attn_bias.shape[:2]) != tuple(full_bias.shape[:2]) or tuple(
                    token_attn_bias.shape[-2:]
                ) != (source_len, source_len):
                    raise ValueError(
                        "token TS attention bias must have shape (batch, heads, source_len, source_len), got "
                        f"{tuple(token_attn_bias.shape)}"
                    )
                full_bias[:, :, :source_len, :source_len] = token_attn_bias.to(
                    device=full_bias.device,
                    dtype=full_bias.dtype,
                )
            if token_enzyme_attn_bias is not None:
                if tuple(token_enzyme_attn_bias.shape[:2]) != tuple(full_bias.shape[:2]) or tuple(
                    token_enzyme_attn_bias.shape[-2:]
                ) != (source_len, enzyme_len):
                    raise ValueError(
                        "token-enzyme attention bias must have shape (batch, heads, source_len, enzyme_len), got "
                        f"{tuple(token_enzyme_attn_bias.shape)}"
                    )
                cross_bias = token_enzyme_attn_bias.to(device=full_bias.device, dtype=full_bias.dtype)
                full_bias[:, :, :source_len, source_len:] = cross_bias
                full_bias[:, :, source_len:, :source_len] = cross_bias.transpose(-1, -2)
            if token_enzyme_ee_attn_bias is not None:
                if tuple(token_enzyme_ee_attn_bias.shape[:2]) != tuple(full_bias.shape[:2]) or tuple(
                    token_enzyme_ee_attn_bias.shape[-2:]
                ) != (enzyme_len, enzyme_len):
                    raise ValueError(
                        "token enzyme-enzyme attention bias must have shape "
                        f"(batch, heads, enzyme_len, enzyme_len), got {tuple(token_enzyme_ee_attn_bias.shape)}"
                    )
                full_bias[:, :, source_len:, source_len:] = token_enzyme_ee_attn_bias.to(
                    device=full_bias.device,
                    dtype=full_bias.dtype,
                )
            token_attn_bias = full_bias
        token_out = self.product_smiles_token_encoder(
            source_ids,
            source_valid,
            atom_memory=memory["R0"],
            atom_mask=memory["R_atom_mask"],
            source_token_atom_mask=source_token_atom_mask,
            enzyme_memory=memory["E_cond"] if self.use_product_smiles_token_enzyme_tokens else None,
            enzyme_mask=memory["E_pocket_mask"] if self.use_product_smiles_token_enzyme_tokens else None,
            attn_bias=token_attn_bias,
        )
        decode_memory = {
            "memory": token_out["memory"],
            "memory_key_padding_mask": token_out["memory_key_padding_mask"],
            "encoder_valid_mask": token_out["encoder_valid_mask"],
            "source_valid_mask": token_out["source_valid_mask"],
            "source_has_aligned_atom": token_out["source_has_aligned_atom"],
        }
        if "enzyme_valid_mask" in token_out:
            decode_memory["enzyme_valid_mask"] = token_out["enzyme_valid_mask"]
        out: dict[str, torch.Tensor] = {
            **memory,
            "R_TS_final": memory["R0"],
            "H_T": memory["B_RR0"],
            "B_RR_product": memory["B_RR0"],
            "product_t": torch.zeros((batch["D_R"].shape[0],), device=device, dtype=torch.long)
            if t is None
            else t.to(device=device, dtype=torch.long),
            "product_ts_guidance_used": used_ts_guidance,
            "product_smiles_decode_memory": decode_memory,
            "token_atom_aligned_fraction": token_out["token_atom_aligned_fraction"].to(
                device=device,
                dtype=memory["R0"].dtype,
            ),
            "enzyme_token_fraction": token_out["enzyme_token_fraction"].to(
                device=device,
                dtype=memory["R0"].dtype,
            ),
        }
        if "token_atom_init_gate" in token_out:
            out["token_atom_init_gate"] = token_out["token_atom_init_gate"].to(device=device, dtype=memory["R0"].dtype)
        if "token_enzyme_gate" in token_out:
            out["token_enzyme_gate"] = token_out["token_enzyme_gate"].to(device=device, dtype=memory["R0"].dtype)
        for key, value in token_stats.items():
            out[key] = value.to(device=device, dtype=memory["R0"].dtype)
        if d_hat_ts is not None:
            out["product_ts_guidance_distance"] = d_hat_ts
        return out

    def forward_product_smiles(
        self,
        batch: dict[str, torch.Tensor],
        *,
        t: torch.Tensor | None = None,
        ts_pair_bias: torch.Tensor | None = None,
        ts_guide_distance: torch.Tensor | None = None,
        ts_guide_source: str = "predicted",
        ts_guide_mode: str | None = None,
        ts_guide_oracle_prob: float = 0.0,
    ) -> dict[str, torch.Tensor]:
        if self.product_smiles_decoder is None:
            raise RuntimeError("set model.use_product_smiles_decoder=true for Product SMILES decoder")
        out = self.forward_product_smiles_decode_memory(
            batch,
            t=t,
            ts_pair_bias=ts_pair_bias,
            ts_guide_distance=ts_guide_distance,
            ts_guide_source=ts_guide_source,
            ts_guide_mode=ts_guide_mode,
            ts_guide_oracle_prob=ts_guide_oracle_prob,
        )
        token_ids = batch.get("product_smiles_token_id")
        if token_ids is None:
            raise KeyError("Product SMILES training requires batch['product_smiles_token_id']")
        token_ids = token_ids.to(device=out["R_TS_final"].device).long()
        valid_mask = batch.get("product_smiles_valid_mask")
        if valid_mask is not None:
            valid = valid_mask.to(device=token_ids.device).bool()
            if valid.ndim != 2:
                raise ValueError(f"product_smiles_valid_mask must have shape (batch, length), got {tuple(valid.shape)}")
            active_cols = valid.any(dim=0).nonzero(as_tuple=False)
            if active_cols.numel() > 0:
                used_steps = max(2, int(active_cols[-1].item()) + 1)
                token_ids = token_ids[:, : min(used_steps, int(token_ids.shape[1]))]
        input_ids = token_ids[:, :-1]
        decode_memory = out["product_smiles_decode_memory"]
        logits = self.product_smiles_decoder.forward_from_memory(
            decode_memory,
            input_ids,
        )
        out["product_smiles_logits"] = logits
        out["product_smiles_input_token_id"] = input_ids
        out["product_smiles_target_token_id"] = token_ids[:, 1 : 1 + logits.shape[1]]
        out["product_smiles_decode_memory"] = decode_memory
        out["product_smiles_decoder_module"] = self.product_smiles_decoder
        candidate_token_ids = batch.get("product_smiles_candidate_token_id")
        if isinstance(candidate_token_ids, torch.Tensor) and getattr(self.product_smiles_decoder, "candidate_scorer", None) is not None:
            candidate_valid_mask = batch.get("product_smiles_candidate_valid_mask")
            out["product_smiles_candidate_scores"] = self.product_smiles_decoder.candidate_scores_from_memory(
                decode_memory,
                candidate_token_ids.to(device=out["R_TS_final"].device).long(),
                candidate_valid_mask.to(device=out["R_TS_final"].device).bool()
                if isinstance(candidate_valid_mask, torch.Tensor)
                else None,
                detach_hidden=bool(batch.get("product_smiles_candidate_scorer_detach_hidden", False)),
            )
        copy_gate_mean = getattr(self.product_smiles_decoder, "last_source_copy_gate_mean", None)
        if copy_gate_mean is not None:
            out["product_smiles_copy_gate_mean"] = copy_gate_mean.to(
                device=out["R_TS_final"].device,
                dtype=out["R_TS_final"].dtype,
            )
        copy_gate = getattr(self.product_smiles_decoder, "last_source_copy_gate", None)
        if copy_gate is not None:
            out["product_smiles_copy_gate"] = copy_gate.to(
                device=out["R_TS_final"].device,
                dtype=out["R_TS_final"].dtype,
            )
        copy_gate_cap = getattr(self.product_smiles_decoder, "last_source_copy_gate_cap", None)
        if copy_gate_cap is not None:
            out["product_smiles_copy_gate_cap"] = copy_gate_cap.to(
                device=out["R_TS_final"].device,
                dtype=out["R_TS_final"].dtype,
            )
        source_graph_gate = decode_memory.get("source_graph_gate")
        if source_graph_gate is not None:
            out["product_smiles_source_graph_gate"] = source_graph_gate.to(
                device=out["R_TS_final"].device,
                dtype=out["R_TS_final"].dtype,
            ).float().mean().to(device=out["R_TS_final"].device, dtype=out["R_TS_final"].dtype)
        source_pair_bias_gate = decode_memory.get("source_pair_bias_gate")
        if source_pair_bias_gate is not None:
            out["product_smiles_source_pair_bias_gate"] = source_pair_bias_gate.to(
                device=out["R_TS_final"].device,
                dtype=out["R_TS_final"].dtype,
            ).float().mean().to(device=out["R_TS_final"].device, dtype=out["R_TS_final"].dtype)
        aligned = decode_memory.get("source_has_aligned_atom")
        source_valid = decode_memory.get("source_valid_mask")
        if aligned is not None and source_valid is not None:
            valid = source_valid.to(device=aligned.device).bool()
            out["product_smiles_source_aligned_token_rate"] = (
                (aligned.to(device=valid.device).bool() & valid).float().sum()
                / valid.float().sum().clamp_min(1.0)
            ).to(device=out["R_TS_final"].device, dtype=out["R_TS_final"].dtype)
        aligned_pair = decode_memory.get("source_has_aligned_pair")
        if aligned_pair is not None and source_valid is not None:
            valid = source_valid.to(device=aligned_pair.device).bool()
            valid_pair = valid.unsqueeze(2) & valid.unsqueeze(1)
            out["product_smiles_source_aligned_pair_rate"] = (
                (aligned_pair.to(device=valid.device).bool() & valid_pair).float().sum()
                / valid_pair.float().sum().clamp_min(1.0)
            ).to(device=out["R_TS_final"].device, dtype=out["R_TS_final"].dtype)
        out["product_smiles_teacher_steps_used"] = torch.tensor(
            float(logits.shape[1]),
            device=out["R_TS_final"].device,
            dtype=out["R_TS_final"].dtype,
        )
        return out


    def forward_ts(
        self,
        batch: dict[str, torch.Tensor],
        t: torch.Tensor | None = None,
        noise: torch.Tensor | None = None,
        reaction_mode_generator: torch.Generator | None = None,
    ) -> dict[str, torch.Tensor]:
        self._reaction_latent_gradient_probe_tensor = None
        device = batch["D_TS"].device
        self.scheduler.to(device)
        feature_batch = self.reactant_feature_batch(batch)
        memory = self.memory(feature_batch)
        one_shot_bond_prediction: dict[str, torch.Tensor] | None = None
        bond_probability: torch.Tensor | None = None
        reaction_latent: torch.Tensor | None = None
        one_shot_bond_target: torch.Tensor | None = None
        one_shot_bond_valid_mask: torch.Tensor | None = None
        if self.use_static_reaction_latent:
            if "R_bond_type_matrix" not in batch:
                raise KeyError(
                    "static reaction prediction requires reactant bond features"
                )
            one_shot_bond_prediction = self.predict_static_reaction(
                memory=memory,
                reactant_bonds=batch["R_bond_type_matrix"],
            )
            reaction_latent = one_shot_bond_prediction["reaction_latent"]
            if self.training and torch.is_grad_enabled():
                self._reaction_latent_gradient_probe_tensor = reaction_latent
            if "P_bond_type_matrix" in batch:
                (
                    one_shot_bond_target,
                    one_shot_bond_valid_mask,
                ) = self.build_one_shot_bond_targets(batch)
        d_ts = batch["D_TS"]
        diffusion_x0 = self.diffusion_target(batch)
        if t is None:
            t = (
                (self.scheduler.sample_timesteps(d_ts.shape[0], device))
            )
        if noise is None:
            t_t, eps = self.scheduler.q_sample_symmetric(diffusion_x0, t)
        else:
            eps = noise
            t_t = self.scheduler.q_sample(diffusion_x0, t, eps)
        self_condition = None
        used_self_conditioning = torch.zeros((), device=device, dtype=d_ts.dtype)
        used_rollout_self_conditioning = torch.zeros((), device=device, dtype=d_ts.dtype)
        if (
            self.use_self_conditioning

            and self.training
            and self.self_condition_prob > 0.0
        ):
            rollout_prob = float(self.rollout_self_condition_prob) if self.rollout_self_conditioning else 0.0
            use_rollout = (
                noise is None
                and rollout_prob > 0.0
                and torch.rand((), device=device).item() < rollout_prob
            )
            if use_rollout:
                stride = max(1, int(round(float(self.scheduler.num_timesteps - 1) / max(int(self.rollout_self_condition_steps) - 1, 1))))
                t_prev = (t + stride).clamp(0, int(self.scheduler.num_timesteps) - 1)
                valid_rollout = t_prev > t
                with torch.no_grad():
                    prev_t_t, _ = self.scheduler.q_sample_symmetric(diffusion_x0, t_prev)
                    first = self.denoise_ts_state(
                        batch,
                        memory=memory,
                        t_t=prev_t_t,
                        t=t_prev,
                        self_condition=None,
                        bond_probability=bond_probability,
                        reaction_latent=reaction_latent,
                        **(
                            ({})
                        ),
                    )
                    prev_x0 = first["diffusion_x0_hat"].detach()
                    view = (t_t.shape[0],) + (1,) * (t_t.ndim - 1)
                    prev_eps = first["eps_hat_T"].detach()
                    ab = self.scheduler.alpha_bar(t).to(dtype=t_t.dtype).clamp(1.0e-8, 1.0)
                    rollout_t_t = ab.sqrt().view(view) * prev_x0 + (1.0 - ab).sqrt().view(view) * prev_eps
                    rollout_t_t = symmetrize_zero_diagonal(rollout_t_t)
                    rollout_eps = (rollout_t_t - ab.sqrt().view(view) * diffusion_x0) / (1.0 - ab).sqrt().view(view).clamp_min(1.0e-4)
                    rollout_eps = symmetrize_zero_diagonal(rollout_eps)
                roll_mask = valid_rollout.view((t_t.shape[0],) + (1,) * (t_t.ndim - 1))
                t_t = torch.where(roll_mask, rollout_t_t, t_t)
                eps = torch.where(roll_mask, rollout_eps, eps)
                self_condition = torch.where(roll_mask, prev_x0, torch.zeros_like(prev_x0)).detach()
                used_self_conditioning = valid_rollout.to(dtype=d_ts.dtype).mean()
                used_rollout_self_conditioning = used_self_conditioning
            elif torch.rand((), device=device).item() < self.self_condition_prob:
                with torch.no_grad():
                    first = self.denoise_ts_state(
                        batch,
                        memory=memory,
                        t_t=t_t,
                        t=t,
                        self_condition=None,
                        bond_probability=bond_probability,
                        reaction_latent=reaction_latent,
                        **(
                            ({})
                        ),
                    )
                self_condition = first["diffusion_x0_hat"].detach()
                used_self_conditioning = torch.ones((), device=device, dtype=d_ts.dtype)
        out = self.denoise_ts_state(
            batch,
            memory=memory,
            t_t=t_t,
            t=t,
            self_condition=self_condition,
            bond_probability=bond_probability,
            reaction_latent=reaction_latent,
            **(
                ({})
            ),
        )
        if self.use_path_barrier_corrector and self.training:
            if reaction_latent is None:
                raise RuntimeError(
                    "path barrier corrector training lost the static reaction latent"
                )
            path_supervision = self._build_path_corrector_training_supervision(
                batch,
                main_corrector=out,
                reaction_latent=reaction_latent,
                memory=memory,
            )
            out.update(path_supervision)
        if one_shot_bond_prediction is not None:
            out["one_shot_bond_logits"] = one_shot_bond_prediction["logits"]
            out["one_shot_bond_probability"] = one_shot_bond_prediction[
                "probability"
            ]
            out["one_shot_bond_valid_mask"] = (
                one_shot_bond_prediction["valid_pair_mask"]
                if one_shot_bond_valid_mask is None
                else one_shot_bond_valid_mask
            )
            out["one_shot_bond_forward_count"] = one_shot_bond_prediction[
                "forward_count"
            ]
            out["bond_diffusion_nfe"] = one_shot_bond_prediction[
                "bond_diffusion_nfe"
            ]
            if "reaction_latent" in one_shot_bond_prediction:
                out["reaction_latent"] = one_shot_bond_prediction[
                    "reaction_latent"
                ]
                out["reaction_attention_forward_count"] = (
                    one_shot_bond_prediction[
                        "reaction_attention_forward_count"
                    ]
                )
            if one_shot_bond_target is not None:
                out["one_shot_bond_target"] = one_shot_bond_target
        t_hat0 = out["T_hat_0"]
        if self.reaction_center_head is not None:
            out["rc_logits"] = self.reaction_center_head(out["R_TS_final"]).squeeze(-1)
        if self.quality_head is not None:
            weights = memory["R_atom_mask"].to(dtype=out["R_TS_final"].dtype)
            pooled = (out["R_TS_final"] * weights.unsqueeze(-1)).sum(dim=1) / weights.sum(dim=1, keepdim=True).clamp_min(1.0)
            out["quality_pred"] = self.quality_head(pooled).squeeze(-1).sigmoid()
        if self.pair_quality_head is not None and "H_T" in out and "D_R" in batch:
            out["pair_quality_logit"] = self.pair_quality_head(
                out["H_T"],
                out["T_hat_0"],
                batch["D_R"],
                memory["R_atom_mask"],
                distance_scale_A=self.distance_scale_A,
            )
            out["pair_quality_pred"] = out["pair_quality_logit"].sigmoid()
            if "quality_pred" not in out:
                out["quality_pred"] = out["pair_quality_pred"]
        if self.enzyme_condition_aux_head is not None and "H_T" in out:
            out["enzyme_condition_logits"] = self.enzyme_condition_aux_head(
                out["R_TS_final"],
                out["H_T"],
                memory["R_atom_mask"],
            )
        if self.coord_residual_head is not None and "R_xyz" in batch:
            coord_delta = self.coord_residual_head(out["R_TS_final"])
            out["coord_delta_hat"] = coord_delta
            out["X_hat_TS"] = batch["R_xyz"].to(dtype=coord_delta.dtype) + (self.coord_residual_scale_A * coord_delta)
        mask = make_offdiag_mask(memory["R_atom_mask"])
        if "has_valid_ts_geometry" in batch:
            valid_geometry_rows = batch["has_valid_ts_geometry"].to(
                device=mask.device
            ).bool().reshape(-1)
            if valid_geometry_rows.numel() != mask.shape[0]:
                raise ValueError(
                    "has_valid_ts_geometry must contain one value per batch row"
                )
            mask = mask & valid_geometry_rows.view(-1, 1, 1)
        process_loss = masked_pair_mse(out["eps_hat_T"], eps, mask)
        zero_process_loss = process_loss * 0.0
        loss_flow_matching = (zero_process_loss)
        loss_ddpm = (process_loss)
        loss_rec = masked_pair_mse(t_hat0, d_ts, mask)
        loss_delta = loss_rec * 0.0
        out["delta_true"] = diffusion_x0
        loss_delta = masked_pair_mse(out["delta_hat_0"], diffusion_x0, mask)
        mae = ((t_hat0 - d_ts).abs() * mask.to(t_hat0.dtype)).sum() / mask.sum().clamp_min(1).to(t_hat0.dtype)
        rmse = loss_rec.sqrt()
        sym_err = (out["eps_hat_T"] - out["eps_hat_T"].transpose(1, 2)).abs().amax()
        model_loss = (loss_rec + loss_delta)
        return {
            **memory,
            **out,
            "t": t,
            "T_t": t_t,
            "eps_T": eps,
            "flow_velocity_target": (torch.zeros_like(eps)),
            "alpha_bar_t": (
                ((self.scheduler.alpha_bar(t).to(dtype=d_ts.dtype)))
            ),
            "flow_time_s": (torch.zeros_like(t, dtype=d_ts.dtype)),
            "ts_zero_gap_process_used": (torch.zeros((), device=device, dtype=d_ts.dtype)),
            "ts_flow_matching_process_used": (torch.zeros((), device=device, dtype=d_ts.dtype)),
            "used_self_conditioning": used_self_conditioning,
            "used_rollout_self_conditioning": used_rollout_self_conditioning,
            "T_hat_0": t_hat0,
            "loss_ts_flow_matching": loss_flow_matching,
            "loss_ts_ddpm": loss_ddpm,
            "loss_ts_rec": loss_rec,
            "loss_delta": loss_delta,
            "loss": model_loss,
            "ts_d_mae": mae,
            "ts_d_rmse": rmse,
            "symmetry_error": sym_err,
        }

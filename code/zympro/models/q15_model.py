from __future__ import annotations

import copy
import math

import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint as activation_checkpoint

from .hierarchical_interaction_set_scorer import HierarchicalInteractionSetScorer
from .interaction_memory import GaussianBasisEmbedding, InteractionMemoryInit
from .product_ar_edit_decoder import ProductAREditDecoder
from .product_editset_decoder import ProductEditSetDecoder
from .product_set_edit_decoder import ProductSetEditDecoder
from .product_smiles_decoder import (
    PRODUCT_SMILES_VOCAB_SIZE,
    ProductSMILESDecoder,
    ProductSMILESSourceEncoderLayer,
    SMILES_PAD_TOKEN_ID,
)
from .scheduler import DDPMScheduler
from .symmetry import make_offdiag_mask, masked_pair_mse, sample_symmetric_noise, symmetrize_pair, symmetrize_zero_diagonal
from .trainable_unimol2 import TrainableUniMol2ReactantEncoder
from .ts_pair_transformer import (
    BoundedCorrectorTimeGate,
    CleanBondEditHead,
    OneShotBondAttentionHead,
    StaticReactionAttention,
    TSPairTransformer,
    TwoSidedPathBarrierCorrector,
    clamp_pair_correction_rms,
)


RMCD_KEEP = 0
RMCD_DELETE = 1
RMCD_SET_SINGLE = 2
RMCD_SET_DOUBLE = 3
RMCD_SET_TRIPLE = 4
RMCD_SET_AROMATIC = 5
RMCD_MASK = 6
RMCD_NUM_CLEAN_ACTIONS = 6
REACTANT_ATOM_COUNT_SCALE = 96.0


PATH_CORRECTOR_PER_SAMPLE_DIAGNOSTIC_KEYS = (
    "path_corrector_raw_rms_A_per_sample",
    "path_corrector_clamped_rms_A_per_sample",
    "path_corrector_applied_rms_A_per_sample",
    "path_corrector_trust_scale_per_sample",
)


def reactant_atom_count_feature(
    atom_mask: torch.Tensor,
    *,
    dtype: torch.dtype,
) -> torch.Tensor:
    """Encode molecule size independently of dynamic batch padding."""
    count = atom_mask.to(dtype=dtype).sum(dim=1)
    return torch.log1p(count) / math.log1p(REACTANT_ATOM_COUNT_SCALE)


def aggregate_path_corrector_sampling_chain(
    chain_outputs: list[dict[str, torch.Tensor]],
    chain_timesteps: list[torch.Tensor],
    *,
    geometry_chain_nfe: int,
    self_condition_prepass_outputs: list[dict[str, torch.Tensor]] | None = None,
) -> dict[str, torch.Tensor]:
    """Aggregate auditable corrector diagnostics over one sampling chain.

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


class ProductEnzymeAdapter(nn.Module):
    """Product-only enzyme conditioning for atom and atom-pair encoder inputs."""

    def __init__(
        self,
        d_model: int,
        d_pair: int,
        *,
        mode: str = "atom_pair",
        hidden_mult: float = 1.0,
        gate_init: float = 0.0,
        scale: float = 1.0,
    ) -> None:
        super().__init__()
        mode_norm = str(mode or "atom_pair").lower()
        if mode_norm in {"both", "all", "atom+pair"}:
            mode_norm = "atom_pair"
        if mode_norm not in {"atom", "pair", "atom_pair"}:
            raise ValueError(f"unsupported product_enzyme_adapter_mode: {mode!r}")
        self.mode = mode_norm
        self.scale = float(scale)
        hidden = max(int(d_pair), int(round(float(hidden_mult) * int(d_pair))))
        self.atom_proj = (
            nn.Sequential(nn.LayerNorm(d_pair), nn.Linear(d_pair, hidden), nn.GELU(), nn.Linear(hidden, d_model))
            if self.mode in {"atom", "atom_pair"}
            else None
        )
        self.pair_proj = (
            nn.Sequential(nn.LayerNorm(d_pair), nn.Linear(d_pair, hidden), nn.GELU(), nn.Linear(hidden, d_pair))
            if self.mode in {"pair", "atom_pair"}
            else None
        )
        self.atom_gate = nn.Parameter(torch.tensor(float(gate_init))) if self.atom_proj is not None else None
        self.pair_gate = nn.Parameter(torch.tensor(float(gate_init))) if self.pair_proj is not None else None

    @staticmethod
    def _atom_enzyme_context(b_re0: torch.Tensor, e_mask: torch.Tensor) -> torch.Tensor:
        mask = e_mask.to(device=b_re0.device).bool()
        weights = mask[:, None, :].to(dtype=b_re0.dtype)
        denom = weights.sum(dim=2).clamp_min(1.0).unsqueeze(-1)
        return (b_re0 * weights.unsqueeze(-1)).sum(dim=2) / denom

    def forward(
        self,
        r0: torch.Tensor,
        b_rr0: torch.Tensor,
        b_re0: torch.Tensor,
        atom_mask: torch.Tensor,
        e_mask: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        atom_ctx = self._atom_enzyme_context(b_re0.to(dtype=b_rr0.dtype), e_mask)
        atom_valid = atom_mask.to(device=r0.device).bool()
        atom_weight = atom_valid.unsqueeze(-1).to(dtype=r0.dtype)
        pair_valid = atom_valid[:, :, None] & atom_valid[:, None, :]
        scale = float(self.scale)
        if self.atom_proj is not None and self.atom_gate is not None:
            atom_delta = self.atom_proj(atom_ctx.to(dtype=r0.dtype))
            r0 = r0 + scale * torch.tanh(self.atom_gate).to(dtype=r0.dtype) * atom_delta * atom_weight
        if self.pair_proj is not None and self.pair_gate is not None:
            pair_seed = atom_ctx[:, :, None, :] + atom_ctx[:, None, :, :]
            pair_delta = self.pair_proj(pair_seed.to(dtype=b_rr0.dtype))
            pair_delta = symmetrize_zero_diagonal(pair_delta) * pair_valid.unsqueeze(-1).to(dtype=b_rr0.dtype)
            b_rr0 = b_rr0 + scale * torch.tanh(self.pair_gate).to(dtype=b_rr0.dtype) * pair_delta
        return r0, symmetrize_pair(b_rr0)


class ProductAtomSourceAdapter(nn.Module):
    """Inject MT-tokenized source SMILES features into product atom inputs."""

    def __init__(
        self,
        d_model: int,
        *,
        vocab_size: int,
        max_len: int,
        num_layers: int = 2,
        num_heads: int = 8,
        dropout: float = 0.05,
        hidden_mult: float = 4.0,
        gate_init: float = 0.0,
        scale: float = 1.0,
    ) -> None:
        super().__init__()
        self.d_model = int(d_model)
        self.vocab_size = int(vocab_size)
        self.max_len = int(max_len)
        self.scale = float(scale)
        self.token_emb = nn.Embedding(self.vocab_size, self.d_model)
        self.pos_emb = nn.Embedding(self.max_len, self.d_model)
        self.source_layers = nn.ModuleList(
            [
                ProductSMILESSourceEncoderLayer(
                    d_model=self.d_model,
                    num_heads=int(num_heads),
                    dropout=float(dropout),
                    hidden_mult=float(hidden_mult),
                )
                for _ in range(max(0, int(num_layers)))
            ]
        )
        self.source_norm = nn.LayerNorm(self.d_model)
        self.atom_query_norm = nn.LayerNorm(self.d_model)
        self.cross_attn = nn.MultiheadAttention(
            self.d_model,
            int(num_heads),
            dropout=float(dropout),
            batch_first=True,
        )
        hidden = max(self.d_model, int(round(float(hidden_mult) * float(self.d_model))))
        self.out_proj = nn.Sequential(
            nn.LayerNorm(self.d_model),
            nn.Linear(self.d_model, hidden),
            nn.GELU(),
            nn.Dropout(float(dropout)),
            nn.Linear(hidden, self.d_model),
        )
        self.gate = nn.Parameter(torch.tensor(float(gate_init)))

    def encode_source(
        self,
        source_token_ids: torch.Tensor,
        source_valid_mask: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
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
        has_source = source_mask.any(dim=1)
        if not bool(has_source.all().item()):
            source_mask_for_attn = source_mask.clone()
            source_mask_for_attn[~has_source, 0] = True
        else:
            source_mask_for_attn = source_mask
        key_padding_mask = ~source_mask_for_attn
        for layer in self.source_layers:
            x = layer(x, key_padding_mask=key_padding_mask)
        return self.source_norm(x), source_mask

    def forward(
        self,
        r0: torch.Tensor,
        atom_mask: torch.Tensor,
        source_token_ids: torch.Tensor | None,
        source_valid_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if source_token_ids is None:
            return r0
        source_ids = source_token_ids.to(device=r0.device)
        source_valid = None if source_valid_mask is None else source_valid_mask.to(device=r0.device)
        source_memory, source_mask = self.encode_source(source_ids, source_valid)
        source_memory = source_memory.to(dtype=r0.dtype)
        source_mask = source_mask.to(device=r0.device).bool()
        has_source = source_mask.any(dim=1)
        if not bool(has_source.all().item()):
            safe_source_mask = source_mask.clone()
            safe_source_mask[~has_source, 0] = True
        else:
            safe_source_mask = source_mask
        query = self.atom_query_norm(r0)
        attn_out, _ = self.cross_attn(
            query,
            source_memory,
            source_memory,
            key_padding_mask=~safe_source_mask,
            need_weights=False,
        )
        atom_valid = atom_mask.to(device=r0.device).bool()
        active = (atom_valid & has_source[:, None]).unsqueeze(-1).to(dtype=r0.dtype)
        delta = self.out_proj(attn_out) * active
        return r0 + float(self.scale) * torch.tanh(self.gate).to(dtype=r0.dtype) * delta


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
        has_source = source_mask.any(dim=1)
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


class ReactionGraphHead(nn.Module):
    """Predict product bond classes from symmetric pair features."""

    def __init__(self, d_pair: int, num_classes: int = 5, reactant_bond_classes: int = 5) -> None:
        super().__init__()
        self.reactant_bond_emb = nn.Embedding(int(reactant_bond_classes), d_pair)
        self.head = nn.Sequential(
            nn.LayerNorm(d_pair),
            nn.Linear(d_pair, d_pair),
            nn.GELU(),
            nn.Linear(d_pair, int(num_classes)),
        )

    def forward(self, pair: torch.Tensor, reactant_bonds: torch.Tensor | None = None) -> torch.Tensor:
        if reactant_bonds is not None:
            bond_idx = reactant_bonds.to(device=pair.device).long().clamp(0, self.reactant_bond_emb.num_embeddings - 1)
            pair = pair + self.reactant_bond_emb(bond_idx).to(dtype=pair.dtype)
        return symmetrize_pair(self.head(pair))


class PairScalarHead(nn.Module):
    """Predict a symmetric scalar pair matrix from pair features."""

    def __init__(self, d_pair: int) -> None:
        super().__init__()
        self.net = nn.Sequential(nn.LayerNorm(d_pair), nn.Linear(d_pair, d_pair), nn.GELU(), nn.Linear(d_pair, 1))

    def forward(self, pair: torch.Tensor) -> torch.Tensor:
        return symmetrize_zero_diagonal(self.net(pair).squeeze(-1))


class ZymProGroupContextResidual(nn.Module):
    """Permutation-equivariant within-reaction compatibility residual.

    Each candidate is compared only with the other candidates carrying the
    same reaction ``group_id``.  The module consumes neither positive labels,
    EC-negative tiers, nor candidate positions, so reordering candidates only
    reorders the returned residuals.
    """

    def __init__(
        self,
        input_dim: int,
        hidden_dim: int,
        *,
        num_heads: int = 4,
        dropout: float = 0.0,
        gate_init: float = 0.1,
        relative_only: bool = False,
        residual_limit: float = 0.5,
    ) -> None:
        super().__init__()
        hidden_dim = int(hidden_dim)
        if hidden_dim < 1:
            raise ValueError("group-context hidden_dim must be positive")
        if hidden_dim % int(num_heads) != 0:
            raise ValueError(
                "group-context hidden_dim must be divisible by num_heads: "
                f"hidden_dim={hidden_dim} num_heads={num_heads}"
            )
        self.candidate_proj = nn.Sequential(
            nn.LayerNorm(int(input_dim)),
            nn.Linear(int(input_dim), hidden_dim),
            nn.GELU(),
        )
        self.context_norm = nn.LayerNorm(hidden_dim)
        self.group_attention = nn.MultiheadAttention(
            hidden_dim,
            int(num_heads),
            dropout=float(dropout),
            batch_first=True,
        )
        self.relative_only = bool(relative_only)
        self.residual_limit = float(residual_limit)
        if self.residual_limit <= 0.0:
            raise ValueError("group-context residual_limit must be positive")
        # Candidate, group centre, signed deviation, normalized deviation,
        # candidate-to-candidate attention, plus local-score-relative statistics.
        relation_dim = hidden_dim * 3 + 1 if self.relative_only else hidden_dim * 5 + 3
        self.relation_head = nn.Sequential(
            nn.LayerNorm(relation_dim),
            nn.Linear(relation_dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(float(dropout)),
            nn.Linear(hidden_dim, 1),
        )
        self.gate = nn.Parameter(torch.tensor(float(gate_init)))
        # Preserve the loaded single-candidate scorer at initialization while
        # allowing the output layer to learn on the first optimizer step.
        nn.init.zeros_(self.relation_head[-1].weight)
        nn.init.zeros_(self.relation_head[-1].bias)

    @staticmethod
    def _group_moments(
        values: torch.Tensor,
        inverse: torch.Tensor,
        group_count: int,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        # Accumulate moments in fp32.  Under autocast, subtraction/square can
        # promote bf16 inputs to fp32, which otherwise makes index_add_ reject
        # the mixed dtypes.  Cast the per-candidate statistics back so the
        # surrounding residual branch keeps the model activation dtype.
        work_values = values.float()
        counts = work_values.new_zeros((group_count, 1))
        counts.index_add_(
            0,
            inverse,
            work_values.new_ones((values.shape[0], 1)),
        )
        sums = work_values.new_zeros((group_count, values.shape[-1]))
        sums.index_add_(0, inverse, work_values)
        means = sums / counts.clamp_min(1.0)
        centred = work_values - means[inverse]
        squared_sums = work_values.new_zeros((group_count, values.shape[-1]))
        squared_sums.index_add_(0, inverse, centred.square())
        scales = (squared_sums / counts.clamp_min(1.0) + 1.0e-6).sqrt()
        return means[inverse].to(values.dtype), scales[inverse].to(values.dtype)

    def forward(
        self,
        candidate_features: torch.Tensor,
        local_scores: torch.Tensor,
        group_ids: torch.Tensor,
    ) -> torch.Tensor:
        local_scores = local_scores.reshape(-1)
        group_ids = group_ids.to(device=local_scores.device).long().reshape(-1)
        if candidate_features.ndim != 2:
            raise ValueError(
                "group-context candidate features must be rank-2, got "
                f"{tuple(candidate_features.shape)}"
            )
        if candidate_features.shape[0] != local_scores.numel() or group_ids.numel() != local_scores.numel():
            raise ValueError(
                "group-context batch mismatch: "
                f"features={candidate_features.shape[0]} scores={local_scores.numel()} "
                f"groups={group_ids.numel()}"
            )
        _, inverse = torch.unique(group_ids, sorted=True, return_inverse=True)
        group_count = int(inverse.max().item()) + 1 if inverse.numel() else 0
        if group_count == 0:
            return torch.zeros_like(local_scores)

        candidate = self.candidate_proj(candidate_features)
        group_mean, group_scale = self._group_moments(candidate, inverse, group_count)
        centred = candidate - group_mean
        normalized = centred / group_scale.clamp_min(1.0e-3)
        normalized_candidate = self.context_norm(
            normalized if self.relative_only else candidate
        )
        same_group = group_ids[:, None].eq(group_ids[None, :])
        attended, _ = self.group_attention(
            normalized_candidate.unsqueeze(0),
            normalized_candidate.unsqueeze(0),
            normalized_candidate.unsqueeze(0),
            attn_mask=~same_group,
            need_weights=False,
        )
        attended = attended.squeeze(0)
        context = candidate + attended

        score_column = local_scores.unsqueeze(-1)
        score_mean, score_scale = self._group_moments(score_column, inverse, group_count)
        score_centred = score_column - score_mean
        if self.relative_only:
            score_normalized = score_centred / score_scale.clamp_min(1.0e-3)
            relation = torch.cat(
                [normalized, attended, normalized - attended, score_normalized],
                dim=-1,
            )
        else:
            relation = torch.cat(
                [
                    candidate,
                    context,
                    group_mean,
                    centred,
                    normalized,
                    score_column,
                    score_centred,
                    score_scale,
                ],
                dim=-1,
            )
        raw = self.relation_head(relation).squeeze(-1)
        if self.relative_only:
            bounded = torch.tanh(raw).unsqueeze(-1)
            bounded_mean, _ = self._group_moments(bounded, inverse, group_count)
            bounded = bounded.squeeze(-1) - bounded_mean.squeeze(-1)
            return (
                self.residual_limit
                * torch.tanh(self.gate).to(dtype=raw.dtype)
                * bounded
            )
        return torch.tanh(self.gate).to(dtype=raw.dtype) * raw


class ReactionConditionedPairAttentionPool(nn.Module):
    """Pool valid unordered pairs with a projected reaction query."""

    def __init__(self, query_dim: int, pair_dim: int, attention_dim: int) -> None:
        super().__init__()
        self.query_proj = nn.Sequential(
            nn.LayerNorm(int(query_dim)),
            nn.Linear(int(query_dim), int(attention_dim)),
        )
        self.key_proj = nn.Sequential(
            nn.LayerNorm(int(pair_dim)),
            nn.Linear(int(pair_dim), int(attention_dim)),
        )
        self.scale = int(attention_dim) ** -0.5

    def forward(
        self,
        query: torch.Tensor,
        pair_values: torch.Tensor,
        valid_unordered_pair_mask: torch.Tensor,
    ) -> torch.Tensor:
        if pair_values.ndim != 4:
            raise ValueError(
                "reaction-conditioned pair values must have shape [B,N,N,D], "
                f"got {tuple(pair_values.shape)}"
            )
        mask = valid_unordered_pair_mask.to(device=pair_values.device).bool()
        if tuple(mask.shape) != tuple(pair_values.shape[:3]):
            raise ValueError(
                "unordered pair mask must match pair tensor batch/atom axes: "
                f"mask={tuple(mask.shape)} pairs={tuple(pair_values.shape)}"
            )
        projected_query = self.query_proj(
            query.to(device=pair_values.device, dtype=pair_values.dtype)
        )
        projected_keys = self.key_proj(pair_values)
        logits = (
            projected_keys * projected_query[:, None, None, :]
        ).sum(dim=-1) * self.scale
        logits = logits.masked_fill(~mask, torch.finfo(logits.dtype).min)
        weights = torch.softmax(logits.float().flatten(1), dim=-1).to(
            dtype=pair_values.dtype
        ).view_as(logits)
        weights = weights * mask.to(dtype=weights.dtype)
        weights = weights / weights.sum(dim=(1, 2), keepdim=True).clamp_min(1.0e-8)
        return (pair_values * weights.unsqueeze(-1)).sum(dim=(1, 2))


class NativeLocalPairEvidenceResidual(nn.Module):
    """Candidate-local compatibility evidence over valid unordered atom pairs.

    The branch consumes only product-free tensors already materialized by the
    compatibility forward.  It neither compares candidates nor invokes any
    upstream encoder a second time.
    """

    def __init__(
        self,
        *,
        d_model: int,
        d_pair: int,
        hidden_dim: int = 128,
        dropout: float = 0.0,
        gate_init_effective: float = 0.1,
        smooth_max_temperature: float = 0.25,
    ) -> None:
        super().__init__()
        hidden_dim = int(hidden_dim)
        if hidden_dim < 1:
            raise ValueError("native local pair-evidence hidden_dim must be positive")
        gate_init_effective = float(gate_init_effective)
        if not -1.0 < gate_init_effective < 1.0:
            raise ValueError(
                "native local pair-evidence effective gate initialization must be in (-1, 1)"
            )
        self.d_model = int(d_model)
        self.d_pair = int(d_pair)
        self.bond_edit_dim = int(RMCD_NUM_CLEAN_ACTIONS)
        self.smooth_max_temperature = float(smooth_max_temperature)
        if self.smooth_max_temperature <= 0.0:
            raise ValueError("native local pair-evidence smooth-max temperature must be positive")

        self.atom_pair_proj = nn.Sequential(
            nn.LayerNorm(self.d_model * 2),
            nn.Linear(self.d_model * 2, hidden_dim),
            nn.GELU(),
        )
        self.mechanistic_pair_proj = nn.Sequential(
            nn.LayerNorm(self.d_pair * 3),
            nn.Linear(self.d_pair * 3, hidden_dim),
            nn.GELU(),
        )
        self.bond_edit_proj = nn.Sequential(
            nn.LayerNorm(self.bond_edit_dim * 2),
            nn.Linear(self.bond_edit_dim * 2, hidden_dim),
            nn.GELU(),
        )
        self.corrector_proj = nn.Sequential(
            nn.LayerNorm(3),
            nn.Linear(3, hidden_dim),
            nn.GELU(),
        )
        self.pair_encoder = nn.Sequential(
            nn.LayerNorm(hidden_dim * 4),
            nn.Linear(hidden_dim * 4, hidden_dim),
            nn.GELU(),
            nn.Dropout(float(dropout)),
            nn.Linear(hidden_dim, hidden_dim),
            nn.GELU(),
        )
        score_hidden = max(hidden_dim // 2, 1)
        self.attention_score = nn.Sequential(
            nn.LayerNorm(hidden_dim),
            nn.Linear(hidden_dim, score_hidden),
            nn.GELU(),
            nn.Linear(score_hidden, 1),
        )
        self.pair_score = nn.Sequential(
            nn.LayerNorm(hidden_dim),
            nn.Linear(hidden_dim, score_hidden),
            nn.GELU(),
            nn.Linear(score_hidden, 1),
        )
        self.candidate_readout = nn.Sequential(
            nn.LayerNorm(hidden_dim + 2),
            nn.Linear(hidden_dim + 2, hidden_dim),
            nn.GELU(),
            nn.Dropout(float(dropout)),
            nn.Linear(hidden_dim, 1),
        )
        nn.init.zeros_(self.candidate_readout[-1].weight)
        nn.init.zeros_(self.candidate_readout[-1].bias)
        self.gamma_local = nn.Parameter(
            torch.tensor(float(math.atanh(gate_init_effective)))
        )

    def forward(
        self,
        *,
        atom_state: torch.Tensor,
        reaction_latent: torch.Tensor,
        bond_edit_logits: torch.Tensor,
        bond_edit_probability: torch.Tensor,
        geometry_residual: torch.Tensor,
        reactant_pair: torch.Tensor,
        corrector_draft: torch.Tensor,
        corrector_corrected: torch.Tensor,
        valid_unordered_pair_mask: torch.Tensor,
    ) -> torch.Tensor:
        if atom_state.ndim != 3:
            raise ValueError(
                "native local pair-evidence atom_state must have shape [B,N,d_model], "
                f"got {tuple(atom_state.shape)}"
            )
        batch_size, atom_count, atom_width = atom_state.shape
        if int(atom_width) != self.d_model:
            raise ValueError(
                "native local pair-evidence atom_state width mismatch: "
                f"expected={self.d_model} got={atom_width}"
            )
        pair_axes = (batch_size, atom_count, atom_count)
        pair_features = {
            "reaction_latent": (reaction_latent, self.d_pair),
            "bond_edit_logits": (bond_edit_logits, self.bond_edit_dim),
            "bond_edit_probability": (
                bond_edit_probability,
                self.bond_edit_dim,
            ),
            "geometry_residual": (geometry_residual, self.d_pair),
            "reactant_pair": (reactant_pair, self.d_pair),
        }
        for name, (value, width) in pair_features.items():
            expected = (*pair_axes, width)
            if tuple(value.shape) != expected:
                raise ValueError(
                    f"native local pair-evidence {name} shape mismatch: "
                    f"expected={expected} got={tuple(value.shape)}"
                )
        scalar_pairs = {
            "corrector_draft": corrector_draft,
            "corrector_corrected": corrector_corrected,
        }
        for name, value in scalar_pairs.items():
            if tuple(value.shape) != pair_axes:
                raise ValueError(
                    f"native local pair-evidence {name} shape mismatch: "
                    f"expected={pair_axes} got={tuple(value.shape)}"
                )
        if tuple(valid_unordered_pair_mask.shape) != pair_axes:
            raise ValueError(
                "native local pair-evidence valid pair mask shape mismatch: "
                f"expected={pair_axes} got={tuple(valid_unordered_pair_mask.shape)}"
            )

        upper = torch.triu(
            torch.ones(
                (atom_count, atom_count),
                device=atom_state.device,
                dtype=torch.bool,
            ),
            diagonal=1,
        )
        valid_pair = valid_unordered_pair_mask.to(device=atom_state.device).bool()
        valid_pair = valid_pair & upper.unsqueeze(0)
        batch_index, left_index, right_index = valid_pair.nonzero(as_tuple=True)
        if batch_index.numel() == 0:
            return atom_state.new_zeros((batch_size,))

        atom_pair = torch.cat(
            [
                atom_state[batch_index, left_index]
                + atom_state[batch_index, right_index],
                (
                    atom_state[batch_index, left_index]
                    - atom_state[batch_index, right_index]
                ).abs(),
            ],
            dim=-1,
        )

        def gather_symmetric_pair(values: torch.Tensor) -> torch.Tensor:
            return 0.5 * (
                values[batch_index, left_index, right_index]
                + values[batch_index, right_index, left_index]
            )

        mechanistic_pair = torch.cat(
            [
                gather_symmetric_pair(reaction_latent),
                gather_symmetric_pair(geometry_residual),
                gather_symmetric_pair(reactant_pair),
            ],
            dim=-1,
        )
        bond_pair = torch.cat(
            [
                gather_symmetric_pair(bond_edit_logits),
                gather_symmetric_pair(bond_edit_probability),
            ],
            dim=-1,
        )
        draft = gather_symmetric_pair(corrector_draft)
        corrected = gather_symmetric_pair(corrector_corrected)
        corrector_pair = torch.stack(
            [draft, corrected, corrected - draft],
            dim=-1,
        )
        pair_hidden = self.pair_encoder(
            torch.cat(
                [
                    self.atom_pair_proj(atom_pair),
                    self.mechanistic_pair_proj(mechanistic_pair),
                    self.bond_edit_proj(bond_pair),
                    self.corrector_proj(corrector_pair),
                ],
                dim=-1,
            )
        )
        attention_logits = self.attention_score(pair_hidden).squeeze(-1)
        local_pair_scores = self.pair_score(pair_hidden).squeeze(-1)

        candidate_features: list[torch.Tensor] = []
        temperature = self.smooth_max_temperature
        for candidate_index in range(batch_size):
            selected = batch_index == candidate_index
            candidate_hidden = pair_hidden[selected]
            if candidate_hidden.shape[0] == 0:
                candidate_features.append(
                    atom_state.new_zeros((pair_hidden.shape[-1] + 2,))
                )
                continue
            candidate_attention = torch.softmax(
                attention_logits[selected].float(),
                dim=0,
            ).to(dtype=pair_hidden.dtype)
            candidate_pair_scores = local_pair_scores[selected]
            attention_pool = (
                candidate_hidden * candidate_attention.unsqueeze(-1)
            ).sum(dim=0)
            soft_score = (
                candidate_pair_scores * candidate_attention
            ).sum().reshape(1)
            smooth_max = (
                temperature
                * (
                    torch.logsumexp(
                        candidate_pair_scores.float() / temperature,
                        dim=0,
                    )
                    - math.log(int(candidate_pair_scores.numel()))
                )
            ).to(dtype=pair_hidden.dtype).reshape(1)
            candidate_features.append(
                torch.cat([attention_pool, soft_score, smooth_max], dim=0)
            )
        candidate_score = self.candidate_readout(
            torch.stack(candidate_features, dim=0)
        ).squeeze(-1)
        has_pair = torch.bincount(
            batch_index,
            minlength=batch_size,
        ).gt(0)
        return candidate_score * has_pair.to(dtype=candidate_score.dtype)


class ZymProRCGISetResidual(nn.Module):
    """Reaction-context geometry interaction residual over candidate sets.

    The branch only receives product-free features already computed by the
    ZymPro forward pass.  Every candidate is represented relative to the other
    candidates in its reaction group, and the returned additive residual is
    permutation equivariant, zero-mean within each group, and bounded.
    """

    CORRECTOR_STAT_DIM = 9

    def __init__(
        self,
        *,
        reactant_global_dim: int,
        enzyme_global_dim: int,
        pair_dim: int,
        hidden_dim: int = 192,
        num_heads: int = 4,
        dropout: float = 0.0,
        gate_init_effective: float = 0.1,
        residual_limit: float = 2.0,
    ) -> None:
        super().__init__()
        hidden_dim = int(hidden_dim)
        num_heads = int(num_heads)
        if hidden_dim < 1 or hidden_dim % num_heads != 0:
            raise ValueError(
                "RCGI-Set hidden_dim must be positive and divisible by num_heads: "
                f"hidden_dim={hidden_dim} num_heads={num_heads}"
            )
        gate_init_effective = float(gate_init_effective)
        if not -1.0 < gate_init_effective < 1.0:
            raise ValueError("RCGI-Set effective gate initialization must be in (-1, 1)")
        self.residual_limit = float(residual_limit)
        if self.residual_limit <= 0.0:
            raise ValueError("RCGI-Set residual_limit must be positive")

        self.reactant_proj = nn.Sequential(
            nn.LayerNorm(int(reactant_global_dim)),
            nn.Linear(int(reactant_global_dim), hidden_dim),
            nn.GELU(),
        )
        self.enzyme_proj = nn.Sequential(
            nn.LayerNorm(int(enzyme_global_dim)),
            nn.Linear(int(enzyme_global_dim), hidden_dim),
            nn.GELU(),
        )
        self.reaction_proj = nn.Sequential(
            nn.LayerNorm(int(pair_dim)),
            nn.Linear(int(pair_dim), hidden_dim),
            nn.GELU(),
        )
        self.geometry_proj = nn.Sequential(
            nn.LayerNorm(int(pair_dim)),
            nn.Linear(int(pair_dim), hidden_dim),
            nn.GELU(),
        )
        self.reaction_pair_pool = ReactionConditionedPairAttentionPool(
            query_dim=hidden_dim,
            pair_dim=int(pair_dim),
            attention_dim=hidden_dim,
        )
        self.geometry_pair_pool = ReactionConditionedPairAttentionPool(
            query_dim=hidden_dim,
            pair_dim=int(pair_dim),
            attention_dim=hidden_dim,
        )
        self.corrector_proj = nn.Sequential(
            nn.LayerNorm(self.CORRECTOR_STAT_DIM),
            nn.Linear(self.CORRECTOR_STAT_DIM, hidden_dim),
            nn.GELU(),
        )
        # R, E, their two explicit interactions, z_ER, the live TS residual,
        # and the product-free Corrector summary.
        self.mechanistic_fusion = nn.Sequential(
            nn.LayerNorm(hidden_dim * 7),
            nn.Linear(hidden_dim * 7, hidden_dim),
            nn.GELU(),
        )
        self.set_norm = nn.LayerNorm(hidden_dim)
        self.set_attention = nn.MultiheadAttention(
            hidden_dim,
            num_heads,
            dropout=float(dropout),
            batch_first=True,
        )
        self.ff_norm = nn.LayerNorm(hidden_dim)
        self.ff = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim * 2),
            nn.GELU(),
            nn.Dropout(float(dropout)),
            nn.Linear(hidden_dim * 2, hidden_dim),
        )
        self.readout = nn.Sequential(
            nn.LayerNorm(hidden_dim * 3 + 1),
            nn.Linear(hidden_dim * 3 + 1, hidden_dim),
            nn.GELU(),
            nn.Dropout(float(dropout)),
            nn.Linear(hidden_dim, 1),
        )
        # The readout deliberately keeps its normal Linear initialization.
        # atanh makes tanh(gamma) equal the requested effective initial gate.
        self.gamma = nn.Parameter(
            torch.tensor(float(math.atanh(gate_init_effective)))
        )

    @staticmethod
    def _group_moments(
        values: torch.Tensor,
        inverse: torch.Tensor,
        group_count: int,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        return ZymProGroupContextResidual._group_moments(
            values,
            inverse,
            group_count,
        )

    def forward(
        self,
        *,
        reactant_global: torch.Tensor,
        enzyme_global: torch.Tensor,
        reaction_latent: torch.Tensor,
        geometry_residual: torch.Tensor,
        valid_unordered_pair_mask: torch.Tensor,
        corrector_stats: torch.Tensor,
        local_scores: torch.Tensor,
        group_ids: torch.Tensor,
    ) -> torch.Tensor:
        local_scores = local_scores.reshape(-1)
        group_ids = group_ids.to(device=local_scores.device).long().reshape(-1)
        batch_size = int(local_scores.numel())
        inputs = {
            "reactant_global": reactant_global,
            "enzyme_global": enzyme_global,
            "corrector_stats": corrector_stats,
        }
        for name, value in inputs.items():
            if value.ndim != 2 or int(value.shape[0]) != batch_size:
                raise ValueError(
                    f"RCGI-Set {name} must be rank-2 with batch={batch_size}, "
                    f"got {tuple(value.shape)}"
                )
        if int(corrector_stats.shape[-1]) != self.CORRECTOR_STAT_DIM:
            raise ValueError(
                "RCGI-Set corrector_stats width must be "
                f"{self.CORRECTOR_STAT_DIM}, got {int(corrector_stats.shape[-1])}"
            )
        if int(group_ids.numel()) != batch_size:
            raise ValueError(
                f"RCGI-Set group_ids has {group_ids.numel()} entries for batch={batch_size}"
            )
        if batch_size == 0:
            return torch.zeros_like(local_scores)

        _, inverse = torch.unique(group_ids, sorted=True, return_inverse=True)
        group_count = int(inverse.max().item()) + 1
        reference = local_scores
        r_hidden = self.reactant_proj(
            reactant_global.to(device=reference.device, dtype=reference.dtype)
        )
        e_hidden = self.enzyme_proj(
            enzyme_global.to(device=reference.device, dtype=reference.dtype)
        )
        reaction_pool = self.reaction_pair_pool(
            r_hidden,
            reaction_latent.to(device=reference.device, dtype=reference.dtype),
            valid_unordered_pair_mask,
        )
        geometry_pool = self.geometry_pair_pool(
            r_hidden,
            geometry_residual.to(device=reference.device, dtype=reference.dtype),
            valid_unordered_pair_mask,
        )
        reaction_hidden = self.reaction_proj(
            reaction_pool
        )
        geometry_hidden = self.geometry_proj(
            geometry_pool
        )
        corrector_hidden = self.corrector_proj(
            corrector_stats.to(device=reference.device, dtype=reference.dtype)
        )
        candidate = self.mechanistic_fusion(
            torch.cat(
                [
                    r_hidden,
                    e_hidden,
                    r_hidden * e_hidden,
                    (r_hidden - e_hidden).abs(),
                    reaction_hidden,
                    geometry_hidden,
                    corrector_hidden,
                ],
                dim=-1,
            )
        )

        group_mean, group_scale = self._group_moments(
            candidate,
            inverse,
            group_count,
        )
        relative = (candidate - group_mean) / group_scale.clamp_min(1.0e-3)
        normalized = self.set_norm(relative)
        same_group = group_ids[:, None].eq(group_ids[None, :])
        attended, _ = self.set_attention(
            normalized.unsqueeze(0),
            normalized.unsqueeze(0),
            normalized.unsqueeze(0),
            attn_mask=~same_group,
            need_weights=False,
        )
        attended = attended.squeeze(0)
        set_state = relative + attended
        set_state = set_state + self.ff(self.ff_norm(set_state))

        score_column = local_scores.unsqueeze(-1)
        score_mean, score_scale = self._group_moments(
            score_column,
            inverse,
            group_count,
        )
        score_relative = (score_column - score_mean) / score_scale.clamp_min(1.0e-3)
        raw = self.readout(
            torch.cat(
                [relative, set_state, relative - set_state, score_relative],
                dim=-1,
            )
        ).squeeze(-1)

        bounded = torch.tanh(raw).unsqueeze(-1)
        bounded_mean, _ = self._group_moments(bounded, inverse, group_count)
        # Half the centred tanh range is in [-1, 1].  Scaling by the bounded
        # outer gate therefore preserves the hard residual_limit at all times.
        zero_mean_bounded = 0.5 * (
            bounded.squeeze(-1) - bounded_mean.squeeze(-1)
        )
        gate = torch.tanh(self.gamma).to(device=raw.device, dtype=raw.dtype)
        return self.residual_limit * gate * zero_mean_bounded


class EnzymePriorResidual(nn.Module):
    """Candidate-enzyme-only additive score from ZymPro's own global state."""

    def __init__(
        self,
        *,
        enzyme_global_dim: int,
        hidden_dim: int,
        gate_init: float,
    ) -> None:
        super().__init__()
        hidden = max(int(hidden_dim), 1)
        self.scorer = nn.Sequential(
            nn.LayerNorm(int(enzyme_global_dim)),
            nn.Linear(int(enzyme_global_dim), hidden),
            nn.GELU(),
            nn.Linear(hidden, 1),
        )
        self.gate = nn.Parameter(torch.tensor(float(gate_init)))
        nn.init.zeros_(self.scorer[-1].weight)
        nn.init.zeros_(self.scorer[-1].bias)

    def forward(self, enzyme_global: torch.Tensor) -> torch.Tensor:
        raw_delta = self.scorer(enzyme_global).squeeze(-1)
        return torch.tanh(self.gate).to(dtype=raw_delta.dtype) * raw_delta


class TSFeasibilityHead(nn.Module):
    """Feasibility score for a reactant/enzyme pair.

    When ``source=memory_encoder`` the caller may provide a one-step frozen TS
    denoiser state.  The head only consumes pooled hidden features from that
    state, not teacher-forced TS targets or rollout candidates.
    """

    def __init__(
        self,
        d_model: int,
        d_pair: int,
        dropout: float = 0.0,
        hidden_mult: float = 2.0,
        source: str = "memory",
        arch: str = "mlp",
        num_layers: int = 2,
        num_heads: int = 8,
        pair_bias_max: float = 8.0,
        delta_feature_mode: str = "none",
        delta_pair_gate_init: float = 0.0,
        encoder_feature_mode: str = "absolute",
        encoder_atom_gate_init: float = 1.0,
        encoder_pair_gate_init: float = 1.0,
        encoder_corrector_residual: bool = False,
        encoder_corrector_gate_init: float = 0.1,
        global_residual: bool = False,
        reactant_global_dim: int = 768,
        enzyme_global_dim: int = 1024,
        global_residual_gate_init: float = 0.1,
        global_residual_scale: float = 1.0,
        multiscale_enzyme_global: bool = False,
        multiscale_enzyme_global_gate_init: float = 0.1,
        dual_global_residual: bool = False,
        dual_global_reactant_dim: int = 768,
        dual_global_enzyme_dim: int = 2560,
        dual_global_rank: int = 128,
        dual_global_hidden_dim: int = 128,
        dual_global_gate_init: float = 0.1,
        morgan_enzyme_residual: bool = False,
        morgan_reactant_dim: int = 2048,
        morgan_enzyme_dim: int = 1024,
        morgan_rank: int = 128,
        morgan_hidden_dim: int = 128,
        morgan_gate_init: float = 0.1,
        enzyme_prior_residual: bool = False,
        enzyme_prior_hidden_dim: int = 128,
        enzyme_prior_gate_init: float = 0.1,
        hierarchical_context_residual: bool = False,
        hierarchical_context_meta_dim: int = 6,
        hierarchical_context_hidden_dim: int = 128,
        hierarchical_context_gate_init: float = 0.1,
        component_hierarchy_residual: bool = False,
        component_hierarchy_hidden_dim: int = 64,
        component_hierarchy_gate_init: float = 0.1,
        awsem_global_energy_residual: bool = False,
        awsem_global_energy_hidden_dim: int = 64,
        awsem_global_energy_gate_init: float = 0.1,
        group_context_residual: bool = False,
        group_context_dim: int = 256,
        group_context_num_heads: int = 4,
        group_context_gate_init: float = 0.1,
        group_context_dropout: float | None = None,
        group_context_relative_only: bool = False,
        group_context_residual_limit: float = 0.5,
        rcgi_set_residual: bool = False,
        rcgi_set_hidden_dim: int = 192,
        rcgi_set_num_heads: int = 4,
        rcgi_set_gate_init_effective: float = 0.1,
        rcgi_set_dropout: float | None = None,
        rcgi_set_residual_limit: float = 2.0,
        native_local_pair_evidence_residual: bool = False,
        native_local_pair_evidence_hidden_dim: int = 128,
        native_local_pair_evidence_gate_init_effective: float = 0.1,
        hierarchical_interaction_set_residual: bool = False,
        hierarchical_interaction_set_rank: int = 96,
        hierarchical_interaction_set_global_rank: int = 192,
        hierarchical_interaction_set_hidden_dim: int = 192,
        hierarchical_interaction_set_num_heads: int = 4,
        hierarchical_interaction_set_dropout: float = 0.05,
        hierarchical_interaction_set_inner_limit: float = 2.0,
        hierarchical_interaction_set_inner_temperature: float = 1.0,
        hierarchical_interaction_set_outer_limit: float = 2.0,
        hierarchical_interaction_set_outer_temperature: float = 1.0,
    ) -> None:
        super().__init__()
        arch = str(arch or "mlp").lower()
        arch_aliases = {
            "attention": "pair_bias_attention",
            "self_attention": "pair_bias_attention",
            "pair_attention": "pair_bias_attention",
            "pair_bias_self_attention": "pair_bias_attention",
        }
        arch = arch_aliases.get(arch, arch)
        if arch not in {"mlp", "pair_bias_attention", "candidate_pair_bias_attention"}:
            raise ValueError(f"unsupported TS feasibility arch: {arch}")
        self.arch = arch
        self.candidate_aware = arch == "candidate_pair_bias_attention"
        delta_feature_mode = str(delta_feature_mode or "none").lower()
        delta_feature_aliases = {
            "off": "none",
            "false": "none",
            "0": "none",
            "scalar": "scalar_only",
            "scalars": "scalar_only",
            "scalar_only": "scalar_only",
            "delta_scalar": "scalar_only",
            "pair": "delta_pair_gated",
            "delta_pair": "delta_pair_gated",
            "pair_gated": "delta_pair_gated",
            "delta_pair_gated": "delta_pair_gated",
            "pair_scalar": "delta_pair_scalar",
            "delta_pair_scalar": "delta_pair_scalar",
            "delta_pair_plus_scalar": "delta_pair_scalar",
            "pair_plus_scalar": "delta_pair_scalar",
        }
        delta_feature_mode = delta_feature_aliases.get(delta_feature_mode, delta_feature_mode)
        if delta_feature_mode not in {"none", "scalar_only", "delta_pair_gated", "delta_pair_scalar"}:
            raise ValueError(f"unsupported TS feasibility delta_feature_mode: {delta_feature_mode}")
        self.delta_feature_mode = delta_feature_mode
        self.delta_scalar_enabled = delta_feature_mode in {"scalar_only", "delta_pair_scalar"}
        self.delta_pair_enabled = delta_feature_mode in {"delta_pair_gated", "delta_pair_scalar"}
        source = str(source or "memory").lower()
        aliases = {
            "init": "memory",
            "initial": "memory",
            "memory+encoder": "memory_encoder",
            "encoder_memory": "memory_encoder",
            "ts_encoder": "memory_encoder",
        }
        source = aliases.get(source, source)
        if source not in {"memory", "memory_encoder"}:
            raise ValueError(f"unsupported TS feasibility source: {source}")
        self.source = source
        self.use_encoder_state = source == "memory_encoder"
        encoder_feature_mode = str(encoder_feature_mode or "absolute").lower()
        encoder_feature_aliases = {
            "hidden": "absolute",
            "raw": "absolute",
            "delta": "residual",
            "hidden_residual": "residual",
        }
        encoder_feature_mode = encoder_feature_aliases.get(encoder_feature_mode, encoder_feature_mode)
        if encoder_feature_mode not in {"absolute", "residual", "residual_add"}:
            raise ValueError(f"unsupported TS feasibility encoder feature mode: {encoder_feature_mode}")
        self.encoder_feature_mode = encoder_feature_mode
        self.encoder_atom_gate = (
            nn.Parameter(torch.tensor(float(encoder_atom_gate_init)))
            if self.use_encoder_state and encoder_feature_mode in {"residual", "residual_add"}
            else None
        )
        self.encoder_pair_gate = (
            nn.Parameter(torch.tensor(float(encoder_pair_gate_init)))
            if self.use_encoder_state and encoder_feature_mode in {"residual", "residual_add"}
            else None
        )
        self.encoder_corrector_residual = bool(encoder_corrector_residual)
        if self.encoder_corrector_residual and (
            not self.use_encoder_state or self.encoder_feature_mode != "residual_add"
        ):
            raise ValueError(
                "encoder_corrector_residual requires source='memory_encoder' "
                "and encoder_feature_mode='residual_add'"
            )
        self.encoder_corrector_gate = (
            nn.Parameter(torch.tensor(float(encoder_corrector_gate_init)))
            if self.encoder_corrector_residual
            else None
        )
        self.encoder_corrector_pair_proj = (
            nn.Sequential(
                nn.Linear(3, int(d_pair)),
                nn.GELU(),
                nn.Linear(int(d_pair), int(d_pair)),
            )
            if self.encoder_corrector_residual
            else None
        )
        if self.encoder_corrector_pair_proj is not None:
            nn.init.zeros_(self.encoder_corrector_pair_proj[-1].weight)
            nn.init.zeros_(self.encoder_corrector_pair_proj[-1].bias)
        self.global_residual = bool(global_residual)
        self.multiscale_enzyme_global = bool(multiscale_enzyme_global)
        if self.multiscale_enzyme_global and not self.global_residual:
            raise ValueError(
                "multiscale_enzyme_global requires global_residual=true"
            )
        self.global_residual_scale = float(global_residual_scale)
        self.global_residual_gate = (
            nn.Parameter(torch.tensor(float(global_residual_gate_init)))
            if self.global_residual
            else None
        )
        self.reactant_global_proj = None
        self.enzyme_global_proj = None
        self.enzyme_active_global_proj = None
        self.enzyme_binding_global_proj = None
        self.enzyme_active_global_gate = None
        self.enzyme_binding_global_gate = None
        self.global_cross_context_proj = None
        self.global_ts_context_proj = None
        self.global_interaction_head = None
        if self.global_residual:
            self.reactant_global_proj = nn.Sequential(
                nn.LayerNorm(int(reactant_global_dim)),
                nn.Linear(int(reactant_global_dim), int(d_model)),
                nn.GELU(),
            )
            self.enzyme_global_proj = nn.Sequential(
                nn.LayerNorm(int(enzyme_global_dim)),
                nn.Linear(int(enzyme_global_dim), int(d_model)),
                nn.GELU(),
            )
            if self.multiscale_enzyme_global:
                self.enzyme_active_global_proj = nn.Sequential(
                    nn.LayerNorm(int(enzyme_global_dim)),
                    nn.Linear(int(enzyme_global_dim), int(d_model)),
                    nn.GELU(),
                )
                self.enzyme_binding_global_proj = nn.Sequential(
                    nn.LayerNorm(int(enzyme_global_dim)),
                    nn.Linear(int(enzyme_global_dim), int(d_model)),
                    nn.GELU(),
                )
                self.enzyme_active_global_gate = nn.Parameter(
                    torch.tensor(float(multiscale_enzyme_global_gate_init))
                )
                self.enzyme_binding_global_gate = nn.Parameter(
                    torch.tensor(float(multiscale_enzyme_global_gate_init))
                )
            self.global_cross_context_proj = nn.Sequential(
                nn.LayerNorm(int(d_pair)),
                nn.Linear(int(d_pair), int(d_model)),
                nn.GELU(),
            )
            self.global_ts_context_proj = nn.Sequential(
                nn.LayerNorm(int(d_pair)),
                nn.Linear(int(d_pair), int(d_model)),
                nn.GELU(),
            )
            self.global_interaction_head = nn.Sequential(
                nn.LayerNorm(int(d_model) * 6),
                nn.Linear(int(d_model) * 6, int(d_model)),
                nn.GELU(),
                nn.Dropout(float(dropout)),
                nn.Linear(int(d_model), 1),
            )
            # The new native-global branch starts as a true additive no-op,
            # preserving a loaded discriminator while allowing the output
            # layer to learn immediately.
            nn.init.zeros_(self.global_interaction_head[-1].weight)
            nn.init.zeros_(self.global_interaction_head[-1].bias)
        self.dual_global_residual = bool(dual_global_residual)
        self.dual_global_reactant_proj = None
        self.dual_global_enzyme_proj = None
        self.dual_global_interaction_head = None
        self.dual_global_gate = None
        if self.dual_global_residual:
            rank = max(int(dual_global_rank), 1)
            hidden = max(int(dual_global_hidden_dim), 1)
            self.dual_global_reactant_proj = nn.Sequential(
                nn.LayerNorm(int(dual_global_reactant_dim)),
                nn.Linear(int(dual_global_reactant_dim), rank, bias=False),
                nn.GELU(),
            )
            self.dual_global_enzyme_proj = nn.Sequential(
                nn.LayerNorm(int(dual_global_enzyme_dim)),
                nn.Linear(int(dual_global_enzyme_dim), rank, bias=False),
                nn.GELU(),
            )
            self.dual_global_interaction_head = nn.Sequential(
                nn.LayerNorm(rank * 4),
                nn.Linear(rank * 4, hidden),
                nn.GELU(),
                nn.Dropout(float(dropout)),
                nn.Linear(hidden, 1),
            )
            self.dual_global_gate = nn.Parameter(
                torch.tensor(float(dual_global_gate_init))
            )
            nn.init.zeros_(self.dual_global_interaction_head[-1].weight)
            nn.init.zeros_(self.dual_global_interaction_head[-1].bias)
        self.morgan_enzyme_residual = bool(morgan_enzyme_residual)
        self.morgan_reactant_proj = None
        self.morgan_enzyme_proj = None
        self.morgan_interaction_head = None
        self.morgan_gate = None
        if self.morgan_enzyme_residual:
            rank = max(int(morgan_rank), 1)
            hidden = max(int(morgan_hidden_dim), 1)
            self.morgan_reactant_proj = nn.Sequential(
                nn.LayerNorm(int(morgan_reactant_dim)),
                nn.Linear(int(morgan_reactant_dim), rank, bias=False),
                nn.GELU(),
            )
            self.morgan_enzyme_proj = nn.Sequential(
                nn.LayerNorm(int(morgan_enzyme_dim)),
                nn.Linear(int(morgan_enzyme_dim), rank, bias=False),
                nn.GELU(),
            )
            self.morgan_interaction_head = nn.Sequential(
                nn.LayerNorm(rank * 4),
                nn.Linear(rank * 4, hidden),
                nn.GELU(),
                nn.Dropout(float(dropout)),
                nn.Linear(hidden, 1),
            )
            self.morgan_gate = nn.Parameter(torch.tensor(float(morgan_gate_init)))
            nn.init.zeros_(self.morgan_interaction_head[-1].weight)
            nn.init.zeros_(self.morgan_interaction_head[-1].bias)
        self.enzyme_prior_residual = bool(enzyme_prior_residual)
        self.enzyme_prior = (
            EnzymePriorResidual(
                enzyme_global_dim=int(enzyme_global_dim),
                hidden_dim=int(enzyme_prior_hidden_dim),
                gate_init=float(enzyme_prior_gate_init),
            )
            if self.enzyme_prior_residual
            else None
        )
        self.hierarchical_context_residual = bool(hierarchical_context_residual)
        if self.hierarchical_context_residual and not self.global_residual:
            raise ValueError(
                "hierarchical_context_residual reuses the native global projections "
                "and requires global_residual=true"
            )
        self.hierarchical_context_meta_proj = None
        self.hierarchical_context_head = None
        self.hierarchical_context_gate = None
        if self.hierarchical_context_residual:
            self.hierarchical_context_meta_proj = nn.Sequential(
                nn.LayerNorm(int(hierarchical_context_meta_dim)),
                nn.Linear(int(hierarchical_context_meta_dim), int(d_model)),
                nn.GELU(),
            )
            context_hidden = max(int(hierarchical_context_hidden_dim), 1)
            self.hierarchical_context_head = nn.Sequential(
                nn.LayerNorm(int(d_model) * 4),
                nn.Linear(int(d_model) * 4, context_hidden),
                nn.GELU(),
                nn.Dropout(float(dropout)),
                nn.Linear(context_hidden, 1),
            )
            self.hierarchical_context_gate = nn.Parameter(
                torch.tensor(float(hierarchical_context_gate_init))
            )
            nn.init.zeros_(self.hierarchical_context_head[-1].weight)
            nn.init.zeros_(self.hierarchical_context_head[-1].bias)
        self.component_hierarchy_residual = bool(component_hierarchy_residual)
        self.component_hierarchy_head = None
        self.component_hierarchy_gate = None
        if self.component_hierarchy_residual:
            component_hidden = max(int(component_hierarchy_hidden_dim), 1)
            self.component_hierarchy_head = nn.Sequential(
                nn.LayerNorm(int(d_model) * 4 + 3),
                nn.Linear(int(d_model) * 4 + 3, component_hidden),
                nn.GELU(),
                nn.Dropout(float(dropout)),
                nn.Linear(component_hidden, 1),
            )
            self.component_hierarchy_gate = nn.Parameter(
                torch.tensor(float(component_hierarchy_gate_init))
            )
            nn.init.zeros_(self.component_hierarchy_head[-1].weight)
            nn.init.zeros_(self.component_hierarchy_head[-1].bias)
        self.awsem_global_energy_residual = bool(awsem_global_energy_residual)
        self.awsem_global_energy_proj = None
        self.awsem_global_energy_head = None
        self.awsem_global_energy_gate = None
        if self.awsem_global_energy_residual:
            energy_hidden = max(int(awsem_global_energy_hidden_dim), 1)
            self.awsem_global_energy_proj = nn.Sequential(
                nn.Linear(3, int(d_model)),
                nn.LayerNorm(int(d_model)),
                nn.GELU(),
            )
            self.awsem_global_energy_head = nn.Sequential(
                nn.LayerNorm(int(d_model) * 4),
                nn.Linear(int(d_model) * 4, energy_hidden),
                nn.GELU(),
                nn.Dropout(float(dropout)),
                nn.Linear(energy_hidden, 1),
            )
            self.awsem_global_energy_gate = nn.Parameter(
                torch.tensor(float(awsem_global_energy_gate_init))
            )
            nn.init.zeros_(self.awsem_global_energy_head[-1].weight)
            nn.init.zeros_(self.awsem_global_energy_head[-1].bias)
        if self.arch in {"pair_bias_attention", "candidate_pair_bias_attention"}:
            self.cls_token = nn.Parameter(torch.zeros(1, 1, int(d_model)))
            self.token_type = nn.Embedding(3, int(d_model))
            self.attn_layers = nn.ModuleList(
                [
                    PairBiasAttentionBlock(
                        d_model=int(d_model),
                        d_pair=int(d_pair),
                        num_heads=int(num_heads),
                        dropout=float(dropout),
                        hidden_mult=float(hidden_mult),
                        pair_bias_max=float(pair_bias_max),
                    )
                    for _ in range(max(int(num_layers), 1))
                ]
            )
            self.candidate_pair_proj = (
                nn.Sequential(nn.LayerNorm(4), nn.Linear(4, int(d_pair)), nn.GELU(), nn.Linear(int(d_pair), int(d_pair)))
                if self.candidate_aware
                else None
            )
            self.delta_pair_gate = nn.Parameter(torch.tensor(float(delta_pair_gate_init))) if self.delta_pair_enabled else None
            self.delta_pair_proj = (
                nn.Sequential(nn.LayerNorm(2), nn.Linear(2, int(d_pair)), nn.GELU(), nn.Linear(int(d_pair), int(d_pair)))
                if self.delta_pair_enabled
                else None
            )
            # Candidate-aware discrimination can consume rollout-derived,
            # target-free scalar features such as selector score, consistency,
            # and MDS stress in addition to distance statistics.
            self.candidate_scalar_dim = 16 if self.candidate_aware else 0
            in_dim = int(d_model) * 4 + 2
            in_dim += self.candidate_scalar_dim
            if self.use_encoder_state and self.encoder_feature_mode != "residual_add":
                in_dim += int(d_model) + int(d_pair)
        else:
            in_dim = int(d_model) * 2 + int(d_pair) * 3 + 2
            if self.use_encoder_state and self.encoder_feature_mode != "residual_add":
                in_dim += int(d_model) + int(d_pair)
        hidden = max(int(d_model), int(round(float(d_model) * float(hidden_mult))))
        self.net = nn.Sequential(
            nn.LayerNorm(in_dim),
            nn.Linear(in_dim, hidden),
            nn.GELU(),
            nn.Dropout(float(dropout)),
            nn.Linear(hidden, hidden // 2 if hidden >= 2 else hidden),
            nn.GELU(),
            nn.Dropout(float(dropout)),
            nn.Linear(hidden // 2 if hidden >= 2 else hidden, 1),
        )
        self.group_context_residual = bool(group_context_residual)
        self.group_context_scorer = (
            ZymProGroupContextResidual(
                input_dim=in_dim,
                hidden_dim=int(group_context_dim),
                num_heads=int(group_context_num_heads),
                dropout=(
                    float(dropout)
                    if group_context_dropout is None
                    else float(group_context_dropout)
                ),
                gate_init=float(group_context_gate_init),
                relative_only=bool(group_context_relative_only),
                residual_limit=float(group_context_residual_limit),
            )
            if self.group_context_residual
            else None
        )
        self.rcgi_set_residual = bool(rcgi_set_residual)
        self.rcgi_set_scorer = (
            ZymProRCGISetResidual(
                reactant_global_dim=int(reactant_global_dim),
                enzyme_global_dim=int(enzyme_global_dim),
                pair_dim=int(d_pair),
                hidden_dim=int(rcgi_set_hidden_dim),
                num_heads=int(rcgi_set_num_heads),
                dropout=(
                    float(dropout)
                    if rcgi_set_dropout is None
                    else float(rcgi_set_dropout)
                ),
                gate_init_effective=float(rcgi_set_gate_init_effective),
                residual_limit=float(rcgi_set_residual_limit),
            )
            if self.rcgi_set_residual
            else None
        )
        self.native_local_pair_evidence_residual = bool(
            native_local_pair_evidence_residual
        )
        self.native_local_pair_evidence_scorer = (
            NativeLocalPairEvidenceResidual(
                d_model=int(d_model),
                d_pair=int(d_pair),
                hidden_dim=int(native_local_pair_evidence_hidden_dim),
                dropout=float(dropout),
                gate_init_effective=float(
                    native_local_pair_evidence_gate_init_effective
                ),
            )
            if self.native_local_pair_evidence_residual
            else None
        )
        self.hierarchical_interaction_set_residual = bool(
            hierarchical_interaction_set_residual
        )
        self.hierarchical_interaction_set_scorer = (
            HierarchicalInteractionSetScorer(
                rank=int(hierarchical_interaction_set_rank),
                global_rank=int(hierarchical_interaction_set_global_rank),
                hidden_dim=int(hierarchical_interaction_set_hidden_dim),
                num_heads=int(hierarchical_interaction_set_num_heads),
                dropout=float(hierarchical_interaction_set_dropout),
                residual_limit=float(hierarchical_interaction_set_inner_limit),
                temperature=float(hierarchical_interaction_set_inner_temperature),
            )
            if self.hierarchical_interaction_set_residual
            else None
        )
        self.hierarchical_interaction_set_outer_limit = float(
            hierarchical_interaction_set_outer_limit
        )
        self.hierarchical_interaction_set_outer_temperature = float(
            hierarchical_interaction_set_outer_temperature
        )
        if self.hierarchical_interaction_set_residual and (
            self.hierarchical_interaction_set_outer_limit <= 0.0
            or self.hierarchical_interaction_set_outer_temperature <= 0.0
        ):
            raise ValueError(
                "hierarchical interaction set outer limit/temperature must be positive"
            )
        self.delta_scalar_net = None
        if self.delta_scalar_enabled:
            delta_hidden = max(32, min(int(d_model), hidden // 2 if hidden >= 2 else hidden))
            self.delta_scalar_net = nn.Sequential(
                nn.LayerNorm(4),
                nn.Linear(4, delta_hidden),
                nn.GELU(),
                nn.Dropout(float(dropout)),
                nn.Linear(delta_hidden, 1),
            )
            nn.init.zeros_(self.delta_scalar_net[-1].weight)
            nn.init.zeros_(self.delta_scalar_net[-1].bias)
        self.last_branch_diagnostics: dict[str, torch.Tensor] = {}

    @staticmethod
    def _masked_mean(values: torch.Tensor, mask: torch.Tensor, dims: tuple[int, ...]) -> torch.Tensor:
        weights = mask.to(device=values.device, dtype=values.dtype)
        if values.ndim == weights.ndim + 1:
            weights = weights.unsqueeze(-1)
        num = (values * weights).sum(dim=dims)
        denom = mask.to(device=values.device, dtype=values.dtype).sum(dim=dims, keepdim=False).clamp_min(1.0)
        while denom.ndim < num.ndim:
            denom = denom.unsqueeze(-1)
        return num / denom

    @staticmethod
    def _masked_pair_scalar_mean(values: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        weights = mask.to(device=values.device, dtype=values.dtype)
        denom = weights.sum(dim=(1, 2)).clamp_min(1.0)
        return (values * weights).sum(dim=(1, 2)) / denom

    def _candidate_pair_features(
        self,
        memory: dict[str, torch.Tensor],
        encoder_out: dict[str, torch.Tensor] | None,
        batch: dict[str, torch.Tensor] | None,
    ) -> tuple[torch.Tensor | None, torch.Tensor | None]:
        if not self.candidate_aware:
            return None, None
        r0 = memory["R0"]
        bsz, n_atom, _ = r0.shape
        valid_pair = make_offdiag_mask(memory["R_atom_mask"]).to(device=r0.device)
        zero_pair = r0.new_zeros((bsz, n_atom, n_atom, 4))
        zero_scalar = r0.new_zeros((bsz, self.candidate_scalar_dim))
        if batch is None or "D_R" not in batch:
            return zero_pair, zero_scalar
        encoder = encoder_out or {}
        candidate = None
        if "ts_candidate_D_hat" in batch:
            candidate = batch["ts_candidate_D_hat"]
        elif "ts_candidate_D_hat" in encoder:
            candidate = encoder["ts_candidate_D_hat"]
        if candidate is None:
            return zero_pair, zero_scalar
        d_hat = candidate.to(device=r0.device, dtype=r0.dtype)[:, :n_atom, :n_atom]
        d_r = batch["D_R"].to(device=r0.device, dtype=r0.dtype)[:, :n_atom, :n_atom]
        d_hat = torch.nan_to_num(0.5 * (d_hat + d_hat.transpose(1, 2)), nan=0.0, posinf=0.0, neginf=0.0)
        d_r = torch.nan_to_num(0.5 * (d_r + d_r.transpose(1, 2)), nan=0.0, posinf=0.0, neginf=0.0)
        delta = symmetrize_zero_diagonal(d_hat - d_r)
        abs_delta = delta.abs()
        candidate_pair = torch.stack([d_hat, d_r, delta, abs_delta], dim=-1)
        candidate_pair = candidate_pair * valid_pair.to(dtype=r0.dtype).unsqueeze(-1)
        mean_abs = self._masked_pair_scalar_mean(abs_delta, valid_pair)
        rms_abs = self._masked_pair_scalar_mean(delta.pow(2), valid_pair).clamp_min(0.0).sqrt()
        max_abs = abs_delta.masked_fill(~valid_pair, 0.0).amax(dim=(1, 2))
        mean_hat = self._masked_pair_scalar_mean(d_hat, valid_pair)
        mean_ref = self._masked_pair_scalar_mean(d_r, valid_pair)
        local_mask = valid_pair & (d_r <= 0.8)
        local_abs = self._masked_pair_scalar_mean(abs_delta, local_mask)
        if "delta_hat_0" in encoder:
            raw_delta = encoder["delta_hat_0"].to(device=r0.device, dtype=r0.dtype)[:, :n_atom, :n_atom]
            raw_delta_abs = self._masked_pair_scalar_mean(raw_delta.abs(), valid_pair)
        else:
            raw_delta_abs = mean_abs * 0.0
        if "quality_pred" in encoder:
            quality = encoder["quality_pred"].to(device=r0.device, dtype=r0.dtype).reshape(-1)
            if quality.shape[0] != bsz:
                quality = mean_abs * 0.0
        else:
            quality = mean_abs * 0.0
        base_scalars = torch.stack(
            [mean_abs, rms_abs, max_abs, mean_hat, mean_ref, local_abs, raw_delta_abs, quality],
            dim=-1,
        )
        extra_scalars = self._candidate_extra_scalars(batch, encoder, bsz, r0)
        scalars = torch.cat([base_scalars, extra_scalars], dim=-1)
        return candidate_pair, scalars

    def _delta_features(
        self,
        memory: dict[str, torch.Tensor],
        batch: dict[str, torch.Tensor] | None,
    ) -> tuple[torch.Tensor | None, torch.Tensor | None]:
        if not (self.delta_pair_enabled or self.delta_scalar_enabled):
            return None, None
        r0 = memory["R0"]
        bsz, n_atom, _ = r0.shape
        zero_pair = r0.new_zeros((bsz, n_atom, n_atom, 2)) if self.delta_pair_enabled else None
        zero_scalar = r0.new_zeros((bsz, 4)) if self.delta_scalar_enabled else None
        if batch is None or "D_R" not in batch or "ts_candidate_D_hat" not in batch:
            return zero_pair, zero_scalar
        valid_pair = make_offdiag_mask(memory["R_atom_mask"]).to(device=r0.device)
        d_hat = batch["ts_candidate_D_hat"].to(device=r0.device, dtype=r0.dtype)[:, :n_atom, :n_atom]
        d_r = batch["D_R"].to(device=r0.device, dtype=r0.dtype)[:, :n_atom, :n_atom]
        d_hat = torch.nan_to_num(0.5 * (d_hat + d_hat.transpose(1, 2)), nan=0.0, posinf=0.0, neginf=0.0)
        d_r = torch.nan_to_num(0.5 * (d_r + d_r.transpose(1, 2)), nan=0.0, posinf=0.0, neginf=0.0)
        delta = symmetrize_zero_diagonal(d_hat - d_r)
        abs_delta = delta.abs()
        delta_pair = None
        if self.delta_pair_enabled:
            delta_pair = torch.stack([delta, abs_delta], dim=-1)
            delta_pair = delta_pair * valid_pair.to(dtype=r0.dtype).unsqueeze(-1)
        delta_scalars = None
        if self.delta_scalar_enabled:
            mean_abs = self._masked_pair_scalar_mean(abs_delta, valid_pair)
            rms_delta = self._masked_pair_scalar_mean(delta.pow(2), valid_pair).clamp_min(0.0).sqrt()
            max_abs = abs_delta.masked_fill(~valid_pair, 0.0).amax(dim=(1, 2))
            local_mask = valid_pair & (d_r <= 0.8)
            local_abs = self._masked_pair_scalar_mean(abs_delta, local_mask)
            delta_scalars = torch.stack([mean_abs, rms_delta, max_abs, local_abs], dim=-1)
        return delta_pair, delta_scalars

    @staticmethod
    def _candidate_extra_scalars(
        batch: dict[str, torch.Tensor],
        encoder: dict[str, torch.Tensor],
        bsz: int,
        reference: torch.Tensor,
    ) -> torch.Tensor:
        device = reference.device
        dtype = reference.dtype
        width = 8
        if "ts_candidate_scalar_features" in batch:
            raw = batch["ts_candidate_scalar_features"].to(device=device, dtype=dtype)
        elif "ts_candidate_scalar_features" in encoder:
            raw = encoder["ts_candidate_scalar_features"].to(device=device, dtype=dtype)
        else:
            columns: list[torch.Tensor] = []
            for key in (
                "ts_candidate_geometry_score",
                "ts_candidate_selector_score",
                "ts_candidate_consistency",
                "ts_candidate_stress",
                "ts_candidate_confidence",
                "ts_candidate_mds_stress",
                "ts_candidate_local_consistency",
                "ts_candidate_rollout_score",
            ):
                value = batch.get(key, encoder.get(key))
                if value is None:
                    continue
                tensor = value.to(device=device, dtype=dtype)
                if tensor.ndim == 0:
                    tensor = tensor.expand(bsz)
                tensor = tensor.reshape(tensor.shape[0], -1)
                if tensor.shape[0] != bsz:
                    continue
                columns.append(tensor[:, :1])
            if not columns:
                return reference.new_zeros((bsz, width))
            raw = torch.cat(columns, dim=-1)
        if raw.ndim == 1:
            raw = raw[:, None]
        raw = raw.reshape(raw.shape[0], -1)
        if raw.shape[0] != bsz:
            return reference.new_zeros((bsz, width))
        raw = torch.nan_to_num(raw[:, :width], nan=0.0, posinf=0.0, neginf=0.0)
        if raw.shape[1] < width:
            pad = reference.new_zeros((bsz, width - raw.shape[1]))
            raw = torch.cat([raw, pad], dim=-1)
        return raw

    def _encoder_state_features(
        self,
        encoder_out: dict[str, torch.Tensor] | None,
        r_mask: torch.Tensor,
        r_pair_mask: torch.Tensor,
        r_base: torch.Tensor,
        rr_base: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if encoder_out is None or "R_TS_final" not in encoder_out or "H_T" not in encoder_out:
            return (
                r_base.new_zeros((r_base.shape[0], r_base.shape[-1])),
                rr_base.new_zeros((rr_base.shape[0], rr_base.shape[-1])),
            )
        final_r_values = encoder_out["R_TS_final"].to(device=r_base.device, dtype=r_base.dtype)
        final_pair_values = encoder_out["H_T"].to(device=rr_base.device, dtype=rr_base.dtype)
        if self.encoder_feature_mode == "residual":
            if "H_T_initial" not in encoder_out:
                raise RuntimeError("TS encoder residual features require encoder_out['H_T_initial']")
            final_r_values = final_r_values - r_base
            pair_initial = encoder_out["H_T_initial"].to(device=rr_base.device, dtype=rr_base.dtype)
            final_pair_values = final_pair_values - pair_initial
        final_r = self._masked_mean(
            final_r_values,
            r_mask,
            (1,),
        )
        final_pair = self._masked_mean(
            final_pair_values,
            r_pair_mask,
            (1, 2),
        )
        if self.encoder_atom_gate is not None:
            final_r = final_r * self.encoder_atom_gate.to(device=final_r.device, dtype=final_r.dtype)
        if self.encoder_pair_gate is not None:
            final_pair = final_pair * self.encoder_pair_gate.to(device=final_pair.device, dtype=final_pair.dtype)
        return final_r, final_pair

    def _residual_add_memory(
        self,
        memory: dict[str, torch.Tensor],
        encoder_out: dict[str, torch.Tensor] | None,
    ) -> dict[str, torch.Tensor]:
        """Fuse the TS encoder as an explicit residual over base E+R memory."""
        if encoder_out is None or "R_TS_final" not in encoder_out or "H_T" not in encoder_out:
            raise RuntimeError(
                "TS encoder residual-add fusion requires R_TS_final and H_T"
            )
        if "H_T_initial" not in encoder_out:
            raise RuntimeError(
                "TS encoder residual-add fusion requires H_T_initial"
            )
        if self.encoder_atom_gate is None or self.encoder_pair_gate is None:
            raise RuntimeError("TS encoder residual-add fusion gates are not initialized")

        r_base = memory["R0"]
        rr_base = memory["B_RR0"]
        r_final = encoder_out["R_TS_final"].to(device=r_base.device, dtype=r_base.dtype)
        pair_final = encoder_out["H_T"].to(device=rr_base.device, dtype=rr_base.dtype)
        pair_initial = encoder_out["H_T_initial"].to(
            device=rr_base.device,
            dtype=rr_base.dtype,
        )
        atom_gate = self.encoder_atom_gate.to(device=r_base.device, dtype=r_base.dtype)
        pair_gate = self.encoder_pair_gate.to(device=rr_base.device, dtype=rr_base.dtype)
        r_mask = memory["R_atom_mask"].bool()
        pair_mask = r_mask[:, :, None] & r_mask[:, None, :]

        fused = dict(memory)
        fused["R0"] = (
            r_base + atom_gate * (r_final - r_base)
        ) * r_mask.unsqueeze(-1).to(dtype=r_base.dtype)
        fused_pair = rr_base + pair_gate * (pair_final - pair_initial)
        if self.encoder_corrector_residual:
            if (
                self.encoder_corrector_gate is None
                or self.encoder_corrector_pair_proj is None
            ):
                raise RuntimeError("Corrector residual fusion was not initialized")
            if (
                "path_corrector_delta_draft" not in encoder_out
                or "path_corrector_delta_corrected" not in encoder_out
            ):
                raise RuntimeError(
                    "Corrector residual fusion requires product-free draft and "
                    "corrected pair residuals"
                )
            draft = encoder_out["path_corrector_delta_draft"].to(
                device=rr_base.device,
                dtype=rr_base.dtype,
            )
            corrected = encoder_out["path_corrector_delta_corrected"].to(
                device=rr_base.device,
                dtype=rr_base.dtype,
            )
            correction = corrected - draft
            corrector_feature = torch.stack(
                [draft, corrected, correction],
                dim=-1,
            )
            corrector_update = self.encoder_corrector_pair_proj(corrector_feature)
            corrector_gate = self.encoder_corrector_gate.to(
                device=rr_base.device,
                dtype=rr_base.dtype,
            )
            fused_pair = fused_pair + corrector_gate * corrector_update
        fused["B_RR0"] = symmetrize_pair(fused_pair) * pair_mask.unsqueeze(-1).to(
            dtype=rr_base.dtype
        )
        return fused

    def _attention_forward(
        self,
        memory: dict[str, torch.Tensor],
        encoder_out: dict[str, torch.Tensor] | None = None,
        batch: dict[str, torch.Tensor] | None = None,
        *,
        return_features: bool = False,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        r_mask = memory["R_atom_mask"].bool()
        e_mask = memory["E_pocket_mask"].bool()
        r0 = memory["R0"]
        e0 = memory["E_cond"].to(device=r0.device, dtype=r0.dtype)
        bsz, n_atom, d_model = r0.shape
        n_enzyme = e0.shape[1]
        cls = self.cls_token.to(device=r0.device, dtype=r0.dtype).expand(bsz, -1, -1)
        cls = cls + self.token_type.weight[0].to(device=r0.device, dtype=r0.dtype).view(1, 1, -1)
        r_tokens = r0 + self.token_type.weight[1].to(device=r0.device, dtype=r0.dtype).view(1, 1, -1)
        e_tokens = e0 + self.token_type.weight[2].to(device=r0.device, dtype=r0.dtype).view(1, 1, -1)
        tokens = torch.cat([cls, r_tokens, e_tokens], dim=1)
        cls_mask = torch.ones((bsz, 1), device=r0.device, dtype=torch.bool)
        token_mask = torch.cat([cls_mask, r_mask.to(device=r0.device), e_mask.to(device=r0.device)], dim=1)
        pair = r0.new_zeros((bsz, 1 + n_atom + n_enzyme, 1 + n_atom + n_enzyme, memory["B_RR0"].shape[-1]))
        rr_pair = memory["B_RR0"].to(device=r0.device, dtype=r0.dtype)
        candidate_scalars = None
        candidate_pair, candidate_scalars = self._candidate_pair_features(memory, encoder_out, batch)
        if candidate_pair is not None and self.candidate_pair_proj is not None:
            rr_pair = rr_pair + symmetrize_pair(self.candidate_pair_proj(candidate_pair.to(dtype=r0.dtype)))
        delta_pair, delta_scalars = self._delta_features(memory, batch)
        if delta_pair is not None and self.delta_pair_proj is not None and self.delta_pair_gate is not None:
            gate = self.delta_pair_gate.to(device=r0.device, dtype=r0.dtype)
            rr_pair = rr_pair + gate * symmetrize_pair(self.delta_pair_proj(delta_pair.to(dtype=r0.dtype)))
        pair[:, 1 : 1 + n_atom, 1 : 1 + n_atom] = rr_pair
        pair[:, 1 + n_atom :, 1 + n_atom :] = memory["B_EE0"].to(device=r0.device, dtype=r0.dtype)
        pair[:, 1 : 1 + n_atom, 1 + n_atom :] = memory["B_RE0"].to(device=r0.device, dtype=r0.dtype)
        b_er = memory.get("B_ER0")
        if b_er is None:
            b_er = memory["B_RE0"].transpose(1, 2)
        pair[:, 1 + n_atom :, 1 : 1 + n_atom] = b_er.to(device=r0.device, dtype=r0.dtype)
        h = tokens * token_mask.to(dtype=tokens.dtype).unsqueeze(-1)
        for layer in self.attn_layers:
            h = layer(h, pair, token_mask)
        cls_pool = h[:, 0]
        r_pool = self._masked_mean(h[:, 1 : 1 + n_atom], r_mask, (1,))
        e_pool = self._masked_mean(h[:, 1 + n_atom :], e_mask, (1,))
        has_enzyme = memory.get("has_enzyme")
        if has_enzyme is None:
            has_enzyme_f = e_mask.any(dim=1).to(device=r0.device, dtype=r0.dtype)
        else:
            has_enzyme_f = has_enzyme.to(device=r0.device, dtype=r0.dtype)
        atom_frac = reactant_atom_count_feature(r_mask, dtype=r0.dtype)
        feature_parts = [
            cls_pool,
            r_pool,
            e_pool,
            (r_pool - e_pool).abs(),
            has_enzyme_f.unsqueeze(-1),
            atom_frac.unsqueeze(-1),
            candidate_scalars if candidate_scalars is not None else r0.new_zeros((bsz, self.candidate_scalar_dim)),
        ]
        if self.use_encoder_state and self.encoder_feature_mode != "residual_add":
            r_pair_mask = r_mask[:, :, None] & r_mask[:, None, :]
            final_r, final_pair = self._encoder_state_features(
                encoder_out,
                r_mask,
                r_pair_mask,
                memory["R0"],
                memory["B_RR0"],
            )
            feature_parts.extend([final_r, final_pair])
        features = torch.cat(feature_parts, dim=-1)
        logit = self.net(features).squeeze(-1)
        if delta_scalars is not None and self.delta_scalar_net is not None:
            logit = logit + self.delta_scalar_net(delta_scalars.to(dtype=r0.dtype)).squeeze(-1)
        if return_features:
            return logit, features
        return logit

    def _group_context_update(
        self,
        candidate_features: torch.Tensor,
        local_scores: torch.Tensor,
        batch: dict[str, torch.Tensor] | None,
    ) -> torch.Tensor:
        if not self.group_context_residual:
            return torch.zeros_like(local_scores)
        if self.group_context_scorer is None:
            raise RuntimeError("group-context residual is not initialized")
        if batch is None or "ts_contrastive_group_id" not in batch:
            raise KeyError(
                "group-context TS feasibility scoring requires "
                "ts_contrastive_group_id"
            )
        return self.group_context_scorer(
            candidate_features,
            local_scores,
            batch["ts_contrastive_group_id"],
        )

    def _rcgi_set_update(
        self,
        memory: dict[str, torch.Tensor],
        encoder_out: dict[str, torch.Tensor] | None,
        batch: dict[str, torch.Tensor] | None,
        local_scores: torch.Tensor,
    ) -> torch.Tensor:
        if not self.rcgi_set_residual:
            return torch.zeros_like(local_scores)
        if self.rcgi_set_scorer is None:
            raise RuntimeError("RCGI-Set residual is not initialized")
        if batch is None:
            raise KeyError("RCGI-Set scoring requires a compatibility batch")
        required_batch = (
            "R_global_rep",
            "E_global_rep",
            "ts_contrastive_group_id",
        )
        missing_batch = [name for name in required_batch if name not in batch]
        if missing_batch:
            raise KeyError(
                "RCGI-Set scoring is missing product-free batch features: "
                + ", ".join(missing_batch)
            )
        if encoder_out is None:
            raise RuntimeError("RCGI-Set scoring requires the live TS encoder readout")
        reaction_key = (
            "ts_feasibility_reaction_latent"
            if "ts_feasibility_reaction_latent" in encoder_out
            else "reaction_latent"
        )
        required_encoder = (
            reaction_key,
            "H_T",
            "H_T_initial",
            "path_corrector_delta_draft",
            "path_corrector_delta_corrected",
        )
        missing_encoder = [name for name in required_encoder if name not in encoder_out]
        if missing_encoder:
            raise KeyError(
                "RCGI-Set scoring is missing already-computed mechanistic features: "
                + ", ".join(missing_encoder)
            )

        atom_mask = memory["R_atom_mask"].to(device=local_scores.device).bool()
        n_atom = int(atom_mask.shape[1])
        valid_pair = atom_mask[:, :, None] & atom_mask[:, None, :]
        upper = torch.triu(
            torch.ones((n_atom, n_atom), device=local_scores.device, dtype=torch.bool),
            diagonal=1,
        )
        valid_pair = valid_pair & upper.unsqueeze(0)

        reaction_latent = encoder_out[reaction_key].to(
            device=local_scores.device,
            dtype=local_scores.dtype,
        )
        h_t = encoder_out["H_T"].to(
            device=local_scores.device,
            dtype=local_scores.dtype,
        )
        h_t_initial = encoder_out["H_T_initial"].to(
            device=local_scores.device,
            dtype=local_scores.dtype,
        )
        geometry_residual = h_t - h_t_initial

        pair_weight = valid_pair.to(dtype=local_scores.dtype)
        pair_count = pair_weight.sum(dim=(1, 2)).clamp_min(1.0)

        def pair_stats(values: torch.Tensor) -> torch.Tensor:
            values = values.to(
                device=local_scores.device,
                dtype=local_scores.dtype,
            )
            signed_mean = (values * pair_weight).sum(dim=(1, 2)) / pair_count
            absolute_mean = (values.abs() * pair_weight).sum(dim=(1, 2)) / pair_count
            rms = (
                (values.square() * pair_weight).sum(dim=(1, 2)) / pair_count
            ).clamp_min(0.0).sqrt()
            return torch.stack([signed_mean, absolute_mean, rms], dim=-1)

        draft = encoder_out["path_corrector_delta_draft"]
        corrected = encoder_out["path_corrector_delta_corrected"]
        correction = corrected - draft
        corrector_stats = torch.cat(
            [pair_stats(draft), pair_stats(corrected), pair_stats(correction)],
            dim=-1,
        )
        return self.rcgi_set_scorer(
            reactant_global=batch["R_global_rep"],
            enzyme_global=batch["E_global_rep"],
            reaction_latent=reaction_latent,
            geometry_residual=geometry_residual,
            valid_unordered_pair_mask=valid_pair,
            corrector_stats=corrector_stats,
            local_scores=local_scores,
            group_ids=batch["ts_contrastive_group_id"],
        )

    def _native_local_pair_evidence_update(
        self,
        memory: dict[str, torch.Tensor],
        encoder_out: dict[str, torch.Tensor] | None,
        local_scores: torch.Tensor,
    ) -> torch.Tensor:
        if not self.native_local_pair_evidence_residual:
            return torch.zeros_like(local_scores)
        scorer = self.native_local_pair_evidence_scorer
        if scorer is None:
            raise RuntimeError("native local pair-evidence residual is not initialized")
        if encoder_out is None:
            raise RuntimeError(
                "native local pair-evidence scoring requires the live compatibility encoder readout"
            )
        required_encoder = (
            "ts_feasibility_reaction_latent",
            "ts_feasibility_reaction_atom_state",
            "ts_feasibility_bond_edit_logits",
            "ts_feasibility_bond_edit_probability",
            "H_T",
            "H_T_initial",
            "path_corrector_delta_draft",
            "path_corrector_delta_corrected",
        )
        missing = [name for name in required_encoder if name not in encoder_out]
        if missing:
            raise KeyError(
                "native local pair-evidence scoring is missing already-computed "
                "product-free features: "
                + ", ".join(missing)
            )
        required_memory = ("B_RR0", "R_atom_mask")
        missing_memory = [name for name in required_memory if name not in memory]
        if missing_memory:
            raise KeyError(
                "native local pair-evidence scoring is missing memory features: "
                + ", ".join(missing_memory)
            )

        reference = local_scores
        atom_mask = memory["R_atom_mask"].to(device=reference.device).bool()
        atom_count = int(atom_mask.shape[1])
        upper = torch.triu(
            torch.ones(
                (atom_count, atom_count),
                device=reference.device,
                dtype=torch.bool,
            ),
            diagonal=1,
        )
        valid_unordered_pair = (
            atom_mask[:, :, None] & atom_mask[:, None, :] & upper.unsqueeze(0)
        )
        raw_score = scorer(
            atom_state=encoder_out["ts_feasibility_reaction_atom_state"].to(
                device=reference.device,
                dtype=reference.dtype,
            ),
            reaction_latent=encoder_out["ts_feasibility_reaction_latent"].to(
                device=reference.device,
                dtype=reference.dtype,
            ),
            bond_edit_logits=encoder_out["ts_feasibility_bond_edit_logits"].to(
                device=reference.device,
                dtype=reference.dtype,
            ),
            bond_edit_probability=encoder_out[
                "ts_feasibility_bond_edit_probability"
            ].to(device=reference.device, dtype=reference.dtype),
            geometry_residual=(
                encoder_out["H_T"] - encoder_out["H_T_initial"]
            ).to(device=reference.device, dtype=reference.dtype),
            reactant_pair=memory["B_RR0"].to(
                device=reference.device,
                dtype=reference.dtype,
            ),
            corrector_draft=encoder_out["path_corrector_delta_draft"].to(
                device=reference.device,
                dtype=reference.dtype,
            ),
            corrector_corrected=encoder_out[
                "path_corrector_delta_corrected"
            ].to(device=reference.device, dtype=reference.dtype),
            valid_unordered_pair_mask=valid_unordered_pair,
        )
        gate = torch.tanh(scorer.gamma_local).to(
            device=reference.device,
            dtype=reference.dtype,
        )
        return gate * raw_score

    def _native_global_residual(
        self,
        memory: dict[str, torch.Tensor],
        batch: dict[str, torch.Tensor] | None,
        reference: torch.Tensor,
    ) -> torch.Tensor:
        if not self.global_residual:
            return torch.zeros_like(reference)
        required_batch = ["R_global_rep", "E_global_rep"]
        if self.multiscale_enzyme_global:
            required_batch.extend(
                ["E_active_global_rep", "E_binding_global_rep"]
            )
        missing_batch = [
            key for key in required_batch if batch is None or key not in batch
        ]
        if missing_batch:
            raise KeyError(
                "native global TS feasibility residual requires "
                + ", ".join(missing_batch)
            )
        if (
            self.reactant_global_proj is None
            or self.enzyme_global_proj is None
            or self.global_cross_context_proj is None
            or self.global_ts_context_proj is None
            or self.global_interaction_head is None
            or self.global_residual_gate is None
        ):
            raise RuntimeError("native global TS feasibility residual is not initialized")
        r_global = batch["R_global_rep"].to(
            device=reference.device,
            dtype=reference.dtype,
        )
        e_global = batch["E_global_rep"].to(
            device=reference.device,
            dtype=reference.dtype,
        )
        if r_global.ndim != 2 or e_global.ndim != 2:
            raise ValueError(
                "R_global_rep and E_global_rep must be rank-2 tensors: "
                f"R={tuple(r_global.shape)} E={tuple(e_global.shape)}"
            )
        r_hidden = self.reactant_global_proj(r_global)
        e_hidden = self.enzyme_global_proj(e_global)
        if self.multiscale_enzyme_global:
            if (
                self.enzyme_active_global_proj is None
                or self.enzyme_binding_global_proj is None
                or self.enzyme_active_global_gate is None
                or self.enzyme_binding_global_gate is None
            ):
                raise RuntimeError(
                    "multiscale enzyme global residual is not initialized"
                )
            active_global = batch["E_active_global_rep"].to(
                device=reference.device,
                dtype=reference.dtype,
            )
            binding_global = batch["E_binding_global_rep"].to(
                device=reference.device,
                dtype=reference.dtype,
            )
            if active_global.ndim != 2 or binding_global.ndim != 2:
                raise ValueError(
                    "E_active_global_rep and E_binding_global_rep must be rank-2 tensors: "
                    f"active={tuple(active_global.shape)} binding={tuple(binding_global.shape)}"
                )
            e_hidden = (
                e_hidden
                + torch.tanh(self.enzyme_active_global_gate).to(dtype=reference.dtype)
                * self.enzyme_active_global_proj(active_global)
                + torch.tanh(self.enzyme_binding_global_gate).to(dtype=reference.dtype)
                * self.enzyme_binding_global_proj(binding_global)
            )
        r_mask = memory["R_atom_mask"].to(device=reference.device).bool()
        e_mask = memory["E_pocket_mask"].to(device=reference.device).bool()
        re_mask = r_mask[:, :, None] & e_mask[:, None, :]
        rr_mask = r_mask[:, :, None] & r_mask[:, None, :]
        cross_context = self._masked_mean(
            memory["B_RE0"].to(device=reference.device, dtype=reference.dtype),
            re_mask,
            (1, 2),
        )
        ts_context = self._masked_mean(
            memory["B_RR0"].to(device=reference.device, dtype=reference.dtype),
            rr_mask,
            (1, 2),
        )
        cross_hidden = self.global_cross_context_proj(cross_context)
        ts_hidden = self.global_ts_context_proj(ts_context)
        interaction = torch.cat(
            [
                r_hidden,
                e_hidden,
                r_hidden * e_hidden,
                (r_hidden - e_hidden).abs(),
                cross_hidden,
                ts_hidden,
            ],
            dim=-1,
        )
        raw_residual = self.global_interaction_head(interaction).squeeze(-1)
        return (
            float(self.global_residual_scale)
            * torch.tanh(self.global_residual_gate).to(dtype=reference.dtype)
            * raw_residual
        )

    def _dual_global_residual(
        self,
        batch: dict[str, torch.Tensor] | None,
        reference: torch.Tensor,
    ) -> torch.Tensor:
        """Score the frozen MolFormer/ESM2-3B pair as an additive logit delta."""

        if not self.dual_global_residual:
            return torch.zeros_like(reference)
        required = ("R_molformer_global_rep", "E_esm2_3b_global_rep")
        missing = [key for key in required if batch is None or key not in batch]
        if missing:
            raise KeyError(
                "MolFormer/ESM2-3B dual-global residual requires "
                + ", ".join(missing)
            )
        if (
            self.dual_global_reactant_proj is None
            or self.dual_global_enzyme_proj is None
            or self.dual_global_interaction_head is None
            or self.dual_global_gate is None
        ):
            raise RuntimeError("dual-global residual is not initialized")
        reactant = batch["R_molformer_global_rep"].to(
            device=reference.device,
            dtype=reference.dtype,
        )
        enzyme = batch["E_esm2_3b_global_rep"].to(
            device=reference.device,
            dtype=reference.dtype,
        )
        if reactant.ndim != 2 or enzyme.ndim != 2:
            raise ValueError(
                "MolFormer and ESM2-3B global features must be rank-2 tensors"
            )
        reactant = self.dual_global_reactant_proj(reactant)
        enzyme = self.dual_global_enzyme_proj(enzyme)
        interaction = torch.cat(
            [
                reactant,
                enzyme,
                reactant * enzyme,
                (reactant - enzyme).abs(),
            ],
            dim=-1,
        )
        raw_delta = self.dual_global_interaction_head(interaction).squeeze(-1)
        return torch.tanh(self.dual_global_gate).to(dtype=reference.dtype) * raw_delta

    def _morgan_enzyme_residual(
        self,
        batch: dict[str, torch.Tensor] | None,
        reference: torch.Tensor,
    ) -> torch.Tensor:
        """Score the Morgan reactant fingerprint with the candidate enzyme state."""

        if not self.morgan_enzyme_residual:
            return torch.zeros_like(reference)
        required = ("R_morgan_fingerprint", "E_global_rep")
        missing = [key for key in required if batch is None or key not in batch]
        if missing:
            raise KeyError(
                "Morgan/enzyme compatibility residual requires "
                + ", ".join(missing)
            )
        if (
            self.morgan_reactant_proj is None
            or self.morgan_enzyme_proj is None
            or self.morgan_interaction_head is None
            or self.morgan_gate is None
        ):
            raise RuntimeError("Morgan/enzyme compatibility residual is not initialized")
        reactant = batch["R_morgan_fingerprint"].to(
            device=reference.device,
            dtype=reference.dtype,
        )
        enzyme = batch["E_global_rep"].to(
            device=reference.device,
            dtype=reference.dtype,
        )
        if reactant.ndim != 2 or enzyme.ndim != 2:
            raise ValueError(
                "Morgan reactant and enzyme global features must be rank-2 tensors"
            )
        reactant = self.morgan_reactant_proj(reactant)
        enzyme = self.morgan_enzyme_proj(enzyme)
        interaction = torch.cat(
            [
                reactant,
                enzyme,
                reactant * enzyme,
                (reactant - enzyme).abs(),
            ],
            dim=-1,
        )
        raw_delta = self.morgan_interaction_head(interaction).squeeze(-1)
        return torch.tanh(self.morgan_gate).to(dtype=reference.dtype) * raw_delta

    def _enzyme_prior_residual_update(
        self,
        batch: dict[str, torch.Tensor] | None,
        reference: torch.Tensor,
    ) -> torch.Tensor:
        """Score only the candidate enzyme's full-sequence pooled state."""

        if not self.enzyme_prior_residual:
            return torch.zeros_like(reference)
        if batch is None or "E_global_rep" not in batch:
            raise KeyError("enzyme prior residual requires E_global_rep")
        if self.enzyme_prior is None:
            raise RuntimeError("enzyme prior residual is not initialized")
        enzyme_global = batch["E_global_rep"].to(
            device=reference.device,
            dtype=reference.dtype,
        )
        return self.enzyme_prior(enzyme_global)

    def _hierarchical_context_residual(
        self,
        memory: dict[str, torch.Tensor],
        batch: dict[str, torch.Tensor] | None,
        reference: torch.Tensor,
    ) -> torch.Tensor:
        """Add full-sequence/structure context without replacing Top32 memory."""

        if not self.hierarchical_context_residual:
            return torch.zeros_like(reference)
        required = ("R_global_rep", "E_context_rep", "E_context_mask", "E_context_meta")
        missing = [key for key in required if batch is None or key not in batch]
        if missing:
            raise KeyError(
                "hierarchical enzyme context residual requires " + ", ".join(missing)
            )
        if (
            self.reactant_global_proj is None
            or self.enzyme_global_proj is None
            or self.hierarchical_context_meta_proj is None
            or self.hierarchical_context_head is None
            or self.hierarchical_context_gate is None
        ):
            raise RuntimeError("hierarchical enzyme context residual is not initialized")

        r_mask = memory["R_atom_mask"].to(device=reference.device).bool()
        r_pool = self._masked_mean(
            memory["R0"].to(device=reference.device, dtype=reference.dtype),
            r_mask,
            (1,),
        )
        r_global = batch["R_global_rep"].to(device=reference.device, dtype=reference.dtype)
        query = F.layer_norm(r_pool + self.reactant_global_proj(r_global), (r_pool.shape[-1],))

        context_rep = batch["E_context_rep"].to(device=reference.device, dtype=reference.dtype)
        context_meta = batch["E_context_meta"].to(device=reference.device, dtype=reference.dtype)
        context_mask = batch["E_context_mask"].to(device=reference.device).bool()
        context = self.enzyme_global_proj(context_rep) + self.hierarchical_context_meta_proj(
            context_meta
        )
        scores = (
            F.normalize(query, dim=-1).unsqueeze(1)
            * F.normalize(context, dim=-1)
        ).sum(dim=-1)
        scores = scores.masked_fill(~context_mask, -1.0e4)
        weights = torch.softmax(scores, dim=-1) * context_mask.to(dtype=reference.dtype)
        weights = weights / weights.sum(dim=-1, keepdim=True).clamp_min(1.0)
        context_pool = (context * weights.unsqueeze(-1)).sum(dim=1)
        interaction = torch.cat(
            [
                query,
                context_pool,
                query * context_pool,
                (query - context_pool).abs(),
            ],
            dim=-1,
        )
        raw_delta = self.hierarchical_context_head(interaction).squeeze(-1)
        return torch.tanh(self.hierarchical_context_gate).to(dtype=reference.dtype) * raw_delta

    def _component_hierarchy_residual(
        self,
        memory: dict[str, torch.Tensor],
        batch: dict[str, torch.Tensor] | None,
        reference: torch.Tensor,
    ) -> torch.Tensor:
        """Score reactant components symmetrically against the enzyme state."""

        if not self.component_hierarchy_residual:
            return torch.zeros_like(reference)
        required = (
            "R_component_atom_mask",
            "R_component_mass",
            "R_component_atom_count",
            "R_component_count",
        )
        missing = [key for key in required if batch is None or key not in batch]
        if missing:
            raise KeyError(
                "reactant component hierarchy residual requires " + ", ".join(missing)
            )
        if self.component_hierarchy_head is None or self.component_hierarchy_gate is None:
            raise RuntimeError("reactant component hierarchy residual is not initialized")

        atom_state = memory["R0"].to(device=reference.device, dtype=reference.dtype)
        atom_mask = memory["R_atom_mask"].to(device=reference.device).bool()
        enzyme_mask = memory["E_pocket_mask"].to(device=reference.device).bool()
        enzyme_state = self._masked_mean(
            memory["E_cond"].to(device=reference.device, dtype=reference.dtype),
            enzyme_mask,
            (1,),
        )
        component_atom_mask = batch["R_component_atom_mask"].to(
            device=reference.device
        ).bool()
        component_atom_mask = component_atom_mask & atom_mask[:, None, :]
        component_mask = component_atom_mask.any(dim=-1)
        component_denominator = component_atom_mask.sum(dim=-1, keepdim=True).clamp_min(1)
        component_state = torch.einsum(
            "bcn,bnd->bcd",
            component_atom_mask.to(dtype=reference.dtype),
            atom_state,
        ) / component_denominator.to(dtype=reference.dtype)
        enzyme_state = enzyme_state[:, None, :].expand(-1, component_state.shape[1], -1)

        component_mass = batch["R_component_mass"].to(
            device=reference.device,
            dtype=reference.dtype,
        ) * component_mask.to(dtype=reference.dtype)
        component_atom_count = batch["R_component_atom_count"].to(
            device=reference.device,
            dtype=reference.dtype,
        ) * component_mask.to(dtype=reference.dtype)
        mass_fraction = component_mass / component_mass.sum(dim=1, keepdim=True).clamp_min(1.0)
        atom_fraction = component_atom_count / component_atom_count.sum(
            dim=1,
            keepdim=True,
        ).clamp_min(1.0)
        component_count = batch["R_component_count"].to(
            device=reference.device,
            dtype=reference.dtype,
        ).reshape(-1, 1, 1)
        component_count_feature = torch.log1p(component_count).expand(
            -1,
            component_state.shape[1],
            -1,
        )
        interaction = torch.cat(
            [
                component_state,
                enzyme_state,
                component_state * enzyme_state,
                (component_state - enzyme_state).abs(),
                mass_fraction.unsqueeze(-1),
                atom_fraction.unsqueeze(-1),
                component_count_feature,
            ],
            dim=-1,
        )
        component_score = self.component_hierarchy_head(interaction).squeeze(-1)
        component_weight = 0.5 * (mass_fraction + atom_fraction)
        component_weight = component_weight * component_mask.to(dtype=reference.dtype)
        component_weight = component_weight / component_weight.sum(
            dim=1,
            keepdim=True,
        ).clamp_min(1.0)
        raw_delta = (component_score * component_weight).sum(dim=1)
        return torch.tanh(self.component_hierarchy_gate).to(dtype=reference.dtype) * raw_delta

    def _awsem_global_energy_residual(
        self,
        memory: dict[str, torch.Tensor],
        batch: dict[str, torch.Tensor] | None,
        reference: torch.Tensor,
    ) -> torch.Tensor:
        """Interact reactant state with the three cached AWSEM global energies."""

        if not self.awsem_global_energy_residual:
            return torch.zeros_like(reference)
        if batch is None or "E_awsem_global_energy" not in batch:
            raise KeyError(
                "AWSEM global energy residual requires E_awsem_global_energy"
            )
        if (
            self.awsem_global_energy_proj is None
            or self.awsem_global_energy_head is None
            or self.awsem_global_energy_gate is None
        ):
            raise RuntimeError("AWSEM global energy residual is not initialized")
        energy = batch["E_awsem_global_energy"].to(
            device=reference.device,
            dtype=reference.dtype,
        )
        if energy.ndim != 2 or energy.shape[-1] != 3:
            raise ValueError(
                "E_awsem_global_energy must have shape [batch,3], "
                f"got {tuple(energy.shape)}"
            )
        energy = torch.nan_to_num(energy, nan=0.0, posinf=0.0, neginf=0.0)
        energy = torch.sign(energy) * torch.log1p(energy.abs())
        energy_state = self.awsem_global_energy_proj(energy)
        reactant_state = self._masked_mean(
            memory["R0"].to(device=reference.device, dtype=reference.dtype),
            memory["R_atom_mask"].to(device=reference.device).bool(),
            (1,),
        )
        interaction = torch.cat(
            [
                reactant_state,
                energy_state,
                reactant_state * energy_state,
                (reactant_state - energy_state).abs(),
            ],
            dim=-1,
        )
        raw_delta = self.awsem_global_energy_head(interaction).squeeze(-1)
        return torch.tanh(self.awsem_global_energy_gate).to(dtype=reference.dtype) * raw_delta

    def _hierarchical_interaction_set_features(
        self,
        batch: dict[str, torch.Tensor] | None,
        reference: torch.Tensor,
    ) -> dict[str, torch.Tensor]:
        """Build the exact raw-input hierarchy used by the offline set scorer."""

        required = (
            "R_atom_rep",
            "R_pair_rep",
            "R_atom_mask",
            "R_global_rep",
            "R_node_attr",
            "atomic_number",
            "formal_charge",
            "gasteiger_charge",
            "R_component_atom_mask",
            "R_component_mass",
            "R_component_count",
            "E_res_rep",
            "E_pair_rep",
            "E_pocket_mask",
            "E_global_rep",
            "E_active_global_rep",
            "E_binding_global_rep",
            "E_awsem_global_energy",
            "E_sequence_meta",
            "E_site_head_prob",
            "E_pocket_indices",
            "E_awsem_residue_energy",
            "E_context_rep",
            "E_context_mask",
            "E_context_meta",
        )
        missing = [key for key in required if batch is None or key not in batch]
        if missing:
            raise KeyError(
                "hierarchical interaction set residual requires " + ", ".join(missing)
            )
        assert batch is not None
        device = reference.device
        dtype = batch["R_atom_rep"].dtype

        def offline_float16(value: torch.Tensor) -> torch.Tensor:
            return value.to(dtype=torch.float16).to(dtype=dtype)

        r_atom = batch["R_atom_rep"].to(device=device, dtype=dtype)
        r_pair = batch["R_pair_rep"].to(device=device, dtype=dtype)
        r_mask = batch["R_atom_mask"].to(device=device).bool()
        batch_size, atom_count, _ = r_atom.shape
        eye = torch.eye(atom_count, device=device, dtype=torch.bool).unsqueeze(0)
        r_pair_valid = r_mask[:, :, None] & r_mask[:, None, :]
        r_offdiag = r_pair_valid & ~eye
        r_diag = r_pair_valid & eye
        offdiag_pool = self._masked_mean(r_pair, r_offdiag, (1, 2))
        diagonal_pool = self._masked_mean(r_pair, r_diag, (1, 2))
        has_offdiag = r_offdiag.sum(dim=(1, 2)) > 0
        r_pair_pool = torch.where(
            has_offdiag[:, None], offdiag_pool, diagonal_pool
        )
        r_atom_pool = self._masked_mean(r_atom, r_mask, (1,))

        atomic_number = batch["atomic_number"].to(device=device).long()
        valid_count = r_mask.sum(dim=1).clamp_min(1).to(dtype=dtype)

        def atom_fraction(condition: torch.Tensor) -> torch.Tensor:
            return (condition & r_mask).to(dtype=dtype).sum(dim=1) / valid_count

        known_element = torch.zeros_like(r_mask)
        for atomic_value in (1, 5, 6, 7, 8, 9, 14, 15, 16, 17, 34, 35, 53):
            known_element |= atomic_number == atomic_value
        r_meta = torch.stack(
            [
                torch.log1p(valid_count) / 5.0,
                torch.log1p(
                    batch["R_component_count"].to(device=device, dtype=dtype)
                )
                / 2.0,
                atom_fraction(atomic_number == 6),
                atom_fraction(atomic_number == 7),
                atom_fraction(atomic_number == 8),
                atom_fraction((atomic_number == 15) | (atomic_number == 16)),
                atom_fraction(
                    (atomic_number == 9)
                    | (atomic_number == 17)
                    | (atomic_number == 35)
                    | (atomic_number == 53)
                ),
                atom_fraction(
                    (atomic_number == 5)
                    | (atomic_number == 14)
                    | (atomic_number == 34)
                ),
                atom_fraction(~known_element),
                atom_fraction(atomic_number == 1),
            ],
            dim=-1,
        )

        node_attr = batch["R_node_attr"].to(device=device, dtype=dtype)
        formal_charge = batch["formal_charge"].to(device=device, dtype=dtype)
        gasteiger_charge = batch["gasteiger_charge"].to(
            device=device, dtype=dtype
        )
        r_atom_tokens = torch.cat(
            [
                r_atom,
                node_attr,
                formal_charge.unsqueeze(-1),
                gasteiger_charge.unsqueeze(-1),
            ],
            dim=-1,
        )

        component_atom_mask = batch["R_component_atom_mask"].to(device=device).bool()
        component_atom_mask = component_atom_mask & r_mask[:, None, :]
        component_count = batch["R_component_count"].to(device=device).long()
        component_axis = torch.arange(atom_count, device=device).unsqueeze(0)
        component_mask = component_axis < component_count.unsqueeze(1)
        component_members = component_atom_mask.sum(dim=-1)
        component_denominator = component_members.clamp_min(1).to(dtype=dtype)
        component_atom_pool = torch.einsum(
            "bcn,bnd->bcd",
            component_atom_mask.to(dtype=dtype),
            r_atom,
        ) / component_denominator.unsqueeze(-1)
        pair_diagonal = torch.diagonal(r_pair, dim1=1, dim2=2).transpose(1, 2)
        component_pair_pools: list[torch.Tensor] = []
        max_component_count = int(component_count.max().item())
        for component_index in range(max_component_count):
            members = component_atom_mask[:, component_index, :]
            member_count = members.sum(dim=1)
            diagonal_sum = torch.einsum(
                "bn,bnd->bd", members.to(dtype=dtype), pair_diagonal
            )
            local_offdiag = members[:, :, None] & members[:, None, :] & ~eye
            offdiag_sum = torch.einsum(
                "bij,bijf->bf", local_offdiag.to(dtype=dtype), r_pair
            )
            offdiag_denominator = (
                member_count * (member_count - 1)
            ).clamp_min(1).to(dtype=dtype)
            diagonal_denominator = member_count.clamp_min(1).to(dtype=dtype)
            pooled = torch.where(
                (member_count > 1).unsqueeze(-1),
                offdiag_sum / offdiag_denominator.unsqueeze(-1),
                diagonal_sum / diagonal_denominator.unsqueeze(-1),
            )
            component_pair_pools.append(pooled)
        component_pair_pool = torch.stack(component_pair_pools, dim=1)
        if max_component_count < atom_count:
            component_pair_pool = F.pad(
                component_pair_pool,
                (0, 0, 0, atom_count - max_component_count),
            )
        component_mass = batch["R_component_mass"].to(device=device, dtype=dtype)
        mass_fraction = component_mass / component_mass.sum(
            dim=1, keepdim=True
        ).clamp_min(1.0)
        atom_fraction_by_component = component_members.to(dtype=dtype) / valid_count[:, None]
        component_formal_charge = torch.einsum(
            "bcn,bn->bc", component_atom_mask.to(dtype=dtype), formal_charge
        ) / component_denominator
        component_gasteiger_charge = torch.einsum(
            "bcn,bn->bc", component_atom_mask.to(dtype=dtype), gasteiger_charge
        ) / component_denominator
        r_component_tokens = torch.cat(
            [
                component_atom_pool,
                component_pair_pool,
                torch.stack(
                    [
                        mass_fraction,
                        atom_fraction_by_component,
                        component_formal_charge,
                        component_gasteiger_charge,
                    ],
                    dim=-1,
                ),
            ],
            dim=-1,
        )

        e_res = batch["E_res_rep"].to(device=device, dtype=dtype)
        e_pair = batch["E_pair_rep"].to(device=device, dtype=dtype)
        e_mask = batch["E_pocket_mask"].to(device=device).bool()
        e_pair_mask = e_mask[:, :, None] & e_mask[:, None, :]
        e_pair_mean = self._masked_mean(e_pair, e_pair_mask, (1, 2))
        e_pair_variance = self._masked_mean(
            (e_pair - e_pair_mean[:, None, None, :]).square(),
            e_pair_mask,
            (1, 2),
        )
        e_pair_std = e_pair_variance.clamp_min(0.0).sqrt()

        site_probability = batch["E_site_head_prob"].to(device=device, dtype=dtype)
        residue_energy = batch["E_awsem_residue_energy"].to(
            device=device, dtype=dtype
        )
        site_weight = site_probability.sum(dim=-1) * e_mask.to(dtype=dtype)
        site_weight = site_weight / site_weight.sum(dim=1, keepdim=True).clamp_min(
            1.0e-8
        )
        e_site_pool = (e_res * site_weight.unsqueeze(-1)).sum(dim=1)
        residue_energy_mean = self._masked_mean(residue_energy, e_mask, (1,))
        residue_energy_std = self._masked_mean(
            (residue_energy - residue_energy_mean[:, None, :]).square(),
            e_mask,
            (1,),
        ).clamp_min(0.0).sqrt()
        site_mean = self._masked_mean(site_probability, e_mask, (1,))
        site_max = site_probability.masked_fill(
            ~e_mask.unsqueeze(-1), torch.finfo(dtype).min
        ).amax(dim=1)

        sequence_meta = batch["E_sequence_meta"].to(device=device, dtype=dtype).clone()
        sequence_length = sequence_meta[:, 0].clamp_min(1.0)
        sequence_meta[:, 0] = torch.log1p(sequence_length) / math.log1p(1500.0)
        pocket_indices = batch["E_pocket_indices"].to(device=device, dtype=dtype)
        normalized_position = pocket_indices / (sequence_length - 1.0).clamp_min(1.0)[:, None]
        position_mean = self._masked_mean(
            normalized_position.unsqueeze(-1), e_mask, (1,)
        )
        position_std = self._masked_mean(
            (normalized_position.unsqueeze(-1) - position_mean[:, None, :]).square(),
            e_mask,
            (1,),
        ).clamp_min(0.0).sqrt()
        global_energy = batch["E_awsem_global_energy"].to(device=device, dtype=dtype)
        global_energy = global_energy.sign() * torch.log1p(global_energy.abs())
        e_structure_meta = torch.cat(
            [
                e_pair_mean,
                e_pair_std,
                global_energy,
                residue_energy_mean,
                residue_energy_std,
                site_mean,
                site_max,
                sequence_meta,
                position_mean,
                position_std,
            ],
            dim=-1,
        )

        e_context = batch["E_context_rep"].to(device=device, dtype=dtype)
        e_context_mask = batch["E_context_mask"].to(device=device).bool()
        e_context_meta = batch["E_context_meta"].to(device=device, dtype=dtype)
        e_context_pool = self._masked_mean(e_context, e_context_mask, (1,))
        normalized_position = normalized_position.masked_fill(~e_mask, 0.0)
        e_res_tokens = torch.cat(
            [
                e_res,
                site_probability,
                residue_energy,
                normalized_position.unsqueeze(-1),
            ],
            dim=-1,
        )
        e_context_tokens = torch.cat([e_context, e_context_meta], dim=-1)

        return {
            "R_global": offline_float16(
                batch["R_global_rep"].to(device=device, dtype=dtype)
            ),
            "R_atom_pool": offline_float16(r_atom_pool),
            "R_pair_pool": offline_float16(r_pair_pool),
            "R_meta": r_meta,
            "E_global": offline_float16(
                batch["E_global_rep"].to(device=device, dtype=dtype)
            ),
            "E_context_pool": offline_float16(e_context_pool),
            "E_active_global": offline_float16(
                batch["E_active_global_rep"].to(device=device, dtype=dtype)
            ),
            "E_binding_global": offline_float16(
                batch["E_binding_global_rep"].to(device=device, dtype=dtype)
            ),
            "E_site_pool": offline_float16(e_site_pool),
            "E_structure_meta": e_structure_meta,
            "R_atom_tokens": offline_float16(r_atom_tokens),
            "R_atom_mask": r_mask,
            "R_component_tokens": offline_float16(r_component_tokens),
            "R_component_mask": component_mask,
            "E_res_tokens": offline_float16(e_res_tokens),
            "E_res_mask": e_mask,
            "E_pair_rep": offline_float16(e_pair),
            "E_context_tokens": offline_float16(e_context_tokens),
            "E_context_mask": e_context_mask,
        }

    def _hierarchical_interaction_set_update(
        self,
        batch: dict[str, torch.Tensor] | None,
        reference: torch.Tensor,
    ) -> torch.Tensor:
        if not self.hierarchical_interaction_set_residual:
            return torch.zeros_like(reference)
        scorer = self.hierarchical_interaction_set_scorer
        if scorer is None:
            raise RuntimeError("hierarchical interaction set residual is not initialized")
        features = self._hierarchical_interaction_set_features(batch, reference)
        raw_score = scorer(features).to(device=reference.device, dtype=reference.dtype)
        return self.hierarchical_interaction_set_outer_limit * torch.tanh(
            raw_score / self.hierarchical_interaction_set_outer_temperature
        )

    def _record_additive_branch_diagnostics(
        self,
        branch_deltas: dict[str, torch.Tensor],
        batch: dict[str, torch.Tensor] | None,
    ) -> None:
        """Keep detached batch statistics for the additive score branches."""

        group_ids = None if batch is None else batch.get("ts_contrastive_group_id")
        diagnostics: dict[str, torch.Tensor] = {}
        for branch_name, branch_delta in branch_deltas.items():
            values = branch_delta.detach().float().reshape(-1)
            prefix = f"ts_feasibility_branch_{branch_name}_delta"
            diagnostics[f"{prefix}_mean"] = values.mean()
            diagnostics[f"{prefix}_std"] = values.std(unbiased=False)
            if torch.is_tensor(group_ids):
                ids = group_ids.detach().to(device=values.device).reshape(-1)
                ranges = torch.stack(
                    [
                        values[ids == group_id].max() - values[ids == group_id].min()
                        for group_id in torch.unique(ids)
                    ]
                )
                diagnostics[f"{prefix}_group_range_mean"] = ranges.mean()
        self.last_branch_diagnostics = diagnostics

    def _apply_additive_score_residuals(
        self,
        *,
        logit: torch.Tensor,
        features: torch.Tensor,
        memory: dict[str, torch.Tensor],
        pair_evidence_memory: dict[str, torch.Tensor],
        encoder_out: dict[str, torch.Tensor] | None,
        batch: dict[str, torch.Tensor] | None,
        include_hierarchical_context: bool,
    ) -> torch.Tensor:
        branch_deltas: dict[str, torch.Tensor] = {}

        delta = self._native_local_pair_evidence_update(
            pair_evidence_memory,
            encoder_out,
            logit,
        )
        logit = logit + delta
        if self.native_local_pair_evidence_residual:
            branch_deltas["native_local_pair"] = delta

        delta = self._native_global_residual(memory, batch, logit)
        logit = logit + delta
        if self.global_residual:
            branch_deltas["native_global"] = delta

        delta = self._dual_global_residual(batch, logit)
        logit = logit + delta
        if self.dual_global_residual:
            branch_deltas["dual_global"] = delta

        delta = self._morgan_enzyme_residual(batch, logit)
        logit = logit + delta
        if self.morgan_enzyme_residual:
            branch_deltas["morgan_enzyme"] = delta

        if include_hierarchical_context:
            delta = self._hierarchical_context_residual(memory, batch, logit)
            logit = logit + delta
            if self.hierarchical_context_residual:
                branch_deltas["hierarchical_context"] = delta

        delta = self._component_hierarchy_residual(memory, batch, logit)
        logit = logit + delta
        if self.component_hierarchy_residual:
            branch_deltas["component_hierarchy"] = delta

        delta = self._awsem_global_energy_residual(memory, batch, logit)
        logit = logit + delta
        if self.awsem_global_energy_residual:
            branch_deltas["awsem_global_energy"] = delta

        delta = self._group_context_update(features, logit, batch)
        logit = logit + delta
        if self.group_context_residual:
            branch_deltas["group_context"] = delta

        delta = self._rcgi_set_update(memory, encoder_out, batch, logit)
        logit = logit + delta
        if self.rcgi_set_residual:
            branch_deltas["rcgi_set"] = delta

        delta = self._enzyme_prior_residual_update(batch, logit)
        logit = logit + delta
        if self.enzyme_prior_residual:
            branch_deltas["enzyme_prior"] = delta

        # Preserve the complete inherited scorer, then add the bounded native
        # hierarchy score as the final compatibility residual.
        delta = self._hierarchical_interaction_set_update(batch, logit)
        logit = logit + delta
        if self.hierarchical_interaction_set_residual:
            branch_deltas["hierarchical_interaction_set"] = delta

        self._record_additive_branch_diagnostics(branch_deltas, batch)
        return logit

    def forward(
        self,
        memory: dict[str, torch.Tensor],
        encoder_out: dict[str, torch.Tensor] | None = None,
        batch: dict[str, torch.Tensor] | None = None,
    ) -> torch.Tensor:
        pair_evidence_memory = memory
        if self.use_encoder_state and self.encoder_feature_mode == "residual_add":
            memory = self._residual_add_memory(memory, encoder_out)
        if self.arch in {"pair_bias_attention", "candidate_pair_bias_attention"}:
            attention_out = self._attention_forward(
                memory,
                encoder_out=encoder_out,
                batch=batch,
                return_features=True,
            )
            logit, features = attention_out
            return self._apply_additive_score_residuals(
                logit=logit,
                features=features,
                memory=memory,
                pair_evidence_memory=pair_evidence_memory,
                encoder_out=encoder_out,
                batch=batch,
                include_hierarchical_context=True,
            )
        r_mask = memory["R_atom_mask"].bool()
        e_mask = memory["E_pocket_mask"].bool()
        r_pair_mask = r_mask[:, :, None] & r_mask[:, None, :]
        e_pair_mask = e_mask[:, :, None] & e_mask[:, None, :]
        re_mask = r_mask[:, :, None] & e_mask[:, None, :]
        r_pool = self._masked_mean(memory["R0"], r_mask, (1,))
        e_pool = self._masked_mean(memory["E_cond"], e_mask, (1,))
        rr_pool = self._masked_mean(memory["B_RR0"], r_pair_mask, (1, 2))
        ee_pool = self._masked_mean(memory["B_EE0"], e_pair_mask, (1, 2))
        re_pool = self._masked_mean(memory["B_RE0"], re_mask, (1, 2))
        has_enzyme = memory.get("has_enzyme")
        if has_enzyme is None:
            has_enzyme_f = e_mask.any(dim=1).to(dtype=r_pool.dtype)
        else:
            has_enzyme_f = has_enzyme.to(device=r_pool.device, dtype=r_pool.dtype)
        atom_frac = reactant_atom_count_feature(r_mask, dtype=r_pool.dtype)
        parts = [
            r_pool,
            e_pool,
            rr_pool,
            ee_pool,
            re_pool,
            has_enzyme_f.unsqueeze(-1),
            atom_frac.unsqueeze(-1),
        ]
        if self.use_encoder_state and self.encoder_feature_mode != "residual_add":
            final_r, final_pair = self._encoder_state_features(
                encoder_out,
                r_mask,
                r_pair_mask,
                memory["R0"],
                memory["B_RR0"],
            )
            parts.extend([final_r, final_pair])
        features = torch.cat(parts, dim=-1)
        logit = self.net(features).squeeze(-1)
        return self._apply_additive_score_residuals(
            logit=logit,
            features=features,
            memory=memory,
            pair_evidence_memory=pair_evidence_memory,
            encoder_out=encoder_out,
            batch=batch,
            include_hierarchical_context=False,
        )


class PairBiasAttentionBlock(nn.Module):
    def __init__(
        self,
        *,
        d_model: int,
        d_pair: int,
        num_heads: int,
        dropout: float,
        hidden_mult: float,
        pair_bias_max: float,
    ) -> None:
        super().__init__()
        if int(d_model) % int(num_heads) != 0:
            raise ValueError(f"d_model={d_model} must be divisible by num_heads={num_heads}")
        self.num_heads = int(num_heads)
        self.head_dim = int(d_model) // self.num_heads
        self.scale = self.head_dim ** -0.5
        self.pair_bias_max = float(pair_bias_max)
        self.norm_attn = nn.LayerNorm(int(d_model))
        self.qkv = nn.Linear(int(d_model), int(d_model) * 3)
        self.pair_bias = nn.Linear(int(d_pair), self.num_heads)
        self.out = nn.Linear(int(d_model), int(d_model))
        self.drop = nn.Dropout(float(dropout))
        hidden = max(int(d_model), int(round(float(d_model) * float(hidden_mult))))
        self.norm_ff = nn.LayerNorm(int(d_model))
        self.ff = nn.Sequential(
            nn.Linear(int(d_model), hidden),
            nn.GELU(),
            nn.Dropout(float(dropout)),
            nn.Linear(hidden, int(d_model)),
        )

    def forward(self, tokens: torch.Tensor, pair: torch.Tensor, token_mask: torch.Tensor) -> torch.Tensor:
        bsz, seq_len, d_model = tokens.shape
        x = self.norm_attn(tokens)
        qkv = self.qkv(x).view(bsz, seq_len, 3, self.num_heads, self.head_dim)
        q = qkv[:, :, 0].transpose(1, 2)
        k = qkv[:, :, 1].transpose(1, 2)
        v = qkv[:, :, 2].transpose(1, 2)
        logits = torch.matmul(q, k.transpose(-1, -2)) * self.scale
        bias = self.pair_bias(pair.to(dtype=x.dtype)).permute(0, 3, 1, 2)
        if self.pair_bias_max > 0.0:
            bias = torch.tanh(bias) * self.pair_bias_max
        logits = logits + bias
        key_mask = token_mask.to(device=tokens.device).bool().view(bsz, 1, 1, seq_len)
        logits = logits.masked_fill(~key_mask, torch.finfo(logits.dtype).min)
        attn = torch.softmax(logits.float(), dim=-1).to(dtype=tokens.dtype)
        attn = self.drop(attn)
        update = torch.matmul(attn, v).transpose(1, 2).contiguous().view(bsz, seq_len, d_model)
        h = tokens + self.drop(self.out(update))
        valid = token_mask.to(device=tokens.device, dtype=h.dtype).unsqueeze(-1)
        h = h * valid
        h = (h + self.drop(self.ff(self.norm_ff(h)))) * valid
        return h


class ProductQualityHead(nn.Module):
    """Small-molecule Product confidence head over atom-pair bond predictions."""

    def __init__(
        self,
        d_model: int,
        d_pair: int,
        num_bond_classes: int,
        dropout: float = 0.0,
        hidden_mult: float = 2.0,
    ) -> None:
        super().__init__()
        hidden_pair = max(int(d_pair), int(round(float(d_pair) * float(hidden_mult))))
        hidden_global = max(int(d_model), int(round(float(d_model) * float(hidden_mult))))
        self.num_bond_classes = int(num_bond_classes)
        self.bond_prob_proj = nn.Sequential(
            nn.LayerNorm(self.num_bond_classes),
            nn.Linear(self.num_bond_classes, hidden_pair),
            nn.GELU(),
            nn.Dropout(float(dropout)),
            nn.Linear(hidden_pair, int(d_pair)),
        )
        self.pair_scalar_proj = nn.Sequential(
            nn.LayerNorm(2),
            nn.Linear(2, int(d_pair)),
            nn.GELU(),
            nn.Linear(int(d_pair), int(d_pair)),
        )
        self.pair_quality_head = nn.Sequential(
            nn.LayerNorm(int(d_pair)),
            nn.Linear(int(d_pair), hidden_pair),
            nn.GELU(),
            nn.Dropout(float(dropout)),
            nn.Linear(hidden_pair, 1),
        )
        self.global_head = nn.Sequential(
            nn.LayerNorm(int(d_model) + int(d_pair) + 5),
            nn.Linear(int(d_model) + int(d_pair) + 5, hidden_global),
            nn.GELU(),
            nn.Dropout(float(dropout)),
            nn.Linear(hidden_global, 2),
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
        if values.ndim == 4:
            return (values * weights.unsqueeze(-1)).sum(dim=(1, 2)) / denom.unsqueeze(-1)
        return (values * weights).sum(dim=(1, 2)) / denom

    def forward(
        self,
        pair_hidden: torch.Tensor,
        atom_hidden: torch.Tensor,
        atom_mask: torch.Tensor,
        bond_logits: torch.Tensor,
        *,
        reactant_bonds: torch.Tensor | None = None,
        timestep: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        logits = bond_logits.detach()
        probs = torch.softmax(logits.float(), dim=-1).to(dtype=pair_hidden.dtype)
        max_prob = probs.amax(dim=-1)
        log_num_classes = max(float(self.num_bond_classes), 2.0)
        entropy = -(probs.float().clamp_min(1.0e-8) * probs.float().clamp_min(1.0e-8).log()).sum(dim=-1)
        entropy = (entropy / torch.log(entropy.new_tensor(log_num_classes))).to(dtype=pair_hidden.dtype).clamp(0.0, 1.0)
        confidence_like = (1.0 - entropy).clamp(0.0, 1.0)
        if reactant_bonds is not None:
            r_idx = reactant_bonds.to(device=pair_hidden.device).long().clamp(0, self.num_bond_classes - 1)
            same_prob = probs.gather(-1, r_idx.unsqueeze(-1)).squeeze(-1)
            change_prob = (1.0 - same_prob).clamp(0.0, 1.0)
        else:
            change_prob = (1.0 - probs[..., 0]).clamp(0.0, 1.0)
        pair_scalars = torch.stack([max_prob, confidence_like], dim=-1)
        fused_pair = pair_hidden + self.bond_prob_proj(probs) + self.pair_scalar_proj(pair_scalars)
        pair_quality_logit = symmetrize_zero_diagonal(self.pair_quality_head(fused_pair).squeeze(-1))

        valid = make_offdiag_mask(atom_mask).to(device=pair_hidden.device)
        atom_pool = self._masked_atom_mean(atom_hidden, atom_mask.to(device=atom_hidden.device).bool())
        pair_pool = self._masked_pair_mean(fused_pair, valid)
        if timestep is None:
            t_feature = max_prob.new_zeros((max_prob.shape[0],))
        else:
            t_feature = timestep.to(device=pair_hidden.device, dtype=max_prob.dtype).view(-1) / 1000.0
        scalars = torch.stack(
            [
                self._masked_pair_mean(max_prob, valid),
                self._masked_pair_mean(confidence_like, valid),
                self._masked_pair_mean(change_prob, valid),
                (change_prob * valid.to(dtype=change_prob.dtype)).sum(dim=(1, 2))
                / valid.to(dtype=change_prob.dtype).sum(dim=(1, 2)).clamp_min(1.0),
                t_feature.clamp(0.0, 1.0),
            ],
            dim=-1,
        ).to(dtype=pair_hidden.dtype)
        quality_logits = self.global_head(torch.cat([atom_pool, pair_pool, scalars], dim=-1))
        return {
            "product_pair_quality_logit": pair_quality_logit,
            "product_quality_logits": quality_logits,
            "product_quality_score_logit": quality_logits[:, 0],
            "product_quality_exact_logit": quality_logits[:, 1],
        }


class ProductComponentSelectorHead(nn.Module):
    """Listwise scorer for connected components after applying predicted edits."""

    def __init__(
        self,
        d_model: int,
        *,
        scalar_dim: int = 3,
        hidden_mult: float = 2.0,
        dropout: float = 0.05,
    ) -> None:
        super().__init__()
        self.scalar_dim = max(0, int(scalar_dim))
        hidden = max(int(d_model), int(round(float(d_model) * float(hidden_mult))))
        in_dim = int(d_model) * 2 + self.scalar_dim
        self.net = nn.Sequential(
            nn.LayerNorm(in_dim),
            nn.Linear(in_dim, hidden),
            nn.GELU(),
            nn.Dropout(float(dropout)),
            nn.Linear(hidden, 1),
        )

    def _fit_scalars(self, scalars: torch.Tensor) -> torch.Tensor:
        if self.scalar_dim <= 0:
            return scalars[..., :0]
        if scalars.shape[-1] == self.scalar_dim:
            return scalars
        if scalars.shape[-1] > self.scalar_dim:
            return scalars[..., : self.scalar_dim]
        pad = scalars.new_zeros((*scalars.shape[:-1], self.scalar_dim - scalars.shape[-1]))
        return torch.cat([scalars, pad], dim=-1)

    def forward(
        self,
        atom_hidden: torch.Tensor,
        component_atom_mask: torch.Tensor,
        component_features: torch.Tensor | None = None,
        *,
        rc_logits: torch.Tensor | None = None,
    ) -> torch.Tensor:
        mask = component_atom_mask.to(device=atom_hidden.device).bool()
        if mask.ndim != 3:
            raise ValueError(f"component_atom_mask must be [B,C,N], got {tuple(mask.shape)}")
        if mask.shape[0] != atom_hidden.shape[0] or mask.shape[2] != atom_hidden.shape[1]:
            raise ValueError(
                "component_atom_mask shape must match atom_hidden batch/atom dims: "
                f"mask={tuple(mask.shape)} atom={tuple(atom_hidden.shape)}"
            )
        valid = mask.any(dim=-1)
        weights = mask.to(dtype=atom_hidden.dtype)
        count = weights.sum(dim=-1).clamp_min(1.0)
        mean = torch.einsum("bcn,bnd->bcd", weights, atom_hidden) / count.unsqueeze(-1)
        masked_atom = atom_hidden.unsqueeze(1).masked_fill(~mask.unsqueeze(-1), -1.0e6)
        max_pool = masked_atom.amax(dim=2)
        max_pool = torch.where(valid.unsqueeze(-1), max_pool, torch.zeros_like(max_pool))
        scalars: list[torch.Tensor] = []
        if component_features is not None:
            feats = component_features.to(device=atom_hidden.device, dtype=atom_hidden.dtype)
            if feats.ndim != 3 or feats.shape[:2] != mask.shape[:2]:
                raise ValueError(
                    f"component_features must be [B,C,F], got {tuple(feats.shape)} for mask {tuple(mask.shape)}"
                )
            scalars.append(feats)
        if rc_logits is not None:
            rc_prob = torch.sigmoid(rc_logits.to(device=atom_hidden.device, dtype=atom_hidden.dtype))
            rc_frac = torch.einsum("bcn,bn->bc", weights, rc_prob) / count
            scalars.append(rc_frac.unsqueeze(-1))
        if scalars:
            scalar_tensor = torch.cat(scalars, dim=-1)
        else:
            scalar_tensor = atom_hidden.new_zeros((*mask.shape[:2], 0))
        scalar_tensor = self._fit_scalars(scalar_tensor)
        logits = self.net(torch.cat([mean, max_pool, scalar_tensor], dim=-1)).squeeze(-1)
        return logits.masked_fill(~valid, -1.0e9)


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
    """Stage 1 TS-candidate symmetric pair geometry model."""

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
        predict_type: str = "epsilon",
        residual_target_scale_A: float = 2.0,
        distance_scale_A: float = 10.0,
        use_self_conditioning: bool = False,
        self_condition_prob: float = 0.5,
        rollout_self_conditioning: bool = False,
        rollout_self_condition_prob: float = 0.0,
        rollout_self_condition_steps: int = 25,
        use_reaction_mode_diffusion: bool = False,
        reaction_mode_num_clean_actions: int = RMCD_NUM_CLEAN_ACTIONS,
        reaction_mode_mask_index: int = RMCD_MASK,
        reaction_mode_probability_mode: str = "legacy",
        use_one_shot_bond_attention: bool = False,
        one_shot_bond_dropout: float | None = None,
        use_static_bond_guidance: bool = False,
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
        ts_gap_schedule: str = "linear",
        ts_gap_noise_scale: float = 0.0,
        ts_flow_source_mix_prob: float = 0.1,
        ts_flow_target_mix_prob: float = 0.0,
        use_ts_feasibility_head: bool = False,
        ts_feasibility_dropout: float = 0.0,
        ts_feasibility_hidden_mult: float = 2.0,
        ts_feasibility_source: str = "memory",
        ts_feasibility_arch: str = "mlp",
        ts_feasibility_num_layers: int = 2,
        ts_feasibility_num_heads: int | None = None,
        ts_feasibility_pair_bias_max: float = 8.0,
        ts_feasibility_delta_feature_mode: str = "none",
        ts_feasibility_delta_pair_gate_init: float = 0.0,
        ts_feasibility_drop_cross_geometry: bool = False,
        ts_feasibility_geometry_free_cross_pair: str = "legacy_zero_distance",
        ts_feasibility_force_full_enzyme_mask: bool = False,
        ts_feasibility_encoder_no_grad: bool = True,
        ts_feasibility_encoder_reactant_only: bool = False,
        ts_feasibility_encoder_state_mode: str = "zero_residual",
        ts_feasibility_encoder_timestep: int | None = None,
        ts_feasibility_encoder_flow_readout: str = "source",
        ts_feasibility_encoder_require_enzyme_condition: bool = False,
        ts_feasibility_encoder_feature_mode: str = "absolute",
        ts_feasibility_encoder_atom_gate_init: float = 1.0,
        ts_feasibility_encoder_pair_gate_init: float = 1.0,
        ts_feasibility_encoder_corrector_residual: bool = False,
        ts_feasibility_encoder_corrector_gate_init: float = 0.1,
        ts_feasibility_global_residual: bool = False,
        ts_feasibility_reactant_global_dim: int = 768,
        ts_feasibility_enzyme_global_dim: int = 1024,
        ts_feasibility_global_residual_gate_init: float = 0.1,
        ts_feasibility_global_residual_scale: float = 1.0,
        ts_feasibility_multiscale_enzyme_global: bool = False,
        ts_feasibility_multiscale_enzyme_global_gate_init: float = 0.1,
        ts_feasibility_dual_global_residual: bool = False,
        ts_feasibility_dual_global_reactant_dim: int = 768,
        ts_feasibility_dual_global_enzyme_dim: int = 2560,
        ts_feasibility_dual_global_rank: int = 128,
        ts_feasibility_dual_global_hidden_dim: int = 128,
        ts_feasibility_dual_global_gate_init: float = 0.1,
        ts_feasibility_morgan_enzyme_residual: bool = False,
        ts_feasibility_morgan_reactant_dim: int = 2048,
        ts_feasibility_morgan_enzyme_dim: int = 1024,
        ts_feasibility_morgan_rank: int = 128,
        ts_feasibility_morgan_hidden_dim: int = 128,
        ts_feasibility_morgan_gate_init: float = 0.1,
        ts_feasibility_enzyme_prior_residual: bool = False,
        ts_feasibility_enzyme_prior_hidden_dim: int = 128,
        ts_feasibility_enzyme_prior_gate_init: float = 0.1,
        ts_feasibility_hierarchical_context_residual: bool = False,
        ts_feasibility_hierarchical_context_meta_dim: int = 6,
        ts_feasibility_hierarchical_context_hidden_dim: int = 128,
        ts_feasibility_hierarchical_context_gate_init: float = 0.1,
        ts_feasibility_component_hierarchy_residual: bool = False,
        ts_feasibility_component_hierarchy_hidden_dim: int = 64,
        ts_feasibility_component_hierarchy_gate_init: float = 0.1,
        ts_feasibility_awsem_global_energy_residual: bool = False,
        ts_feasibility_awsem_global_energy_hidden_dim: int = 64,
        ts_feasibility_awsem_global_energy_gate_init: float = 0.1,
        ts_feasibility_group_context_residual: bool = False,
        ts_feasibility_group_context_dim: int = 256,
        ts_feasibility_group_context_num_heads: int = 4,
        ts_feasibility_group_context_gate_init: float = 0.1,
        ts_feasibility_group_context_dropout: float | None = None,
        ts_feasibility_group_context_relative_only: bool = False,
        ts_feasibility_group_context_residual_limit: float = 0.5,
        ts_feasibility_rcgi_set_residual: bool = False,
        ts_feasibility_rcgi_set_hidden_dim: int = 192,
        ts_feasibility_rcgi_set_num_heads: int = 4,
        ts_feasibility_rcgi_set_gate_init_effective: float = 0.1,
        ts_feasibility_rcgi_set_dropout: float | None = None,
        ts_feasibility_rcgi_set_residual_limit: float = 2.0,
        ts_feasibility_native_local_pair_evidence_residual: bool = False,
        ts_feasibility_native_local_pair_evidence_hidden_dim: int = 128,
        ts_feasibility_native_local_pair_evidence_gate_init_effective: float = 0.1,
        ts_feasibility_hierarchical_interaction_set_residual: bool = False,
        ts_feasibility_hierarchical_interaction_set_rank: int = 96,
        ts_feasibility_hierarchical_interaction_set_global_rank: int = 192,
        ts_feasibility_hierarchical_interaction_set_hidden_dim: int = 192,
        ts_feasibility_hierarchical_interaction_set_num_heads: int = 4,
        ts_feasibility_hierarchical_interaction_set_dropout: float = 0.05,
        ts_feasibility_hierarchical_interaction_set_inner_limit: float = 2.0,
        ts_feasibility_hierarchical_interaction_set_inner_temperature: float = 1.0,
        ts_feasibility_hierarchical_interaction_set_outer_limit: float = 2.0,
        ts_feasibility_hierarchical_interaction_set_outer_temperature: float = 1.0,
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
        use_product_bond_head: bool = False,
        product_bond_num_classes: int = 5,
        use_product_reaction_center_head: bool = False,
        use_product_charge_head: bool = False,
        use_product_change_count_head: bool = False,
        use_product_typed_change_count_head: bool = False,
        use_product_degree_change_head: bool = False,
        use_product_change_head: bool = False,
        use_product_quality_head: bool = False,
        product_quality_dropout: float = 0.0,
        product_quality_hidden_mult: float = 2.0,
        use_product_edit_action_head: bool = False,
        use_product_editset_decoder: bool = False,
        use_product_ar_edit_decoder: bool = False,
        use_product_component_selector_head: bool = False,
        product_component_selector_dropout: float = 0.05,
        product_component_selector_hidden_mult: float = 2.0,
        product_component_selector_scalar_dim: int = 3,
        product_ar_max_steps: int = 64,
        product_ar_dropout: float = 0.0,
        product_ar_hidden_mult: float = 2.0,
        product_ar_num_layers: int = 4,
        product_ar_num_heads: int = 8,
        product_ar_scheduled_sampling_prob: float = 0.0,
        product_ar_num_chiral_classes: int = 4,
        product_ar_num_stereo_classes: int = 6,
        product_ar_num_explicit_h_classes: int = 8,
        product_ar_activation_checkpoint: bool = False,
        product_ar_trim_teacher_to_valid_steps: bool = False,
        product_ar_pair_pointer: bool = False,
        product_ar_pair_pointer_weight: float = 1.0,
        product_ar_pair_token: bool = False,
        product_ar_pair_locus_prior: bool = False,
        product_ar_pair_locus_prior_weight: float = 1.0,
        product_ar_atom_locus_prior: bool = False,
        product_ar_atom_locus_prior_weight: float = 1.0,
        product_ar_pair_logit_fusion: str = "raw_sum",
        product_ar_pair_dynamic_z_weight: float = 1.0,
        product_ar_pair_static_z_weight: float = 1.0,
        product_ar_pointer_logit_fusion: str = "raw_sum",
        product_ar_pointer_dynamic_z_weight: float = 1.0,
        product_ar_pointer_static_z_weight: float = 1.0,
        product_ar_pointer_atom_prior_z_weight: float = 1.0,
        product_ar_pair_action_bias_weight: float = 0.0,
        product_ar_pair_action_bias_topk: int = 8,
        product_ar_pair_action_bias_mode: str = "top1_margin",
        product_ar_pair_action_bias_clamp: float = 4.0,
        product_ar_pair_action_bias_targets: str = "bond",
        product_ar_value_as_head: bool = False,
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
        use_product_set_edit_decoder: bool = False,
        product_set_num_slots: int = 16,
        product_set_num_layers: int = 3,
        product_set_num_heads: int = 8,
        product_set_dropout: float = 0.05,
        product_set_hidden_mult: float = 4.0,
        product_set_num_value_classes: int = 9,
        product_editset_count_max: int = 16,
        product_editset_dropout: float = 0.0,
        product_editset_count_init_decay: float = 0.25,
        product_editset_count_use_pair_summary: bool = False,
        product_editset_count_summary_topk: int = 8,
        product_editset_count_summary_init_scale: float = 0.0,
        product_editset_count_summary_score_source: str = "decoder",
        product_editset_count_summary_main_change_weight: float = 1.0,
        product_editset_count_use_pair_set_encoder: bool = False,
        product_editset_count_pair_set_topk: int = 32,
        product_editset_count_pair_set_init_scale: float = 0.0,
        product_editset_count_pair_set_score_source: str = "action_plus_main_change",
        product_editset_count_pair_set_main_change_weight: float = 1.0,
        product_editset_count_pair_set_fusion: str = "residual",
        product_editset_count_pair_set_use_global: bool = True,
        product_editset_count_pair_set_gate_init: float = 0.0,
        product_editset_count_pair_set_bias_decay: float = 0.0,
        product_editset_count_use_pair_histogram: bool = False,
        product_editset_count_pair_histogram_topk: int = 32,
        product_editset_count_pair_histogram_init_scale: float = 0.0,
        product_editset_count_pair_histogram_score_source: str = "action_plus_main_change",
        product_editset_count_pair_histogram_main_change_weight: float = 1.0,
        product_editset_count_pair_histogram_fusion: str = "gated",
        product_editset_count_pair_histogram_gate_init: float = -2.0,
        product_editset_count_use_explicit_aux: bool = False,
        product_editset_count_explicit_aux_ts_delta_scale_A: float = 10.0,
        use_product_bond_state_conditioning: bool = False,
        product_charge_min: int = -4,
        product_charge_max: int = 4,
        use_product_geometry_head: bool = False,
        product_residual_target_scale_A: float = 6.0,
        product_condition_on_bond_logits: bool = True,
        separate_product_encoder_copy: bool = False,
        product_encoder_num_layers: int | None = None,
        product_encoder_activation_checkpoint: bool = False,
        product_encoder_block_activation_checkpoint: bool = False,
        use_product_enzyme_adapter: bool = False,
        product_enzyme_adapter_mode: str = "atom_pair",
        product_enzyme_adapter_hidden_mult: float = 1.0,
        product_enzyme_adapter_gate_init: float = 0.0,
        product_enzyme_adapter_scale: float = 1.0,
        use_product_atom_source_adapter: bool = False,
        product_atom_source_adapter_vocab_size: int | None = None,
        product_atom_source_adapter_max_len: int | None = None,
        product_atom_source_adapter_num_layers: int = 2,
        product_atom_source_adapter_num_heads: int | None = None,
        product_atom_source_adapter_dropout: float | None = None,
        product_atom_source_adapter_hidden_mult: float = 4.0,
        product_atom_source_adapter_gate_init: float = 0.0,
        product_atom_source_adapter_scale: float = 1.0,
        use_product_bond_diffusion: bool = False,
        product_bond_diffusion_target: str = "product_bonds",
        product_delta_state_mode: str = "discrete",
        product_delta_schedule: str = "linear",
        product_delta_num_classes: int = 6,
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
        trainable_unimol2_repo_dir: str = "external/Uni-Mol/unimol2",
        trainable_unicore_repo_dir: str = "external/Uni-Core",
        trainable_unimol2_checkpoint_path: str | None = None,
        trainable_unimol2_model_size: str = "84m",
        trainable_unimol2_fallback_to_cached: bool = True,
        trainable_unimol2_blend_mode: str = "replace",
        trainable_unimol2_adapter_hidden_dim: int = 0,
        trainable_unimol2_adapter_init_scale: float = 0.0,
        trainable_unimol2_last_n_layers: int = 0,
        trainable_unimol2_train_embeddings: bool = True,
        trainable_unimol2_freeze_unused_feature_only_heads: bool = True,
        unfreeze_unimol2: bool = True,
        unimol2_lr_mult: float = 0.02,
        unimol2_adapter_lr_mult: float = 1.0,
    ) -> None:
        super().__init__()
        del unfreeze_unimol2, unimol2_lr_mult, unimol2_adapter_lr_mult
        self.reactant_encoder_mode = str(reactant_encoder_mode or "cached").lower()
        if self.reactant_encoder_mode not in {"cached", "frozen_cached", "trainable_unimol2"}:
            raise ValueError(f"unsupported reactant_encoder_mode: {reactant_encoder_mode}")
        self.reactant_unimol2_encoder = (
            TrainableUniMol2ReactantEncoder(
                unimol2_repo_dir=trainable_unimol2_repo_dir,
                unicore_repo_dir=trainable_unicore_repo_dir,
                checkpoint_path=trainable_unimol2_checkpoint_path,
                model_size=trainable_unimol2_model_size,
                fallback_to_cached=trainable_unimol2_fallback_to_cached,
                blend_mode=trainable_unimol2_blend_mode,
                adapter_hidden_dim=trainable_unimol2_adapter_hidden_dim,
                adapter_init_scale=trainable_unimol2_adapter_init_scale,
                train_last_n_layers=trainable_unimol2_last_n_layers,
                train_embeddings=trainable_unimol2_train_embeddings,
                freeze_unused_feature_only_heads=trainable_unimol2_freeze_unused_feature_only_heads,
            )
            if self.reactant_encoder_mode == "trainable_unimol2"
            else None
        )
        self.predict_type = str(predict_type).lower()
        if self.predict_type not in {"epsilon", "x0_residual", "flow_velocity"}:
            raise ValueError(f"unsupported predict_type: {predict_type}")
        self.residual_target_scale_A = float(residual_target_scale_A)
        self.distance_scale_A = float(distance_scale_A)
        self.use_self_conditioning = bool(use_self_conditioning)
        self.self_condition_prob = float(self_condition_prob)
        self.rollout_self_conditioning = bool(rollout_self_conditioning)
        self.rollout_self_condition_prob = float(rollout_self_condition_prob)
        self.rollout_self_condition_steps = int(rollout_self_condition_steps)
        self.use_reaction_mode_diffusion = bool(use_reaction_mode_diffusion)
        self.reaction_mode_num_clean_actions = int(reaction_mode_num_clean_actions)
        self.reaction_mode_mask_index = int(reaction_mode_mask_index)
        self.reaction_mode_probability_mode = str(
            reaction_mode_probability_mode or "legacy"
        ).lower()
        self.use_one_shot_bond_attention = bool(use_one_shot_bond_attention)
        self.use_static_bond_guidance = bool(use_static_bond_guidance)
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
        if self.use_one_shot_bond_attention and self.use_reaction_mode_diffusion:
            raise ValueError(
                "one-shot bond attention and reaction-mode diffusion are mutually exclusive"
            )
        if self.use_static_bond_guidance and not self.use_one_shot_bond_attention:
            raise ValueError(
                "static bond guidance requires use_one_shot_bond_attention=true"
            )
        if self.use_static_reaction_latent and (
            self.use_reaction_mode_diffusion
            or self.use_one_shot_bond_attention
            or self.use_static_bond_guidance
        ):
            raise ValueError(
                "static reaction latent is the sole reaction-conditioning path "
                "and is mutually exclusive with reaction-mode diffusion, the "
                "legacy one-shot head, and detached static bond guidance"
            )
        if self.use_path_barrier_corrector:
            if not self.use_static_reaction_latent:
                raise ValueError(
                    "path barrier corrector requires the static product-free "
                    "reaction latent from ZymPro-memres-attenbond"
                )
            if self.predict_type != "x0_residual":
                raise ValueError(
                    "path barrier corrector requires predict_type='x0_residual'"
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
        if self.reaction_mode_num_clean_actions != RMCD_NUM_CLEAN_ACTIONS:
            raise ValueError(
                "RMCD requires exactly six clean reaction actions "
                f"(got {self.reaction_mode_num_clean_actions})"
            )
        if self.reaction_mode_mask_index != self.reaction_mode_num_clean_actions:
            raise ValueError(
                "RMCD MASK must be the seventh input-only state at index 6 "
                f"(got {self.reaction_mode_mask_index})"
            )
        if self.reaction_mode_probability_mode not in {
            "legacy",
            "calibrated_dual",
        }:
            raise ValueError(
                "reaction_mode_probability_mode must be 'legacy' or "
                f"'calibrated_dual', got {reaction_mode_probability_mode!r}"
            )
        if (
            not self.use_reaction_mode_diffusion
            and self.reaction_mode_probability_mode != "legacy"
        ):
            raise ValueError(
                "reaction_mode_probability_mode='calibrated_dual' requires "
                "use_reaction_mode_diffusion=true"
            )
        self.ts_geometry_scope = str(ts_geometry_scope or "global").lower()
        if self.ts_geometry_scope not in {"global", "all", "intra_component", "intra-component", "component"}:
            raise ValueError(f"unsupported ts_geometry_scope: {ts_geometry_scope}")
        requested_process = ts_geometry_process if ts_geometry_process is not None else ts_diffusion_process
        process_aliases = {
            "cfm": "conditional_flow_matching",
            "flow_matching": "conditional_flow_matching",
            "conditional_flow": "conditional_flow_matching",
        }
        self.ts_geometry_process = process_aliases.get(
            str(requested_process or "ddpm").lower(),
            str(requested_process or "ddpm").lower(),
        )
        if self.ts_geometry_process not in {
            "ddpm",
            "zero_gap_flow",
            "zero_to_gap",
            "gap_flow",
            "conditional_flow_matching",
        }:
            raise ValueError(f"unsupported TS geometry process: {requested_process}")
        if self.use_path_barrier_corrector:
            if self.ts_geometry_process != "ddpm":
                raise ValueError(
                    "path barrier corrector requires ts_geometry_process='ddpm'"
                )
            if self.predict_type != "x0_residual":
                raise ValueError(
                    "path barrier corrector requires predict_type='x0_residual'"
                )
            if self.use_reaction_mode_diffusion:
                raise ValueError(
                    "path barrier corrector forbids RMCD/reaction-mode diffusion"
                )
        # Kept for old checkpoints and downstream code that reads this attribute.
        self.ts_diffusion_process = self.ts_geometry_process
        if self.ts_geometry_process in {"zero_gap_flow", "zero_to_gap", "gap_flow"} and self.predict_type != "x0_residual":
            raise ValueError("TS zero-gap flow requires predict_type='x0_residual'")
        if self.ts_geometry_process == "conditional_flow_matching" and self.predict_type != "flow_velocity":
            raise ValueError("TS conditional flow matching requires predict_type='flow_velocity'")
        if self.use_reaction_mode_diffusion:
            if self.ts_geometry_process != "ddpm":
                raise ValueError("RMCD requires the standard Gaussian DDPM geometry process")
            if self.predict_type != "x0_residual":
                raise ValueError("RMCD requires predict_type='x0_residual'")
            if not self.use_self_conditioning:
                raise ValueError("RMCD requires residual and reaction-mode self-conditioning")
        self.ts_gap_schedule = str(ts_gap_schedule or "linear").lower()
        if self.ts_gap_schedule not in {"linear", "cosine"}:
            raise ValueError(f"unsupported ts_gap_schedule: {ts_gap_schedule}")
        self.ts_gap_noise_scale = float(ts_gap_noise_scale)
        self.ts_flow_source_mix_prob = float(ts_flow_source_mix_prob)
        self.ts_flow_target_mix_prob = float(ts_flow_target_mix_prob)
        if not 0.0 <= self.ts_flow_source_mix_prob <= 1.0:
            raise ValueError("ts_flow_source_mix_prob must be in [0, 1]")
        if not 0.0 <= self.ts_flow_target_mix_prob <= 1.0:
            raise ValueError("ts_flow_target_mix_prob must be in [0, 1]")
        if self.ts_flow_source_mix_prob + self.ts_flow_target_mix_prob > 1.0:
            raise ValueError("TS flow source/target endpoint mixture probabilities must sum to <= 1")
        self.use_ts_feasibility_head = bool(use_ts_feasibility_head)
        self.ts_feasibility_source = str(ts_feasibility_source or "memory").lower()
        self.ts_feasibility_drop_cross_geometry = bool(ts_feasibility_drop_cross_geometry)
        geometry_free_cross_pair = str(
            ts_feasibility_geometry_free_cross_pair or "legacy_zero_distance"
        ).lower()
        geometry_free_aliases = {
            "legacy": "legacy_zero_distance",
            "zero": "legacy_zero_distance",
            "axial": "axial_only",
            "geometry_free_axial": "axial_only",
            "direct_residual": "direct_axial_residual",
            "geometry_free_direct_residual": "direct_axial_residual",
        }
        self.ts_feasibility_geometry_free_cross_pair = geometry_free_aliases.get(
            geometry_free_cross_pair,
            geometry_free_cross_pair,
        )
        if self.ts_feasibility_geometry_free_cross_pair not in {
            "legacy_zero_distance",
            "axial_only",
            "direct_axial_residual",
        }:
            raise ValueError(
                "ts_feasibility_geometry_free_cross_pair must be "
                "'legacy_zero_distance', 'axial_only', or "
                "'direct_axial_residual'"
            )
        if (
            self.ts_feasibility_geometry_free_cross_pair
            in {"axial_only", "direct_axial_residual"}
            and not self.ts_feasibility_drop_cross_geometry
        ):
            raise ValueError(
                "geometry-free TS feasibility cross-pair modes require "
                "ts_feasibility_drop_cross_geometry=true"
            )
        self.ts_feasibility_force_full_enzyme_mask = bool(ts_feasibility_force_full_enzyme_mask)
        self.ts_feasibility_encoder_no_grad = bool(ts_feasibility_encoder_no_grad)
        self.ts_feasibility_encoder_reactant_only = bool(ts_feasibility_encoder_reactant_only)
        if bool(ts_feasibility_rcgi_set_residual):
            if self.ts_feasibility_source not in {
                "memory_encoder",
                "memory+encoder",
                "encoder_memory",
                "ts_encoder",
            }:
                raise ValueError(
                    "ts_feasibility_rcgi_set_residual=true requires "
                    "ts_feasibility_source='memory_encoder'"
                )
            if not self.use_static_reaction_latent:
                raise ValueError(
                    "ts_feasibility_rcgi_set_residual=true requires the existing "
                    "static reaction latent"
                )
            if not self.use_path_barrier_corrector:
                raise ValueError(
                    "ts_feasibility_rcgi_set_residual=true requires the existing "
                    "product-free path Corrector"
                )
            if self.ts_feasibility_encoder_reactant_only:
                raise ValueError(
                    "RCGI-Set requires the enzyme-conditioned TS encoder readout"
                )
        if bool(ts_feasibility_native_local_pair_evidence_residual):
            if self.ts_feasibility_source not in {
                "memory_encoder",
                "memory+encoder",
                "encoder_memory",
                "ts_encoder",
            }:
                raise ValueError(
                    "ts_feasibility_native_local_pair_evidence_residual=true "
                    "requires ts_feasibility_source='memory_encoder'"
                )
            if not self.use_static_reaction_latent:
                raise ValueError(
                    "ts_feasibility_native_local_pair_evidence_residual=true "
                    "requires the existing static reaction latent"
                )
            if not self.use_path_barrier_corrector:
                raise ValueError(
                    "ts_feasibility_native_local_pair_evidence_residual=true "
                    "requires the existing product-free path Corrector"
                )
            if self.ts_feasibility_encoder_reactant_only:
                raise ValueError(
                    "native local pair evidence requires the enzyme-conditioned "
                    "TS encoder readout"
                )
        if (
            bool(ts_feasibility_encoder_corrector_residual)
            and not self.use_path_barrier_corrector
        ):
            raise ValueError(
                "ts_feasibility_encoder_corrector_residual=true requires "
                "use_path_barrier_corrector=true"
            )
        state_mode = str(ts_feasibility_encoder_state_mode or "zero_residual").lower()
        state_aliases = {
            "zero": "zero_residual",
            "reactant": "zero_residual",
            "reactant_copy": "zero_residual",
        }
        self.ts_feasibility_encoder_state_mode = state_aliases.get(state_mode, state_mode)
        if self.ts_feasibility_encoder_state_mode != "zero_residual":
            raise ValueError(
                "ts_feasibility_encoder_state_mode currently supports only "
                f"'zero_residual', got {ts_feasibility_encoder_state_mode!r}"
            )
        self.ts_feasibility_encoder_timestep = (
            None if ts_feasibility_encoder_timestep is None else int(ts_feasibility_encoder_timestep)
        )
        flow_readout = str(ts_feasibility_encoder_flow_readout or "source").lower()
        flow_readout_aliases = {
            "single": "source",
            "single_forward": "source",
            "source_forward": "source",
            "heun1": "heun1_endpoint",
            "heun_1": "heun1_endpoint",
            "heun1_end": "heun1_endpoint",
        }
        self.ts_feasibility_encoder_flow_readout = flow_readout_aliases.get(flow_readout, flow_readout)
        if self.ts_feasibility_encoder_flow_readout not in {"source", "heun1_endpoint"}:
            raise ValueError(
                "ts_feasibility_encoder_flow_readout must be 'source' or 'heun1_endpoint', "
                f"got {ts_feasibility_encoder_flow_readout!r}"
            )
        if self.ts_feasibility_encoder_flow_readout == "heun1_endpoint":
            if not self.use_ts_flow_matching:
                raise ValueError("heun1_endpoint TS feasibility readout requires conditional flow matching")
            if self.ts_feasibility_encoder_timestep not in {None, 0}:
                raise ValueError("heun1_endpoint TS feasibility readout must start at timestep 0")
        self.ts_feasibility_encoder_require_enzyme_condition = bool(
            ts_feasibility_encoder_require_enzyme_condition
        )
        if self.ts_feasibility_encoder_require_enzyme_condition and self.ts_feasibility_encoder_reactant_only:
            raise ValueError(
                "ts_feasibility_encoder_require_enzyme_condition=true is incompatible with "
                "ts_feasibility_encoder_reactant_only=true"
            )
        if enzyme_cond is not None:
            if not isinstance(enzyme_cond, dict):
                raise TypeError("model.enzyme_cond must be a mapping when provided")
            if "inject_bee" in enzyme_cond:
                ts_use_enzyme_pair_context = bool(enzyme_cond["inject_bee"])
        self.ts_use_enzyme_pair_context = bool(ts_use_enzyme_pair_context)
        self.use_coord_residual_head = bool(use_coord_residual_head)
        self.coord_residual_scale_A = float(coord_residual_scale_A)
        self.use_product_bond_head = bool(use_product_bond_head)
        self.use_product_reaction_center_head = bool(use_product_reaction_center_head)
        self.use_product_charge_head = bool(use_product_charge_head)
        self.use_product_change_count_head = bool(use_product_change_count_head)
        self.use_product_typed_change_count_head = bool(use_product_typed_change_count_head)
        self.use_product_degree_change_head = bool(use_product_degree_change_head)
        self.use_product_change_head = bool(use_product_change_head)
        self.use_product_quality_head = bool(use_product_quality_head)
        self.use_product_edit_action_head = bool(use_product_edit_action_head)
        self.use_product_editset_decoder = bool(use_product_editset_decoder)
        self.use_product_ar_edit_decoder = bool(use_product_ar_edit_decoder)
        self.use_product_component_selector_head = bool(use_product_component_selector_head)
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
        self.use_product_set_edit_decoder = bool(use_product_set_edit_decoder)
        self.product_ar_trim_teacher_to_valid_steps = bool(product_ar_trim_teacher_to_valid_steps)
        self.use_product_bond_state_conditioning = bool(use_product_bond_state_conditioning)
        self.product_charge_min = int(product_charge_min)
        self.product_charge_max = int(product_charge_max)
        if self.product_charge_max < self.product_charge_min:
            raise ValueError("product_charge_max must be >= product_charge_min")
        self.use_product_geometry_head = bool(use_product_geometry_head)
        self.product_residual_target_scale_A = float(product_residual_target_scale_A)
        self.product_condition_on_bond_logits = bool(product_condition_on_bond_logits)
        self.separate_product_encoder_copy = bool(separate_product_encoder_copy)
        self.product_encoder_num_layers = int(product_encoder_num_layers) if product_encoder_num_layers is not None else int(num_layers)
        self.product_encoder_activation_checkpoint = bool(product_encoder_activation_checkpoint)
        self.product_encoder_block_activation_checkpoint = bool(product_encoder_block_activation_checkpoint)
        self.use_product_bond_diffusion = bool(use_product_bond_diffusion)
        self.product_bond_diffusion_target = str(product_bond_diffusion_target or "product_bonds").lower()
        if self.product_bond_diffusion_target not in {"product_bonds", "delta_action"}:
            raise ValueError(f"unsupported product_bond_diffusion_target: {product_bond_diffusion_target}")
        self.product_delta_state_mode = str(product_delta_state_mode or "discrete").lower()
        if self.product_delta_state_mode not in {"discrete", "continuous"}:
            raise ValueError(f"unsupported product_delta_state_mode: {product_delta_state_mode}")
        self.product_delta_schedule = str(product_delta_schedule or "linear").lower()
        if self.product_delta_schedule not in {"linear", "cosine"}:
            raise ValueError(f"unsupported product_delta_schedule: {product_delta_schedule}")
        self.product_delta_num_classes = int(product_delta_num_classes)
        if self.product_delta_num_classes != int(product_bond_num_classes) + 1:
            raise ValueError(
                "product_delta_num_classes must equal product_bond_num_classes + 1 "
                f"({int(product_bond_num_classes) + 1})"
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
            OneShotBondAttentionHead(
                d_model=d_model,
                d_pair=d_pair,
                num_heads=num_heads,
                num_classes=RMCD_NUM_CLEAN_ACTIONS,
                dropout=(
                    float(dropout)
                    if one_shot_bond_dropout is None
                    else float(one_shot_bond_dropout)
                ),
            )
            if self.use_one_shot_bond_attention
            else None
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
            use_reaction_mode_diffusion=self.use_reaction_mode_diffusion,
            reaction_mode_probability_mode=self.reaction_mode_probability_mode,
            use_static_bond_guidance=self.use_static_bond_guidance,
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
        if self.ts_feasibility_encoder_timestep is not None and not (
            0 <= self.ts_feasibility_encoder_timestep < int(self.scheduler.num_timesteps)
        ):
            raise ValueError(
                "ts_feasibility_encoder_timestep must be within the diffusion schedule: "
                f"got {self.ts_feasibility_encoder_timestep}, "
                f"num_timesteps={self.scheduler.num_timesteps}"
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
        self.ts_feasibility_head = (
            TSFeasibilityHead(
                d_model=d_model,
                d_pair=d_pair,
                dropout=float(ts_feasibility_dropout),
                hidden_mult=float(ts_feasibility_hidden_mult),
                source=self.ts_feasibility_source,
                arch=str(ts_feasibility_arch),
                num_layers=int(ts_feasibility_num_layers),
                num_heads=int(ts_feasibility_num_heads) if ts_feasibility_num_heads is not None else int(num_heads),
                pair_bias_max=float(ts_feasibility_pair_bias_max),
                delta_feature_mode=str(ts_feasibility_delta_feature_mode),
                delta_pair_gate_init=float(ts_feasibility_delta_pair_gate_init),
                encoder_feature_mode=str(ts_feasibility_encoder_feature_mode),
                encoder_atom_gate_init=float(ts_feasibility_encoder_atom_gate_init),
                encoder_pair_gate_init=float(ts_feasibility_encoder_pair_gate_init),
                encoder_corrector_residual=bool(
                    ts_feasibility_encoder_corrector_residual
                ),
                encoder_corrector_gate_init=float(
                    ts_feasibility_encoder_corrector_gate_init
                ),
                global_residual=bool(ts_feasibility_global_residual),
                reactant_global_dim=int(ts_feasibility_reactant_global_dim),
                enzyme_global_dim=int(ts_feasibility_enzyme_global_dim),
                global_residual_gate_init=float(
                    ts_feasibility_global_residual_gate_init
                ),
                global_residual_scale=float(
                    ts_feasibility_global_residual_scale
                ),
                multiscale_enzyme_global=bool(
                    ts_feasibility_multiscale_enzyme_global
                ),
                multiscale_enzyme_global_gate_init=float(
                    ts_feasibility_multiscale_enzyme_global_gate_init
                ),
                dual_global_residual=bool(
                    ts_feasibility_dual_global_residual
                ),
                dual_global_reactant_dim=int(
                    ts_feasibility_dual_global_reactant_dim
                ),
                dual_global_enzyme_dim=int(
                    ts_feasibility_dual_global_enzyme_dim
                ),
                dual_global_rank=int(ts_feasibility_dual_global_rank),
                dual_global_hidden_dim=int(
                    ts_feasibility_dual_global_hidden_dim
                ),
                dual_global_gate_init=float(
                    ts_feasibility_dual_global_gate_init
                ),
                morgan_enzyme_residual=bool(
                    ts_feasibility_morgan_enzyme_residual
                ),
                morgan_reactant_dim=int(
                    ts_feasibility_morgan_reactant_dim
                ),
                morgan_enzyme_dim=int(ts_feasibility_morgan_enzyme_dim),
                morgan_rank=int(ts_feasibility_morgan_rank),
                morgan_hidden_dim=int(ts_feasibility_morgan_hidden_dim),
                morgan_gate_init=float(ts_feasibility_morgan_gate_init),
                enzyme_prior_residual=bool(
                    ts_feasibility_enzyme_prior_residual
                ),
                enzyme_prior_hidden_dim=int(
                    ts_feasibility_enzyme_prior_hidden_dim
                ),
                enzyme_prior_gate_init=float(
                    ts_feasibility_enzyme_prior_gate_init
                ),
                hierarchical_context_residual=bool(
                    ts_feasibility_hierarchical_context_residual
                ),
                hierarchical_context_meta_dim=int(
                    ts_feasibility_hierarchical_context_meta_dim
                ),
                hierarchical_context_hidden_dim=int(
                    ts_feasibility_hierarchical_context_hidden_dim
                ),
                hierarchical_context_gate_init=float(
                    ts_feasibility_hierarchical_context_gate_init
                ),
                component_hierarchy_residual=bool(
                    ts_feasibility_component_hierarchy_residual
                ),
                component_hierarchy_hidden_dim=int(
                    ts_feasibility_component_hierarchy_hidden_dim
                ),
                component_hierarchy_gate_init=float(
                    ts_feasibility_component_hierarchy_gate_init
                ),
                awsem_global_energy_residual=bool(
                    ts_feasibility_awsem_global_energy_residual
                ),
                awsem_global_energy_hidden_dim=int(
                    ts_feasibility_awsem_global_energy_hidden_dim
                ),
                awsem_global_energy_gate_init=float(
                    ts_feasibility_awsem_global_energy_gate_init
                ),
                group_context_residual=bool(
                    ts_feasibility_group_context_residual
                ),
                group_context_dim=int(ts_feasibility_group_context_dim),
                group_context_num_heads=int(
                    ts_feasibility_group_context_num_heads
                ),
                group_context_gate_init=float(
                    ts_feasibility_group_context_gate_init
                ),
                group_context_dropout=ts_feasibility_group_context_dropout,
                group_context_relative_only=bool(
                    ts_feasibility_group_context_relative_only
                ),
                group_context_residual_limit=float(
                    ts_feasibility_group_context_residual_limit
                ),
                rcgi_set_residual=bool(ts_feasibility_rcgi_set_residual),
                rcgi_set_hidden_dim=int(ts_feasibility_rcgi_set_hidden_dim),
                rcgi_set_num_heads=int(ts_feasibility_rcgi_set_num_heads),
                rcgi_set_gate_init_effective=float(
                    ts_feasibility_rcgi_set_gate_init_effective
                ),
                rcgi_set_dropout=ts_feasibility_rcgi_set_dropout,
                rcgi_set_residual_limit=float(
                    ts_feasibility_rcgi_set_residual_limit
                ),
                native_local_pair_evidence_residual=bool(
                    ts_feasibility_native_local_pair_evidence_residual
                ),
                native_local_pair_evidence_hidden_dim=int(
                    ts_feasibility_native_local_pair_evidence_hidden_dim
                ),
                native_local_pair_evidence_gate_init_effective=float(
                    ts_feasibility_native_local_pair_evidence_gate_init_effective
                ),
                hierarchical_interaction_set_residual=bool(
                    ts_feasibility_hierarchical_interaction_set_residual
                ),
                hierarchical_interaction_set_rank=int(
                    ts_feasibility_hierarchical_interaction_set_rank
                ),
                hierarchical_interaction_set_global_rank=int(
                    ts_feasibility_hierarchical_interaction_set_global_rank
                ),
                hierarchical_interaction_set_hidden_dim=int(
                    ts_feasibility_hierarchical_interaction_set_hidden_dim
                ),
                hierarchical_interaction_set_num_heads=int(
                    ts_feasibility_hierarchical_interaction_set_num_heads
                ),
                hierarchical_interaction_set_dropout=float(
                    ts_feasibility_hierarchical_interaction_set_dropout
                ),
                hierarchical_interaction_set_inner_limit=float(
                    ts_feasibility_hierarchical_interaction_set_inner_limit
                ),
                hierarchical_interaction_set_inner_temperature=float(
                    ts_feasibility_hierarchical_interaction_set_inner_temperature
                ),
                hierarchical_interaction_set_outer_limit=float(
                    ts_feasibility_hierarchical_interaction_set_outer_limit
                ),
                hierarchical_interaction_set_outer_temperature=float(
                    ts_feasibility_hierarchical_interaction_set_outer_temperature
                ),
            )
            if self.use_ts_feasibility_head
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
        if (
            self.use_product_bond_head
            or self.use_product_reaction_center_head
            or self.use_product_charge_head
            or self.use_product_change_count_head
            or self.use_product_typed_change_count_head
            or self.use_product_degree_change_head
            or self.use_product_change_head
            or self.use_product_quality_head
            or self.use_product_edit_action_head
            or self.use_product_editset_decoder
            or self.use_product_ar_edit_decoder
            or self.use_product_component_selector_head
            or (self.use_product_smiles_decoder and not self.use_product_smiles_token_encoder)
            or self.use_product_set_edit_decoder
            or self.use_product_geometry_head
        ):
            if self.separate_product_encoder_copy:
                if self.product_encoder_num_layers == int(num_layers):
                    self.product_encoder = copy.deepcopy(self.ts)
                else:
                    self.product_encoder = TSPairTransformer(
                        d_model=d_model,
                        d_pair=d_pair,
                        num_layers=self.product_encoder_num_layers,
                        num_heads=num_heads,
                        time_dim=d_model,
                        dropout=dropout,
                        pair_to_atom=True,
                        use_self_conditioning=use_self_conditioning,
                        enzyme_gate_init=ts_enzyme_gate_init,
                        atom_cross_gate_init=ts_atom_cross_gate_init,
                        use_enzyme_pair_context=False,
                        activation_checkpoint_blocks=self.product_encoder_block_activation_checkpoint,
                    )
            else:
                self.product_encoder = None
        else:
            self.product_encoder = None
        if self.product_encoder is not None and hasattr(self.product_encoder, "activation_checkpoint_blocks"):
            self.product_encoder.activation_checkpoint_blocks = self.product_encoder_block_activation_checkpoint
        self.product_enzyme_adapter = (
            ProductEnzymeAdapter(
                d_model=d_model,
                d_pair=d_pair,
                mode=str(product_enzyme_adapter_mode),
                hidden_mult=float(product_enzyme_adapter_hidden_mult),
                gate_init=float(product_enzyme_adapter_gate_init),
                scale=float(product_enzyme_adapter_scale),
            )
            if bool(use_product_enzyme_adapter)
            else None
        )
        self.product_atom_source_adapter = (
            ProductAtomSourceAdapter(
                d_model=d_model,
                vocab_size=int(
                    product_atom_source_adapter_vocab_size
                    if product_atom_source_adapter_vocab_size is not None
                    else product_smiles_vocab_size
                ),
                max_len=int(
                    product_atom_source_adapter_max_len
                    if product_atom_source_adapter_max_len is not None
                    else product_smiles_max_len
                ),
                num_layers=int(product_atom_source_adapter_num_layers),
                num_heads=int(
                    product_atom_source_adapter_num_heads
                    if product_atom_source_adapter_num_heads is not None
                    else product_smiles_num_heads
                ),
                dropout=float(
                    product_atom_source_adapter_dropout
                    if product_atom_source_adapter_dropout is not None
                    else product_smiles_dropout
                ),
                hidden_mult=float(product_atom_source_adapter_hidden_mult),
                gate_init=float(product_atom_source_adapter_gate_init),
                scale=float(product_atom_source_adapter_scale),
            )
            if bool(use_product_atom_source_adapter)
            else None
        )
        if self.use_product_bond_head:
            self.product_bond_head = ReactionGraphHead(d_pair=d_pair, num_classes=int(product_bond_num_classes))
        else:
            self.product_bond_head = None
        self.product_delta_head = (
            ReactionGraphHead(
                d_pair=d_pair,
                num_classes=self.product_delta_num_classes,
                reactant_bond_classes=int(product_bond_num_classes),
            )
            if self.use_product_bond_diffusion and self.product_bond_diffusion_target == "delta_action"
            else None
        )
        self.product_change_head = (
            ReactionGraphHead(d_pair=d_pair, num_classes=1, reactant_bond_classes=int(product_bond_num_classes))
            if self.use_product_change_head
            else None
        )
        self.product_quality_head = (
            ProductQualityHead(
                d_model=d_model,
                d_pair=d_pair,
                num_bond_classes=int(product_bond_num_classes),
                dropout=float(product_quality_dropout),
                hidden_mult=float(product_quality_hidden_mult),
            )
            if self.use_product_quality_head
            else None
        )
        self.product_edit_action_head = (
            ReactionGraphHead(d_pair=d_pair, num_classes=4)
            if self.use_product_edit_action_head
            else None
        )
        self.product_editset_decoder = (
            ProductEditSetDecoder(
                d_pair=d_pair,
                d_model=d_model,
                count_max=int(product_editset_count_max),
                dropout=float(product_editset_dropout),
                count_init_decay=float(product_editset_count_init_decay),
                count_use_pair_summary=bool(product_editset_count_use_pair_summary),
                count_summary_topk=int(product_editset_count_summary_topk),
                count_summary_init_scale=float(product_editset_count_summary_init_scale),
                count_summary_score_source=str(product_editset_count_summary_score_source),
                count_summary_main_change_weight=float(product_editset_count_summary_main_change_weight),
                count_use_pair_set_encoder=bool(product_editset_count_use_pair_set_encoder),
                count_pair_set_topk=int(product_editset_count_pair_set_topk),
                count_pair_set_init_scale=float(product_editset_count_pair_set_init_scale),
                count_pair_set_score_source=str(product_editset_count_pair_set_score_source),
                count_pair_set_main_change_weight=float(product_editset_count_pair_set_main_change_weight),
                count_pair_set_fusion=str(product_editset_count_pair_set_fusion),
                count_pair_set_use_global=bool(product_editset_count_pair_set_use_global),
                count_pair_set_gate_init=float(product_editset_count_pair_set_gate_init),
                count_pair_set_bias_decay=float(product_editset_count_pair_set_bias_decay),
                count_use_pair_histogram=bool(product_editset_count_use_pair_histogram),
                count_pair_histogram_topk=int(product_editset_count_pair_histogram_topk),
                count_pair_histogram_init_scale=float(product_editset_count_pair_histogram_init_scale),
                count_pair_histogram_score_source=str(product_editset_count_pair_histogram_score_source),
                count_pair_histogram_main_change_weight=float(product_editset_count_pair_histogram_main_change_weight),
                count_pair_histogram_fusion=str(product_editset_count_pair_histogram_fusion),
                count_pair_histogram_gate_init=float(product_editset_count_pair_histogram_gate_init),
                count_use_explicit_aux=bool(product_editset_count_use_explicit_aux),
                count_explicit_aux_ts_delta_scale_A=float(product_editset_count_explicit_aux_ts_delta_scale_A),
            )
            if self.use_product_editset_decoder
            else None
        )
        self.product_ar_edit_decoder = (
            ProductAREditDecoder(
                d_pair=d_pair,
                d_model=d_model,
                num_bond_classes=int(product_bond_num_classes),
                charge_min=int(product_charge_min),
                charge_max=int(product_charge_max),
                num_chiral_classes=int(product_ar_num_chiral_classes),
                num_stereo_classes=int(product_ar_num_stereo_classes),
                num_explicit_h_classes=int(product_ar_num_explicit_h_classes),
                max_steps=int(product_ar_max_steps),
                dropout=float(product_ar_dropout),
                hidden_mult=float(product_ar_hidden_mult),
                num_layers=int(product_ar_num_layers),
                num_heads=int(product_ar_num_heads),
                scheduled_sampling_prob=float(product_ar_scheduled_sampling_prob),
                activation_checkpoint=bool(product_ar_activation_checkpoint),
                pair_pointer=bool(product_ar_pair_pointer),
                pair_pointer_weight=float(product_ar_pair_pointer_weight),
                pair_token=bool(product_ar_pair_token),
                pair_locus_prior=bool(product_ar_pair_locus_prior),
                pair_locus_prior_weight=float(product_ar_pair_locus_prior_weight),
                atom_locus_prior=bool(product_ar_atom_locus_prior),
                atom_locus_prior_weight=float(product_ar_atom_locus_prior_weight),
                pair_logit_fusion=str(product_ar_pair_logit_fusion),
                pair_dynamic_z_weight=float(product_ar_pair_dynamic_z_weight),
                pair_static_z_weight=float(product_ar_pair_static_z_weight),
                pointer_logit_fusion=str(product_ar_pointer_logit_fusion),
                pointer_dynamic_z_weight=float(product_ar_pointer_dynamic_z_weight),
                pointer_static_z_weight=float(product_ar_pointer_static_z_weight),
                pointer_atom_prior_z_weight=float(product_ar_pointer_atom_prior_z_weight),
                pair_action_bias_weight=float(product_ar_pair_action_bias_weight),
                pair_action_bias_topk=int(product_ar_pair_action_bias_topk),
                pair_action_bias_mode=str(product_ar_pair_action_bias_mode),
                pair_action_bias_clamp=float(product_ar_pair_action_bias_clamp),
                pair_action_bias_targets=str(product_ar_pair_action_bias_targets),
                value_as_head=bool(product_ar_value_as_head),
            )
            if self.use_product_ar_edit_decoder
            else None
        )
        self.product_component_selector = (
            ProductComponentSelectorHead(
                d_model=d_model,
                scalar_dim=int(product_component_selector_scalar_dim),
                hidden_mult=float(product_component_selector_hidden_mult),
                dropout=float(product_component_selector_dropout),
            )
            if self.use_product_component_selector_head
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
        self.product_set_edit_decoder = (
            ProductSetEditDecoder(
                d_model=d_model,
                d_pair=d_pair,
                num_slots=int(product_set_num_slots),
                num_layers=int(product_set_num_layers),
                num_heads=int(product_set_num_heads),
                dropout=float(product_set_dropout),
                hidden_mult=float(product_set_hidden_mult),
                num_value_classes=int(product_set_num_value_classes),
            )
            if self.use_product_set_edit_decoder
            else None
        )
        state_classes = (
            self.product_delta_num_classes
            if self.use_product_bond_diffusion and self.product_bond_diffusion_target == "delta_action"
            else int(product_bond_num_classes)
        )
        self.product_bond_state_emb = (
            nn.Embedding(state_classes, d_pair)
            if self.use_product_bond_diffusion or self.use_product_bond_state_conditioning
            else None
        )
        self.product_delta_state_proj = (
            nn.Linear(self.product_delta_num_classes - 1, d_pair, bias=False)
            if (
                self.use_product_bond_diffusion
                and self.product_bond_diffusion_target == "delta_action"
                and self.product_delta_state_mode == "continuous"
            )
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
            nn.Sequential(nn.LayerNorm(d_model), nn.Linear(d_model, d_model), nn.GELU(), nn.Linear(d_model, 1))
            if self.use_product_reaction_center_head
            else None
        )
        self.product_charge_head = (
            nn.Sequential(
                nn.LayerNorm(d_model),
                nn.Linear(d_model, d_model),
                nn.GELU(),
                nn.Linear(d_model, self.product_charge_max - self.product_charge_min + 1),
            )
            if self.use_product_charge_head
            else None
        )
        self.product_change_count_head = (
            nn.Sequential(nn.LayerNorm(d_model), nn.Linear(d_model, d_model), nn.GELU(), nn.Linear(d_model, 1))
            if self.use_product_change_count_head
            else None
        )
        self.product_typed_change_count_head = (
            nn.Sequential(nn.LayerNorm(d_model), nn.Linear(d_model, d_model), nn.GELU(), nn.Linear(d_model, 3))
            if self.use_product_typed_change_count_head
            else None
        )
        self.product_degree_change_head = (
            nn.Sequential(nn.LayerNorm(d_model), nn.Linear(d_model, d_model), nn.GELU(), nn.Linear(d_model, 1))
            if self.use_product_degree_change_head
            else None
        )
        if self.use_product_geometry_head:
            self.product_geometry_head = PairScalarHead(d_pair=d_pair)
            self.product_bond_condition_proj = (
                nn.Sequential(
                    nn.LayerNorm(int(product_bond_num_classes)),
                    nn.Linear(int(product_bond_num_classes), d_pair),
                    nn.GELU(),
                    nn.Linear(d_pair, d_pair),
                )
                if self.product_condition_on_bond_logits
                else None
            )
        else:
            self.product_geometry_head = None
            self.product_bond_condition_proj = None

    @property
    def residual_scale_norm(self) -> float:
        return self.residual_target_scale_A / max(self.distance_scale_A, 1.0e-8)

    @property
    def product_residual_scale_norm(self) -> float:
        return self.product_residual_target_scale_A / max(self.distance_scale_A, 1.0e-8)

    @property
    def use_zero_gap_ts_process(self) -> bool:
        return self.ts_geometry_process in {"zero_gap_flow", "zero_to_gap", "gap_flow"}

    @property
    def use_ts_flow_matching(self) -> bool:
        return self.ts_geometry_process == "conditional_flow_matching"

    def ts_gap_clean_fraction(self, t: torch.Tensor) -> torch.Tensor:
        return self.scheduler.clean_fraction(t, schedule=self.ts_gap_schedule)

    def ts_flow_time(self, t: torch.Tensor) -> torch.Tensor:
        denom = max(int(self.scheduler.num_timesteps) - 1, 1)
        return (t.to(dtype=torch.float32) / float(denom)).clamp(0.0, 1.0)

    def sample_ts_flow_timesteps(self, batch_size: int, device: torch.device) -> torch.Tensor:
        t = torch.randint(0, int(self.scheduler.num_timesteps), (batch_size,), device=device, dtype=torch.long)
        draws = torch.rand((batch_size,), device=device)
        source = draws < self.ts_flow_source_mix_prob
        target = (draws >= self.ts_flow_source_mix_prob) & (
            draws < self.ts_flow_source_mix_prob + self.ts_flow_target_mix_prob
        )
        t = torch.where(source, torch.zeros_like(t), t)
        t = torch.where(target, torch.full_like(t, int(self.scheduler.num_timesteps) - 1), t)
        return t

    def reactant_feature_batch(self, batch: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
        if self.reactant_unimol2_encoder is None:
            return batch
        encoded = self.reactant_unimol2_encoder(batch)
        out = dict(batch)
        out["R_atom_rep"] = encoded["R_atom_rep"]
        out["R_pair_rep"] = encoded["R_pair_rep"]
        for key, value in encoded.items():
            if key.startswith("R_unimol2_"):
                out[key] = value
        return out

    def diffusion_target(self, batch: dict[str, torch.Tensor]) -> torch.Tensor:
        intra_scope = self.ts_geometry_scope in {"intra_component", "intra-component", "component"}
        if self.predict_type in {"x0_residual", "flow_velocity"}:
            if "D_R" not in batch:
                raise KeyError(f"{self.predict_type} predict_type requires batch['D_R']")
            target = (batch["D_TS"] - batch["D_R"]) / self.residual_scale_norm
            if intra_scope:
                if "R_same_component_pair_mask" not in batch:
                    raise KeyError("ts_geometry_scope=intra_component requires batch['R_same_component_pair_mask']")
                same = batch["R_same_component_pair_mask"].to(device=target.device).bool()
                target = torch.where(same, target, torch.zeros_like(target))
            return symmetrize_zero_diagonal(target)
        target = batch["D_TS"]
        if intra_scope:
            if "R_same_component_pair_mask" not in batch:
                raise KeyError("ts_geometry_scope=intra_component requires batch['R_same_component_pair_mask']")
            if "D_R" not in batch:
                raise KeyError("non-residual ts_geometry_scope=intra_component requires batch['D_R']")
            same = batch["R_same_component_pair_mask"].to(device=target.device).bool()
            target = torch.where(same, target, batch["D_R"].to(device=target.device, dtype=target.dtype))
        return symmetrize_zero_diagonal(target)

    def reaction_mode_pair_mask(self, batch: dict[str, torch.Tensor]) -> torch.Tensor:
        """Return the symmetric pair mask on which RMCD actions are defined."""
        if "R_atom_mask" not in batch:
            raise KeyError("RMCD requires batch['R_atom_mask']")
        valid = make_offdiag_mask(batch["R_atom_mask"]).bool()
        if "bond_valid_mask" in batch:
            bond_valid = batch["bond_valid_mask"].to(device=valid.device).bool()
            if bond_valid.shape != valid.shape:
                raise ValueError(
                    "RMCD bond_valid_mask shape mismatch: "
                    f"{tuple(bond_valid.shape)} vs {tuple(valid.shape)}"
                )
            valid = valid & bond_valid
        return valid & valid.transpose(1, 2)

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

    def build_reaction_mode_targets(
        self,
        batch: dict[str, torch.Tensor],
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Build training-only RMCD clean actions from aligned Product bonds."""
        missing = [
            key
            for key in ("R_bond_type_matrix", "P_bond_type_matrix")
            if key not in batch
        ]
        if missing:
            raise KeyError(
                "RMCD training requires aligned Product edit supervision; "
                f"missing={missing}"
            )
        has_product = batch.get("has_product_bond")
        if isinstance(has_product, torch.Tensor):
            has_product = has_product.to(device=batch["D_R"].device).bool().reshape(-1)
            if has_product.numel() != batch["D_R"].shape[0] or not bool(has_product.all().item()):
                absent = int((~has_product).sum().item()) if has_product.numel() else batch["D_R"].shape[0]
                raise ValueError(
                    "RMCD formal training requires Product bond labels for every row; "
                    f"missing_rows={absent}"
                )
        actions = self.reaction_mode_target_from_bonds(
            batch["R_bond_type_matrix"].to(device=batch["D_R"].device),
            batch["P_bond_type_matrix"].to(device=batch["D_R"].device),
        )
        valid = self.reaction_mode_pair_mask(batch)
        actions = actions.masked_fill(~valid, RMCD_KEEP)
        if torch.any(actions < 0) or torch.any(actions >= self.reaction_mode_num_clean_actions):
            raise ValueError("RMCD clean target contains an action outside [0, 5]")
        return actions, valid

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
            targets >= self.reaction_mode_num_clean_actions
        ):
            raise ValueError("one-shot clean target contains an action outside [0, 5]")
        return targets, valid

    def predict_one_shot_bonds(
        self,
        *,
        memory: dict[str, torch.Tensor],
        reactant_bonds: torch.Tensor,
    ) -> dict[str, torch.Tensor]:
        """Run the product-free attention predictor exactly once."""
        if self.one_shot_bond_head is None:
            raise RuntimeError(
                "one-shot bond head is disabled; set use_one_shot_bond_attention=true"
            )
        before = int(self.one_shot_bond_head.forward_calls)
        prediction = self.one_shot_bond_head(
            r0=memory["R0"],
            e_cond=memory["E_cond"],
            b_rr0=memory["B_RR0"],
            b_re0=memory["B_RE0"],
            atom_mask=memory["R_atom_mask"],
            e_mask=memory["E_pocket_mask"],
            reactant_bonds=reactant_bonds,
        )
        calls = int(self.one_shot_bond_head.forward_calls) - before
        if calls != 1:
            raise RuntimeError(
                f"one-shot bond predictor forward-count invariant failed: {calls}"
            )
        reference = prediction["logits"]
        prediction["forward_count"] = reference.new_tensor(float(calls))
        prediction["bond_diffusion_nfe"] = reference.new_zeros(())
        return prediction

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

    def apply_reaction_mode_actions(
        self,
        reactant_bonds: torch.Tensor,
        actions: torch.Tensor,
    ) -> torch.Tensor:
        """Decode the six clean RMCD actions back to a Product bond matrix."""
        reactant = self._clean_bond_matrix(reactant_bonds, num_classes=4)
        action = actions.to(device=reactant.device).long()
        if torch.any(action < 0) or torch.any(action >= self.reaction_mode_num_clean_actions):
            raise ValueError("cannot decode RMCD MASK or an out-of-range clean action")
        product = torch.where(action == RMCD_KEEP, reactant, action - 1)
        return self._clean_bond_matrix(product, num_classes=4)

    def masked_reaction_mode_state(
        self,
        batch: dict[str, torch.Tensor],
        *,
        valid_pair_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Create the Product-free terminal RMCD state: MASK on valid pairs."""
        valid = self.reaction_mode_pair_mask(batch) if valid_pair_mask is None else valid_pair_mask.bool()
        state = torch.full(
            valid.shape,
            RMCD_KEEP,
            device=valid.device,
            dtype=torch.long,
        )
        return state.masked_fill(valid, self.reaction_mode_mask_index)

    def product_diffusion_target(self, batch: dict[str, torch.Tensor]) -> torch.Tensor:
        if "D_P" not in batch:
            raise KeyError("Product geometry diffusion requires batch['D_P']")
        if "D_R" not in batch:
            raise KeyError("Product geometry diffusion requires batch['D_R']")
        return symmetrize_zero_diagonal((batch["D_P"] - batch["D_R"]) / self.product_residual_scale_norm)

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
        if self.use_reaction_mode_diffusion:
            if reaction_mode_state is None:
                raise ValueError("RMCD denoising requires an explicit reaction_mode_state")
            if "R_bond_type_matrix" not in batch:
                raise KeyError("RMCD denoising requires reactant bonds but never Product bonds")
            reaction_mode_kwargs = {
                "reaction_mode_state": reaction_mode_state,
                "reaction_mode_valid_mask": self.reaction_mode_pair_mask(batch),
                "reactant_bonds": batch["R_bond_type_matrix"].to(device=t_t.device),
            }
            if reaction_mode_self_condition is not None:
                reaction_mode_kwargs["reaction_mode_self_condition"] = reaction_mode_self_condition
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
        if self.use_ts_flow_matching:
            velocity_hat = symmetrize_zero_diagonal(out["eps_hat_T"])
            flow_time = self.ts_flow_time(t).to(device=t_t.device, dtype=t_t.dtype)
            view = (t_t.shape[0],) + (1,) * (t_t.ndim - 1)
            delta_hat1 = symmetrize_zero_diagonal(t_t + (1.0 - flow_time).view(view) * velocity_hat)
            t_hat0 = symmetrize_zero_diagonal(batch["D_R"] + self.residual_scale_norm * delta_hat1)
            out["flow_velocity_hat"] = velocity_hat
            out["flow_time_s"] = flow_time
            out["flow_x1_hat"] = delta_hat1
            out["delta_hat_0"] = delta_hat1
            out["diffusion_x0_hat"] = delta_hat1
            out["eps_hat_T"] = velocity_hat
            out["T_hat_0"] = t_hat0
        elif self.predict_type == "x0_residual":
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
            if self.use_zero_gap_ts_process:
                frac = self.ts_gap_clean_fraction(t).to(device=t_t.device, dtype=t_t.dtype).clamp(0.0, 1.0)
                view = (t_t.shape[0],) + (1,) * (t_t.ndim - 1)
                eps_hat = symmetrize_zero_diagonal(frac.view(view) * delta_hat0)
                out["gap_state_hat"] = eps_hat
            else:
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
        else:
            eps_hat = symmetrize_zero_diagonal(out["eps_hat_T"])
            t_hat0 = self.scheduler.predict_x0(t_t, eps_hat, t)
            out["eps_hat_T"] = eps_hat
            out["diffusion_x0_hat"] = t_hat0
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
        self,
        batch: dict[str, torch.Tensor],
        t: torch.Tensor | None = None,
        noise: torch.Tensor | None = None,
        *,
        task: str = "ts",
        reaction_mode_generator: torch.Generator | None = None,
        product_bond_logits: torch.Tensor | None = None,
        product_bond_state: torch.Tensor | None = None,
        product_ts_guide_source: str = "predicted",
        product_ts_guide_mode: str | None = None,
        product_ts_guide_oracle_prob: float = 0.0,
        teacher_force_bonds: bool = False,
    ) -> dict[str, torch.Tensor]:
        task_name = str(task or "ts").lower()
        if task_name in {"ts", "stage1_ts"}:
            return self.forward_ts(
                batch,
                t=t,
                noise=noise,
                reaction_mode_generator=reaction_mode_generator,
            )
        if task_name in {"ts_feasibility", "feasibility", "ts_discriminator", "discriminator"}:
            return self.forward_ts_feasibility(batch, t=t)
        if task_name in {"product_bonds", "product_bond", "bonds"}:
            return self.forward_product_bonds(
                batch,
                bond_state=product_bond_state,
                t=t,
                ts_guide_source=product_ts_guide_source,
                ts_guide_mode=product_ts_guide_mode,
                ts_guide_oracle_prob=product_ts_guide_oracle_prob,
            )
        if task_name in {"product_bond_diffusion", "product_categorical_bond_diffusion", "categorical_bond_diffusion"}:
            return self.forward_product_bond_diffusion(
                batch,
                t=t,
                product_bond_state=product_bond_state,
                ts_guide_source=product_ts_guide_source,
                ts_guide_mode=product_ts_guide_mode,
                ts_guide_oracle_prob=product_ts_guide_oracle_prob,
            )
        if task_name in {"product_ar_edits", "product_ar", "ar_edits", "typed_ar_edits"}:
            return self.forward_product_ar_edits(
                batch,
                t=t,
                ts_guide_source=product_ts_guide_source,
                ts_guide_mode=product_ts_guide_mode,
                ts_guide_oracle_prob=product_ts_guide_oracle_prob,
            )
        if task_name in {"product_smiles", "smiles_ar", "smiles"}:
            return self.forward_product_smiles(
                batch,
                t=t,
                ts_guide_source=product_ts_guide_source,
                ts_guide_mode=product_ts_guide_mode,
                ts_guide_oracle_prob=product_ts_guide_oracle_prob,
            )
        if task_name in {"product_set_edits", "set_edits", "edit_set_slots"}:
            return self.forward_product_set_edits(
                batch,
                t=t,
                ts_guide_source=product_ts_guide_source,
                ts_guide_mode=product_ts_guide_mode,
                ts_guide_oracle_prob=product_ts_guide_oracle_prob,
            )
        if task_name in {"product_geometry", "product_geom", "product_diffusion"}:
            return self.forward_product_geometry(
                batch,
                t=t,
                noise=noise,
                product_bond_logits=product_bond_logits,
                teacher_force_bonds=teacher_force_bonds,
            )
        raise ValueError(f"unsupported forward task: {task}")

    def sync_product_encoder_from_ts(self) -> None:
        if self.product_encoder is not None:
            source = self.ts.state_dict()
            target = self.product_encoder.state_dict()
            if set(source) == set(target) and all(
                tuple(source[name].shape) == tuple(tensor.shape) for name, tensor in target.items()
            ):
                self.product_encoder.load_state_dict(source, strict=True)
            else:
                compatible = {
                    name: tensor
                    for name, tensor in source.items()
                    if name in target and tuple(target[name].shape) == tuple(tensor.shape)
                }
                self.product_encoder.load_state_dict(compatible, strict=False)

    def init_product_atom_source_adapter_from_smiles_decoder(self) -> list[str]:
        adapter = self.product_atom_source_adapter
        decoder = self.product_smiles_decoder
        if adapter is None or decoder is None:
            return []
        copied: list[str] = []

        def _copy_module(name: str, target: nn.Module, source: nn.Module) -> None:
            source_state = source.state_dict()
            target_state = target.state_dict()
            compatible = {
                key: value
                for key, value in source_state.items()
                if key in target_state and tuple(target_state[key].shape) == tuple(value.shape)
            }
            if compatible:
                target.load_state_dict(compatible, strict=False)
                copied.append(name)

        _copy_module("token_emb", adapter.token_emb, decoder.token_emb)
        _copy_module("pos_emb", adapter.pos_emb, decoder.pos_emb)
        for idx, (target_layer, source_layer) in enumerate(zip(adapter.source_layers, decoder.source_layers)):
            _copy_module(f"source_layers.{idx}", target_layer, source_layer)
        _copy_module("source_norm", adapter.source_norm, decoder.source_norm)
        return copied

    def _clean_bond_matrix(self, bonds: torch.Tensor, *, num_classes: int | None = None) -> torch.Tensor:
        max_class = int(num_classes if num_classes is not None else max(int(self.product_charge_max), 4))
        out = bonds.to(device=bonds.device).long().clamp(0, max_class)
        n = out.shape[-1]
        out = torch.maximum(out, out.transpose(1, 2))
        eye = torch.eye(n, device=out.device, dtype=torch.bool).view(1, n, n)
        return out.masked_fill(eye, 0)

    def q_sample_product_bonds(
        self,
        batch: dict[str, torch.Tensor],
        t: torch.Tensor,
        *,
        generator: torch.Generator | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if self.product_bond_head is None:
            raise RuntimeError("product bond head is disabled; set model.use_product_bond_head=true")
        num_classes = int(self.product_bond_head.head[-1].out_features)
        target = self._clean_bond_matrix(batch["P_bond_type_matrix"].to(device=batch["D_R"].device), num_classes=num_classes - 1)
        if "R_bond_type_matrix" in batch:
            reactant = self._clean_bond_matrix(batch["R_bond_type_matrix"].to(device=batch["D_R"].device), num_classes=num_classes - 1)
        else:
            reactant = torch.zeros_like(target)
        if self.product_bond_diffusion_target == "delta_action":
            delta_target = self.product_delta_action_target(reactant, target)
            clean_fraction = self.product_delta_clean_fraction(t).to(device=target.device, dtype=torch.float32)
            if self.product_delta_state_mode == "continuous":
                delta_one_hot = torch.nn.functional.one_hot(
                    delta_target.clamp(0, self.product_delta_num_classes - 1),
                    num_classes=self.product_delta_num_classes,
                )[..., 1:].to(dtype=batch["D_R"].dtype)
                view = (delta_target.shape[0],) + (1,) * (delta_one_hot.ndim - 1)
                state = delta_one_hot * clean_fraction.view(view)
                if "bond_valid_mask" in batch:
                    valid = batch["bond_valid_mask"].to(device=state.device).bool()
                    state = state.masked_fill(~valid.unsqueeze(-1), 0.0)
                return state, clean_fraction

            bsz, n, _ = delta_target.shape
            tri_i, tri_j = torch.triu_indices(n, n, offset=1, device=target.device)
            keep = (
                torch.rand((bsz, tri_i.numel()), device=target.device, generator=generator)
                < clean_fraction.view(-1, 1)
            )
            values = torch.where(
                keep,
                delta_target[:, tri_i, tri_j],
                torch.zeros_like(delta_target[:, tri_i, tri_j]),
            )
            if torch.any(t == 0):
                values = torch.where(
                    (t == 0).view(-1, 1),
                    delta_target[:, tri_i, tri_j],
                    values,
                )
            if torch.any(t == int(self.scheduler.num_timesteps) - 1):
                values = torch.where(
                    (t == int(self.scheduler.num_timesteps) - 1).view(-1, 1),
                    torch.zeros_like(values),
                    values,
                )
            state = torch.zeros_like(delta_target)
            state[:, tri_i, tri_j] = values
            state[:, tri_j, tri_i] = values
            if "bond_valid_mask" in batch:
                valid = batch["bond_valid_mask"].to(device=state.device).bool()
                state = state.masked_fill(~valid, 0)
            return state, clean_fraction

        bsz, n, _ = target.shape
        tri_i, tri_j = torch.triu_indices(n, n, offset=1, device=target.device)
        alpha_bar = self.scheduler.alpha_bar(t).to(device=target.device, dtype=torch.float32).clamp(0.0, 1.0)
        keep = torch.rand((bsz, tri_i.numel()), device=target.device, generator=generator) < alpha_bar.view(-1, 1)
        values = torch.where(keep, target[:, tri_i, tri_j], reactant[:, tri_i, tri_j])
        if torch.any(t == 0):
            clean_rows = (t == 0).view(-1, 1)
            values = torch.where(clean_rows, target[:, tri_i, tri_j], values)
        state = reactant.clone()
        state[:, tri_i, tri_j] = values
        state[:, tri_j, tri_i] = values
        if "bond_valid_mask" in batch:
            valid = batch["bond_valid_mask"].to(device=state.device).bool()
            state = state.masked_fill(~valid, 0)
        return state, alpha_bar

    def product_delta_clean_fraction(self, t: torch.Tensor) -> torch.Tensor:
        denom = max(int(self.scheduler.num_timesteps) - 1, 1)
        progress = 1.0 - t.to(dtype=torch.float32) / float(denom)
        progress = progress.clamp(0.0, 1.0)
        if self.product_delta_schedule == "cosine":
            progress = torch.sin(progress * torch.pi * 0.5).pow(2)
        return progress

    def product_delta_action_target(
        self,
        reactant: torch.Tensor,
        product: torch.Tensor,
    ) -> torch.Tensor:
        reactant_t = reactant.long()
        product_t = product.long().clamp(0, self.product_delta_num_classes - 2)
        return torch.where(product_t == reactant_t, torch.zeros_like(product_t), product_t + 1)

    def apply_product_delta_actions(
        self,
        reactant: torch.Tensor,
        actions: torch.Tensor,
    ) -> torch.Tensor:
        reactant_t = reactant.long().clamp(0, self.product_delta_num_classes - 2)
        actions_t = actions.long().clamp(0, self.product_delta_num_classes - 1)
        product = torch.where(actions_t > 0, actions_t - 1, reactant_t)
        return self._clean_bond_matrix(product, num_classes=self.product_delta_num_classes - 2)

    def product_delta_logits_to_product_logits(
        self,
        delta_logits: torch.Tensor,
        reactant: torch.Tensor,
    ) -> torch.Tensor:
        action_logprob = torch.log_softmax(delta_logits.float(), dim=-1).to(dtype=delta_logits.dtype)
        reactant_t = reactant.to(device=delta_logits.device).long().clamp(0, action_logprob.shape[-1] - 2)
        no_edit_logprob = action_logprob[..., 0]
        neg_inf = torch.finfo(action_logprob.dtype).min
        product_class_logprobs: list[torch.Tensor] = []
        for bond_class in range(action_logprob.shape[-1] - 1):
            same_class = torch.where(
                reactant_t == bond_class,
                no_edit_logprob,
                no_edit_logprob.new_full((), neg_inf),
            )
            product_class_logprobs.append(torch.logaddexp(action_logprob[..., bond_class + 1], same_class))
        return torch.stack(product_class_logprobs, dim=-1).to(dtype=delta_logits.dtype)

    def _product_bond_state_pair_bias(self, bond_state: torch.Tensor) -> torch.Tensor:
        if bond_state.ndim == 4:
            if self.product_delta_state_proj is None:
                raise RuntimeError("continuous Product delta state projection is disabled")
            state = bond_state.to(
                device=self.product_delta_state_proj.weight.device,
                dtype=self.product_delta_state_proj.weight.dtype,
            )
            return symmetrize_pair(self.product_delta_state_proj(state))
        if self.product_bond_state_emb is None:
            raise RuntimeError("product bond diffusion is disabled; set model.use_product_bond_diffusion=true")
        state = bond_state.to(device=self.product_bond_state_emb.weight.device).long()
        state = state.clamp(0, self.product_bond_state_emb.num_embeddings - 1)
        return symmetrize_pair(self.product_bond_state_emb(state))

    def _predict_ts_guidance_once(
        self,
        batch: dict[str, torch.Tensor],
        memory: dict[str, torch.Tensor],
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        guide_t = int(self.scheduler.num_timesteps) - 1 if self.use_zero_gap_ts_process else 0
        t0 = torch.full((batch["D_R"].shape[0],), guide_t, device=batch["D_R"].device, dtype=torch.long)
        if self.predict_type in {"x0_residual", "flow_velocity"}:
            ts_state = torch.zeros_like(batch["D_R"])
        else:
            ts_state = batch["D_R"]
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
        elif self.use_one_shot_bond_attention:
            if "R_bond_type_matrix" not in batch:
                raise KeyError(
                    "one-shot TS guidance requires reactant bond features"
                )
            bond_prediction = self.predict_one_shot_bonds(
                memory=memory,
                reactant_bonds=batch["R_bond_type_matrix"],
            )
            bond_probability = bond_prediction["probability"].detach()
        grad_enabled = bool(torch.is_grad_enabled() and not self.product_ts_guide_detach)
        with torch.set_grad_enabled(grad_enabled):
            if (
                self.product_ts_guide_activation_checkpoint
                and self.training
                and not self.use_zero_gap_ts_process
                and not self.use_ts_flow_matching
                and not self.use_reaction_mode_diffusion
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
                if self.predict_type == "x0_residual":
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
                    eps_hat = symmetrize_zero_diagonal(out["eps_hat_T"])
                    out["eps_hat_T"] = eps_hat
                    out["diffusion_x0_hat"] = self.scheduler.predict_x0(ts_state, eps_hat, t0)
                    out["T_hat_0"] = out["diffusion_x0_hat"]
            else:
                mode_state = self.masked_reaction_mode_state(batch) if self.use_reaction_mode_diffusion else None
                out = self.denoise_ts_state(
                    batch,
                    memory=memory,
                    t_t=ts_state,
                    t=t0,
                    self_condition=None,
                    bond_probability=bond_probability,
                    reaction_latent=reaction_latent,
                    **(
                        {
                            "reaction_mode_state": mode_state,
                            "reaction_mode_self_condition": None,
                        }
                        if self.use_reaction_mode_diffusion
                        else {}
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
        encoder = self.product_encoder if self.product_encoder is not None else self.ts
        timestep = (
            t.to(device=batch["D_R"].device, dtype=torch.long)
            if t is not None
            else torch.zeros((batch["D_R"].shape[0],), device=batch["D_R"].device, dtype=torch.long)
        )
        r0 = memory["R0"]
        b_rr0 = memory["B_RR0"]
        if self.product_enzyme_adapter is not None:
            r0, b_rr0 = self.product_enzyme_adapter(
                r0,
                b_rr0,
                memory["B_RE0"],
                memory["R_atom_mask"],
                memory["E_pocket_mask"],
            )
        if self.product_atom_source_adapter is not None:
            r0 = self.product_atom_source_adapter(
                r0,
                memory["R_atom_mask"],
                batch.get("reactant_smiles_token_id"),
                batch.get("reactant_smiles_valid_mask"),
            )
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
        if self.product_encoder_activation_checkpoint and torch.is_grad_enabled() and self.training:
            def _encoder_fn(
                t_t_in: torch.Tensor,
                r0_in: torch.Tensor,
                e_cond_in: torch.Tensor,
                b_rr0_in: torch.Tensor,
                b_re0_in: torch.Tensor,
            ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
                enc = encoder(
                    t_t=t_t_in,
                    r0=r0_in,
                    e_cond=e_cond_in,
                    b_rr0=b_rr0_in,
                    b_re0=b_re0_in,
                    atom_mask=memory["R_atom_mask"],
                    e_mask=memory["E_pocket_mask"],
                    timestep=timestep,
                    self_condition=None,
                )
                return enc["H_T"], enc["R_TS_final"], enc["eps_hat_T"]

            h_t, r_final, eps_hat = activation_checkpoint(
                _encoder_fn,
                batch["D_R"],
                r0,
                memory["E_cond"],
                b_rr0,
                memory["B_RE0"],
                use_reentrant=False,
            )
            enc_out = {"H_T": h_t, "R_TS_final": r_final, "eps_hat_T": eps_hat}
        else:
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
        if self.product_enzyme_adapter is not None:
            if self.product_enzyme_adapter.atom_gate is not None:
                out["product_enzyme_adapter_atom_gate"] = torch.tanh(self.product_enzyme_adapter.atom_gate).to(
                    device=batch["D_R"].device,
                    dtype=batch["D_R"].dtype,
                )
            if self.product_enzyme_adapter.pair_gate is not None:
                out["product_enzyme_adapter_pair_gate"] = torch.tanh(self.product_enzyme_adapter.pair_gate).to(
                    device=batch["D_R"].device,
                    dtype=batch["D_R"].dtype,
                )
        if self.product_atom_source_adapter is not None:
            out["product_atom_source_adapter_gate"] = torch.tanh(self.product_atom_source_adapter.gate).to(
                device=batch["D_R"].device,
                dtype=batch["D_R"].dtype,
            )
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
        if self.product_rc_head is not None:
            out["product_rc_logits"] = self.product_rc_head(out["R_TS_final"]).squeeze(-1)
        out["product_smiles_teacher_steps_used"] = torch.tensor(
            float(logits.shape[1]),
            device=out["R_TS_final"].device,
            dtype=out["R_TS_final"].dtype,
        )
        return out

    def forward_product_set_edits(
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
        if self.product_set_edit_decoder is None:
            raise RuntimeError("set model.use_product_set_edit_decoder=true for Product set edit decoder")
        out = self.forward_product_encoder_memory(
            batch,
            t=t,
            ts_pair_bias=ts_pair_bias,
            ts_guide_distance=ts_guide_distance,
            ts_guide_source=ts_guide_source,
            ts_guide_mode=ts_guide_mode,
            ts_guide_oracle_prob=ts_guide_oracle_prob,
        )
        reactant_bond = batch.get("R_bond_type_matrix")
        if reactant_bond is None:
            reactant_bond = torch.zeros_like(batch["D_R"], dtype=torch.long)
        set_out = self.product_set_edit_decoder(
            out["H_T"],
            out["R_TS_final"],
            out["R_atom_mask"],
            reactant_bond=reactant_bond,
        )
        out.update(set_out)
        if self.product_rc_head is not None:
            out["product_rc_logits"] = self.product_rc_head(out["R_TS_final"]).squeeze(-1)
        return out

    def forward_product_bonds(
        self,
        batch: dict[str, torch.Tensor],
        *,
        bond_state: torch.Tensor | None = None,
        t: torch.Tensor | None = None,
        ts_pair_bias: torch.Tensor | None = None,
        ts_guide_distance: torch.Tensor | None = None,
        ts_guide_source: str = "none",
        ts_guide_mode: str | None = None,
        ts_guide_oracle_prob: float = 0.0,
    ) -> dict[str, torch.Tensor]:
        if self.product_bond_head is None:
            raise RuntimeError("product bond head is disabled; set model.use_product_bond_head=true")
        feature_batch = self.reactant_feature_batch(batch)
        memory = self.memory(feature_batch)
        encoder = self.product_encoder if self.product_encoder is not None else self.ts
        timestep = (
            t.to(device=batch["D_R"].device, dtype=torch.long)
            if t is not None
            else torch.zeros((batch["D_R"].shape[0],), device=batch["D_R"].device, dtype=torch.long)
        )
        b_rr0 = memory["B_RR0"]
        if bond_state is not None:
            b_rr0 = symmetrize_pair(b_rr0 + self._product_bond_state_pair_bias(bond_state).to(dtype=b_rr0.dtype))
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
            b_rr0 = symmetrize_pair(b_rr0 + ts_pair_bias.to(device=b_rr0.device, dtype=b_rr0.dtype))
            used_ts_guidance = torch.ones((), device=batch["D_R"].device, dtype=batch["D_R"].dtype)
        if self.product_encoder_activation_checkpoint and torch.is_grad_enabled() and self.training:
            def _encoder_fn(
                t_t_in: torch.Tensor,
                r0_in: torch.Tensor,
                e_cond_in: torch.Tensor,
                b_rr0_in: torch.Tensor,
                b_re0_in: torch.Tensor,
            ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
                enc = encoder(
                    t_t=t_t_in,
                    r0=r0_in,
                    e_cond=e_cond_in,
                    b_rr0=b_rr0_in,
                    b_re0=b_re0_in,
                    atom_mask=memory["R_atom_mask"],
                    e_mask=memory["E_pocket_mask"],
                    timestep=timestep,
                    self_condition=None,
                )
                return enc["H_T"], enc["R_TS_final"], enc["eps_hat_T"]

            h_t, r_final, eps_hat = activation_checkpoint(
                _encoder_fn,
                batch["D_R"],
                memory["R0"],
                memory["E_cond"],
                b_rr0,
                memory["B_RE0"],
                use_reentrant=False,
            )
            enc_out = {"H_T": h_t, "R_TS_final": r_final, "eps_hat_T": eps_hat}
        else:
            enc_out = encoder(
                t_t=batch["D_R"],
                r0=memory["R0"],
                e_cond=memory["E_cond"],
                b_rr0=b_rr0,
                b_re0=memory["B_RE0"],
                atom_mask=memory["R_atom_mask"],
                e_mask=memory["E_pocket_mask"],
                timestep=timestep,
                self_condition=None,
            )
        delta_logits = None
        if self.product_delta_head is not None:
            delta_logits = self.product_delta_head(enc_out["H_T"], batch.get("R_bond_type_matrix"))
            reactant_bonds = batch.get("R_bond_type_matrix")
            if reactant_bonds is None:
                reactant_bonds = torch.zeros(
                    delta_logits.shape[:-1],
                    device=delta_logits.device,
                    dtype=torch.long,
                )
            logits = self.product_delta_logits_to_product_logits(delta_logits, reactant_bonds)
        else:
            logits = self.product_bond_head(enc_out["H_T"], batch.get("R_bond_type_matrix"))
        out: dict[str, torch.Tensor] = {
            **memory,
            **enc_out,
            "B_RR_product": b_rr0,
            "product_bond_logits": logits,
            "product_bond_t": timestep,
            "product_ts_guidance_used": used_ts_guidance,
        }
        if delta_logits is not None:
            out["product_delta_logits"] = delta_logits
        if self.product_change_head is not None:
            out["product_change_logits"] = self.product_change_head(
                enc_out["H_T"],
                batch.get("R_bond_type_matrix"),
            ).squeeze(-1)
        if self.product_edit_action_head is not None:
            out["product_edit_action_logits"] = self.product_edit_action_head(enc_out["H_T"], batch.get("R_bond_type_matrix"))
        if bond_state is not None:
            out["product_bond_state"] = bond_state
        if d_hat_ts is not None:
            out["product_ts_guidance_distance"] = d_hat_ts
        if self.product_rc_head is not None:
            out["product_rc_logits"] = self.product_rc_head(enc_out["R_TS_final"]).squeeze(-1)
        if self.product_charge_head is not None:
            out["product_charge_logits"] = self.product_charge_head(enc_out["R_TS_final"])
        if self.product_change_count_head is not None:
            atom_mask = memory["R_atom_mask"].to(device=enc_out["R_TS_final"].device, dtype=enc_out["R_TS_final"].dtype)
            pooled = (enc_out["R_TS_final"] * atom_mask.unsqueeze(-1)).sum(dim=1)
            pooled = pooled / atom_mask.sum(dim=1, keepdim=True).clamp_min(1.0)
            out["product_change_count_logit"] = self.product_change_count_head(pooled).squeeze(-1)
            if self.product_typed_change_count_head is not None:
                out["product_typed_change_count_logit"] = self.product_typed_change_count_head(pooled)
        elif self.product_typed_change_count_head is not None:
            atom_mask = memory["R_atom_mask"].to(device=enc_out["R_TS_final"].device, dtype=enc_out["R_TS_final"].dtype)
            pooled = (enc_out["R_TS_final"] * atom_mask.unsqueeze(-1)).sum(dim=1)
            pooled = pooled / atom_mask.sum(dim=1, keepdim=True).clamp_min(1.0)
            out["product_typed_change_count_logit"] = self.product_typed_change_count_head(pooled)
        if self.product_degree_change_head is not None:
            out["product_degree_change"] = self.product_degree_change_head(enc_out["R_TS_final"]).squeeze(-1)
        if self.product_quality_head is not None:
            out.update(
                self.product_quality_head(
                    enc_out["H_T"],
                    enc_out["R_TS_final"],
                    memory["R_atom_mask"],
                    logits,
                    reactant_bonds=batch.get("R_bond_type_matrix"),
                    timestep=timestep,
                )
            )
        if self.product_editset_decoder is not None:
            ts_delta_a = None
            if d_hat_ts is not None:
                d_hat = d_hat_ts.to(device=enc_out["H_T"].device, dtype=enc_out["H_T"].dtype)
                d_r = batch["D_R"].to(device=enc_out["H_T"].device, dtype=enc_out["H_T"].dtype)
                ts_delta_a = symmetrize_zero_diagonal((d_hat - d_r) * float(self.distance_scale_A))
            out.update(
                self.product_editset_decoder(
                    enc_out["H_T"],
                    enc_out["R_TS_final"],
                    memory["R_atom_mask"],
                    batch.get("R_bond_type_matrix"),
                    main_change_score=out.get("product_change_logits"),
                    rc_logits=out.get("product_rc_logits"),
                    degree_change=out.get("product_degree_change"),
                    ts_delta=ts_delta_a,
                )
            )
        return out

    def forward_product_ar_edits(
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
        if self.product_ar_edit_decoder is None:
            raise RuntimeError("set model.use_product_ar_edit_decoder=true for StageB Product AR edits")
        feature_batch = self.reactant_feature_batch(batch)
        memory = self.memory(feature_batch)
        encoder = self.product_encoder if self.product_encoder is not None else self.ts
        timestep = (
            t.to(device=batch["D_R"].device, dtype=torch.long)
            if t is not None
            else torch.zeros((batch["D_R"].shape[0],), device=batch["D_R"].device, dtype=torch.long)
        )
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
            b_rr0 = symmetrize_pair(b_rr0 + ts_pair_bias.to(device=b_rr0.device, dtype=b_rr0.dtype))
            used_ts_guidance = torch.ones((), device=batch["D_R"].device, dtype=batch["D_R"].dtype)
        if self.product_encoder_activation_checkpoint and torch.is_grad_enabled() and self.training:
            def _encoder_fn(
                t_t_in: torch.Tensor,
                r0_in: torch.Tensor,
                e_cond_in: torch.Tensor,
                b_rr0_in: torch.Tensor,
                b_re0_in: torch.Tensor,
            ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
                enc = encoder(
                    t_t=t_t_in,
                    r0=r0_in,
                    e_cond=e_cond_in,
                    b_rr0=b_rr0_in,
                    b_re0=b_re0_in,
                    atom_mask=memory["R_atom_mask"],
                    e_mask=memory["E_pocket_mask"],
                    timestep=timestep,
                    self_condition=None,
                )
                return enc["H_T"], enc["R_TS_final"], enc["eps_hat_T"]

            h_t, r_final, eps_hat = activation_checkpoint(
                _encoder_fn,
                batch["D_R"],
                memory["R0"],
                memory["E_cond"],
                b_rr0,
                memory["B_RE0"],
                use_reentrant=False,
            )
            enc_out = {"H_T": h_t, "R_TS_final": r_final, "eps_hat_T": eps_hat}
        else:
            enc_out = encoder(
                t_t=batch["D_R"],
                r0=memory["R0"],
                e_cond=memory["E_cond"],
                b_rr0=b_rr0,
                b_re0=memory["B_RE0"],
                atom_mask=memory["R_atom_mask"],
                e_mask=memory["E_pocket_mask"],
                timestep=timestep,
                self_condition=None,
            )
        reactant_bond = batch.get("R_bond_type_matrix")
        if reactant_bond is None:
            reactant_bond = torch.zeros_like(batch["D_R"], dtype=torch.long)
        teacher_action_type = batch.get("product_ar_action_type")
        teacher_atom_i = batch.get("product_ar_atom_i")
        teacher_atom_j = batch.get("product_ar_atom_j")
        teacher_value = batch.get("product_ar_value")
        teacher_valid_mask = batch.get("product_ar_valid_mask")
        teacher_flat_token_id = batch.get("product_ar_flat_token_id")
        teacher_flat_atom = batch.get("product_ar_flat_atom")
        teacher_flat_is_atom = batch.get("product_ar_flat_is_atom")
        teacher_flat_pair = batch.get("product_ar_flat_pair")
        teacher_flat_is_pair = batch.get("product_ar_flat_is_pair")
        teacher_flat_valid_mask = batch.get("product_ar_flat_valid_mask")
        teacher_steps_used = None
        if (
            self.product_ar_trim_teacher_to_valid_steps
            and teacher_action_type is not None
            and teacher_valid_mask is not None
        ):
            valid_mask = teacher_valid_mask.to(device=teacher_action_type.device).bool()
            if valid_mask.ndim != 2:
                raise ValueError(f"product_ar_valid_mask must have shape (batch, steps), got {tuple(valid_mask.shape)}")
            active_cols = valid_mask.any(dim=0).nonzero(as_tuple=False)
            if active_cols.numel() > 0:
                teacher_steps_used = int(active_cols[-1].item()) + 1
            else:
                teacher_steps_used = 1
            teacher_steps_used = max(1, min(int(teacher_steps_used), int(teacher_action_type.shape[1])))
            teacher_action_type = teacher_action_type[:, :teacher_steps_used]
            if teacher_atom_i is not None:
                teacher_atom_i = teacher_atom_i[:, :teacher_steps_used]
            if teacher_atom_j is not None:
                teacher_atom_j = teacher_atom_j[:, :teacher_steps_used]
            if teacher_value is not None:
                teacher_value = teacher_value[:, :teacher_steps_used]
            if teacher_valid_mask is not None:
                teacher_valid_mask = teacher_valid_mask[:, :teacher_steps_used]
        flat_steps_used = None
        if (
            self.product_ar_trim_teacher_to_valid_steps
            and teacher_flat_token_id is not None
            and teacher_flat_valid_mask is not None
        ):
            flat_valid = teacher_flat_valid_mask.to(device=teacher_flat_token_id.device).bool()
            if flat_valid.ndim != 2:
                raise ValueError(
                    f"product_ar_flat_valid_mask must have shape (batch, steps), got {tuple(flat_valid.shape)}"
                )
            active_cols = flat_valid.any(dim=0).nonzero(as_tuple=False)
            flat_steps_used = int(active_cols[-1].item()) + 1 if active_cols.numel() > 0 else 1
            flat_steps_used = max(1, min(int(flat_steps_used), int(teacher_flat_token_id.shape[1])))
            teacher_flat_token_id = teacher_flat_token_id[:, :flat_steps_used]
            if teacher_flat_atom is not None:
                teacher_flat_atom = teacher_flat_atom[:, :flat_steps_used]
            if teacher_flat_is_atom is not None:
                teacher_flat_is_atom = teacher_flat_is_atom[:, :flat_steps_used]
            if teacher_flat_pair is not None:
                teacher_flat_pair = teacher_flat_pair[:, :flat_steps_used]
            if teacher_flat_is_pair is not None:
                teacher_flat_is_pair = teacher_flat_is_pair[:, :flat_steps_used]
            teacher_flat_valid_mask = teacher_flat_valid_mask[:, :flat_steps_used]
        ar_out = self.product_ar_edit_decoder(
            enc_out["H_T"],
            enc_out["R_TS_final"],
            memory["R_atom_mask"],
            reactant_bond=reactant_bond,
            reactant_charge=batch.get("formal_charge"),
            teacher_action_type=teacher_action_type,
            teacher_atom_i=teacher_atom_i,
            teacher_atom_j=teacher_atom_j,
            teacher_value=teacher_value,
            teacher_valid_mask=teacher_valid_mask,
            teacher_flat_token_id=teacher_flat_token_id,
            teacher_flat_atom=teacher_flat_atom,
            teacher_flat_is_atom=teacher_flat_is_atom,
            teacher_flat_pair=teacher_flat_pair,
            teacher_flat_is_pair=teacher_flat_is_pair,
            teacher_flat_valid_mask=teacher_flat_valid_mask,
            scheduled_sampling_prob=batch.get("product_ar_scheduled_sampling_prob"),
        )
        rc_logits = None
        if self.product_rc_head is not None:
            rc_logits = self.product_rc_head(enc_out["R_TS_final"]).squeeze(-1)
        out: dict[str, torch.Tensor] = {
            **memory,
            **enc_out,
            **ar_out,
            "B_RR_product": b_rr0,
            "product_ar_t": timestep,
            "product_ts_guidance_used": used_ts_guidance,
        }
        if rc_logits is not None:
            out["product_rc_logits"] = rc_logits
        if self.product_component_selector is not None and "product_component_atom_mask" in batch:
            component_features = batch.get("product_component_features")
            out["product_component_logits"] = self.product_component_selector(
                enc_out["R_TS_final"],
                batch["product_component_atom_mask"],
                component_features,
                rc_logits=rc_logits,
            )
        if teacher_steps_used is not None:
            out["product_ar_teacher_steps_used"] = torch.tensor(
                float(teacher_steps_used),
                device=batch["D_R"].device,
                dtype=batch["D_R"].dtype,
            )
        if flat_steps_used is not None:
            out["product_ar_flat_teacher_steps_used"] = torch.tensor(
                float(flat_steps_used),
                device=batch["D_R"].device,
                dtype=batch["D_R"].dtype,
            )
        if d_hat_ts is not None:
            out["product_ts_guidance_distance"] = d_hat_ts
        return out

    def forward_product_bond_diffusion(
        self,
        batch: dict[str, torch.Tensor],
        *,
        t: torch.Tensor | None = None,
        product_bond_state: torch.Tensor | None = None,
        ts_guide_source: str = "predicted",
        ts_guide_mode: str | None = None,
        ts_guide_oracle_prob: float = 0.0,
    ) -> dict[str, torch.Tensor]:
        if not self.use_product_bond_diffusion:
            raise RuntimeError("set model.use_product_bond_diffusion=true for categorical Product bond diffusion")
        device = batch["D_R"].device
        self.scheduler.to(device)
        if t is None:
            t = self.scheduler.sample_timesteps(batch["D_R"].shape[0], device)
        if product_bond_state is None:
            product_bond_state, keep_prob = self.q_sample_product_bonds(batch, t)
        else:
            if self.product_bond_diffusion_target == "delta_action":
                keep_prob = self.product_delta_clean_fraction(t).to(device=device, dtype=batch["D_R"].dtype)
            else:
                keep_prob = self.scheduler.alpha_bar(t).to(device=device, dtype=batch["D_R"].dtype)
        out = self.forward_product_bonds(
            batch,
            bond_state=product_bond_state,
            t=t,
            ts_guide_source=ts_guide_source,
            ts_guide_mode=ts_guide_mode,
            ts_guide_oracle_prob=ts_guide_oracle_prob,
        )
        out["product_bond_keep_prob"] = keep_prob.to(dtype=batch["D_R"].dtype)
        if self.product_bond_diffusion_target == "delta_action":
            num_classes = int(self.product_bond_head.head[-1].out_features)
            target = self._clean_bond_matrix(
                batch["P_bond_type_matrix"].to(device=device),
                num_classes=num_classes - 1,
            )
            if "R_bond_type_matrix" in batch:
                reactant = self._clean_bond_matrix(
                    batch["R_bond_type_matrix"].to(device=device),
                    num_classes=num_classes - 1,
                )
            else:
                reactant = torch.zeros_like(target)
            out["product_delta_target"] = self.product_delta_action_target(reactant, target)
        return out

    def _product_bond_pair_bias(
        self,
        batch: dict[str, torch.Tensor],
        product_bond_logits: torch.Tensor | None,
        *,
        teacher_force_bonds: bool = False,
    ) -> torch.Tensor | None:
        if self.product_bond_condition_proj is None:
            return None
        num_classes = self.product_bond_condition_proj[0].normalized_shape[0]
        if teacher_force_bonds and "P_bond_type_matrix" in batch:
            target = batch["P_bond_type_matrix"].to(device=batch["D_R"].device).long().clamp(0, int(num_classes) - 1)
            probs = torch.nn.functional.one_hot(target, num_classes=int(num_classes)).to(dtype=batch["D_R"].dtype)
        elif product_bond_logits is not None:
            probs = torch.softmax(product_bond_logits.float(), dim=-1).to(dtype=batch["D_R"].dtype)
        else:
            return None
        return symmetrize_pair(self.product_bond_condition_proj(probs))

    def denoise_product_state(
        self,
        batch: dict[str, torch.Tensor],
        *,
        memory: dict[str, torch.Tensor],
        p_t: torch.Tensor,
        t: torch.Tensor,
        product_bond_logits: torch.Tensor | None = None,
        teacher_force_bonds: bool = False,
    ) -> dict[str, torch.Tensor]:
        if self.product_geometry_head is None:
            raise RuntimeError("product geometry head is disabled; set model.use_product_geometry_head=true")
        encoder = self.product_encoder if self.product_encoder is not None else self.ts
        b_rr0 = memory["B_RR0"]
        bond_bias = self._product_bond_pair_bias(
            batch,
            product_bond_logits,
            teacher_force_bonds=teacher_force_bonds,
        )
        if bond_bias is not None:
            b_rr0 = symmetrize_pair(b_rr0 + bond_bias)
        enc_out = encoder(
            t_t=p_t,
            r0=memory["R0"],
            e_cond=memory["E_cond"],
            b_rr0=b_rr0,
            b_re0=memory["B_RE0"],
            atom_mask=memory["R_atom_mask"],
            e_mask=memory["E_pocket_mask"],
            timestep=t,
            self_condition=None,
        )
        delta_hat0 = self.product_geometry_head(enc_out["H_T"])
        alpha_bar = self.scheduler.alpha_bar(t).to(dtype=p_t.dtype).clamp(0.0, 1.0)
        view = (p_t.shape[0],) + (1,) * (p_t.ndim - 1)
        denom = (1.0 - alpha_bar).sqrt().view(view).clamp_min(1.0e-4)
        eps_hat = (p_t - alpha_bar.sqrt().view(view) * delta_hat0) / denom
        eps_hat = symmetrize_zero_diagonal(eps_hat)
        d_hat_p = symmetrize_zero_diagonal(batch["D_R"] + self.product_residual_scale_norm * delta_hat0)
        return {
            **enc_out,
            "product_delta_hat_0": delta_hat0,
            "product_diffusion_x0_hat": delta_hat0,
            "eps_hat_P": eps_hat,
            "D_hat_P": d_hat_p,
            "product_bond_condition_used": torch.ones((), device=p_t.device, dtype=p_t.dtype)
            if bond_bias is not None
            else torch.zeros((), device=p_t.device, dtype=p_t.dtype),
        }

    def forward_product_geometry(
        self,
        batch: dict[str, torch.Tensor],
        t: torch.Tensor | None = None,
        noise: torch.Tensor | None = None,
        product_bond_logits: torch.Tensor | None = None,
        teacher_force_bonds: bool = False,
    ) -> dict[str, torch.Tensor]:
        if self.product_geometry_head is None:
            raise RuntimeError("product geometry head is disabled; set model.use_product_geometry_head=true")
        device = batch["D_P"].device
        self.scheduler.to(device)
        feature_batch = self.reactant_feature_batch(batch)
        memory = self.memory(feature_batch)
        diffusion_x0 = self.product_diffusion_target(batch)
        if t is None:
            t = self.scheduler.sample_timesteps(diffusion_x0.shape[0], device)
        if noise is None:
            p_t, eps = self.scheduler.q_sample_symmetric(diffusion_x0, t)
        else:
            eps = noise
            p_t = self.scheduler.q_sample(diffusion_x0, t, eps)
        out = self.denoise_product_state(
            batch,
            memory=memory,
            p_t=p_t,
            t=t,
            product_bond_logits=product_bond_logits,
            teacher_force_bonds=teacher_force_bonds,
        )
        mask = make_offdiag_mask(memory["R_atom_mask"])
        loss_ddpm = masked_pair_mse(out["eps_hat_P"], eps, mask)
        loss_rec = masked_pair_mse(out["D_hat_P"], batch["D_P"], mask)
        loss_delta = masked_pair_mse(out["product_delta_hat_0"], diffusion_x0, mask)
        diff = (out["D_hat_P"] - batch["D_P"]).abs()
        mae = (diff * mask.to(diff.dtype)).sum() / mask.sum().clamp_min(1).to(diff.dtype)
        return {
            **memory,
            **out,
            "t": t,
            "P_t": p_t,
            "eps_P": eps,
            "product_delta_true": diffusion_x0,
            "alpha_bar_t": self.scheduler.alpha_bar(t).to(dtype=batch["D_P"].dtype),
            "loss_product_ddpm": loss_ddpm,
            "loss_product_rec": loss_rec,
            "loss_product_delta": loss_delta,
            "product_d_mae": mae,
            "product_d_rmse": loss_rec.sqrt(),
            "product_symmetry_error": (out["D_hat_P"] - out["D_hat_P"].transpose(1, 2)).abs().amax(),
            "loss": loss_rec + loss_delta,
        }

    def forward_ts_feasibility(
        self,
        batch: dict[str, torch.Tensor],
        *,
        t: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        if self.ts_feasibility_head is None:
            raise RuntimeError("set model.use_ts_feasibility_head=true to score TS feasibility")
        if self.ts_feasibility_drop_cross_geometry or self.ts_feasibility_force_full_enzyme_mask:
            batch = dict(batch)
            if self.ts_feasibility_drop_cross_geometry and "D_RE" in batch:
                batch["D_RE"] = torch.zeros_like(batch["D_RE"])
            if self.ts_feasibility_force_full_enzyme_mask and "E_res_rep" in batch and "E_pocket_mask" in batch:
                full_mask = batch["E_res_rep"].detach().abs().sum(dim=-1) > 0
                batch["E_pocket_mask"] = full_mask
        device = batch["D_R"].device
        self.scheduler.to(device)
        feature_batch = self.reactant_feature_batch(batch)
        if self.ts_feasibility_geometry_free_cross_pair == "axial_only":
            feature_batch = dict(feature_batch)
            feature_batch["_cross_pair_axial_only"] = True
        elif self.ts_feasibility_geometry_free_cross_pair == "direct_axial_residual":
            feature_batch = dict(feature_batch)
            feature_batch["_cross_pair_direct_axial_residual"] = True
        memory = self.memory(feature_batch)
        encoder_out = None
        encoder_diagnostics: dict[str, torch.Tensor] = {}
        if getattr(self.ts_feasibility_head, "use_encoder_state", False):
            if t is None:
                default_timestep = self.ts_feasibility_encoder_timestep
                if default_timestep is None:
                    default_timestep = 0 if self.use_ts_flow_matching else int(self.scheduler.num_timesteps) - 1
                t = torch.full(
                    (batch["D_R"].shape[0],),
                    int(default_timestep),
                    device=device,
                    dtype=torch.long,
                )
            else:
                t = t.to(device=device, dtype=torch.long).reshape(-1)
                if t.numel() == 1 and batch["D_R"].shape[0] != 1:
                    t = t.expand(batch["D_R"].shape[0])
                if t.numel() != batch["D_R"].shape[0]:
                    raise ValueError(
                        "TS feasibility timestep batch size mismatch: "
                        f"got {t.numel()}, expected {batch['D_R'].shape[0]}"
                    )
            if torch.any(t < 0) or torch.any(t >= int(self.scheduler.num_timesteps)):
                raise ValueError(
                    "TS feasibility timestep is outside the diffusion schedule: "
                    f"min={int(t.min())}, max={int(t.max())}, "
                    f"num_timesteps={self.scheduler.num_timesteps}"
                )
            if self.ts_feasibility_encoder_state_mode == "zero_residual":
                t_t = torch.zeros_like(batch["D_R"])
            else:  # guarded in __init__, retained to keep this branch fail-closed
                raise RuntimeError(
                    f"unsupported TS feasibility encoder state mode: {self.ts_feasibility_encoder_state_mode}"
                )
            encoder_batch = self._reactant_only_ts_encoder_batch(batch) if self.ts_feasibility_encoder_reactant_only else batch
            encoder_memory = memory
            if self.ts_feasibility_encoder_reactant_only:
                encoder_feature_batch = self.reactant_feature_batch(encoder_batch)
                if self.ts_feasibility_geometry_free_cross_pair == "axial_only":
                    encoder_feature_batch = dict(encoder_feature_batch)
                    encoder_feature_batch["_cross_pair_axial_only"] = True
                elif self.ts_feasibility_geometry_free_cross_pair == "direct_axial_residual":
                    encoder_feature_batch = dict(encoder_feature_batch)
                    encoder_feature_batch["_cross_pair_direct_axial_residual"] = True
                encoder_memory = self.memory(encoder_feature_batch)
            encoder_mask = encoder_memory["E_pocket_mask"].to(device=device).bool()
            encoder_enzyme = encoder_memory["E_cond"].to(device=device)
            encoder_mask_any = encoder_mask.any(dim=1)
            if self.ts_feasibility_encoder_require_enzyme_condition and not bool(encoder_mask_any.all().item()):
                missing = int((~encoder_mask_any).sum().item())
                raise RuntimeError(
                    "enzyme-conditioned TS feasibility forward received samples without active enzyme tokens: "
                    f"missing={missing}/{encoder_mask_any.numel()}"
                )
            encoder_weights = encoder_mask.to(dtype=encoder_enzyme.dtype).unsqueeze(-1)
            encoder_enzyme_abs_mean = (
                (encoder_enzyme.detach().abs() * encoder_weights).sum()
                / (encoder_weights.sum() * encoder_enzyme.shape[-1]).clamp_min(1.0)
            )
            if self.ts_feasibility_encoder_require_enzyme_condition:
                if not bool(torch.isfinite(encoder_enzyme_abs_mean).item()):
                    raise RuntimeError("enzyme-conditioned TS feasibility forward produced non-finite E_cond")
                if float(encoder_enzyme_abs_mean.item()) <= 1.0e-8:
                    raise RuntimeError("enzyme-conditioned TS feasibility forward received zero-valued E_cond")
            encoder_diagnostics = {
                "ts_feasibility_encoder_timestep_mean": t.detach().float().mean(),
                "ts_feasibility_encoder_state_abs_mean": t_t.detach().float().abs().mean(),
                "ts_feasibility_encoder_enzyme_mask_rate": encoder_mask_any.detach().float().mean(),
                "ts_feasibility_encoder_enzyme_memory_abs_mean": encoder_enzyme_abs_mean.detach().float(),
                "ts_feasibility_encoder_uses_enzyme_condition": t_t.new_tensor(
                    0.0 if self.ts_feasibility_encoder_reactant_only else 1.0,
                    dtype=torch.float32,
                ),
            }
            encoder_mode_state = (
                self.masked_reaction_mode_state(encoder_batch)
                if self.use_reaction_mode_diffusion
                else None
            )
            encoder_bond_probability = None
            encoder_reaction_latent = None
            encoder_reaction_prediction: dict[str, torch.Tensor] | None = None
            if self.use_static_reaction_latent:
                if "R_bond_type_matrix" not in encoder_batch:
                    raise KeyError(
                        "static-reaction TS feasibility encoder requires "
                        "reactant bond features"
                    )
                encoder_reaction_prediction = self.predict_static_reaction(
                    memory=encoder_memory,
                    reactant_bonds=encoder_batch["R_bond_type_matrix"],
                )
                encoder_reaction_latent = encoder_reaction_prediction[
                    "reaction_latent"
                ]
            elif self.use_one_shot_bond_attention:
                if "R_bond_type_matrix" not in encoder_batch:
                    raise KeyError(
                        "one-shot TS feasibility encoder requires reactant bond features"
                    )
                encoder_bond_prediction = self.predict_one_shot_bonds(
                    memory=encoder_memory,
                    reactant_bonds=encoder_batch["R_bond_type_matrix"],
                )
                encoder_bond_probability = encoder_bond_prediction[
                    "probability"
                ].detach()

            def run_encoder_readout() -> tuple[dict[str, torch.Tensor], dict[str, torch.Tensor]]:
                source_out = self.denoise_ts_state(
                    encoder_batch,
                    memory=encoder_memory,
                    t_t=t_t,
                    t=t,
                    self_condition=None,
                    bond_probability=encoder_bond_probability,
                    reaction_latent=encoder_reaction_latent,
                    **(
                        {
                            "reaction_mode_state": encoder_mode_state,
                            "reaction_mode_self_condition": None,
                        }
                        if self.use_reaction_mode_diffusion
                        else {}
                    ),
                )
                flow_diagnostics = {
                    "ts_feasibility_encoder_flow_model_calls": t_t.new_tensor(1.0, dtype=torch.float32),
                    "ts_feasibility_encoder_flow_endpoint_readout": t_t.new_tensor(0.0, dtype=torch.float32),
                }
                if self.ts_feasibility_encoder_flow_readout == "source":
                    return source_out, flow_diagnostics
                if torch.any(t != 0):
                    raise ValueError("heun1_endpoint TS feasibility readout requires every source timestep to be 0")

                pair_mask = make_offdiag_mask(encoder_memory["R_atom_mask"]).to(device=device)
                pair_weight = pair_mask.to(dtype=t_t.dtype)
                pair_count = pair_weight.sum().clamp_min(1.0)
                source_velocity = symmetrize_zero_diagonal(source_out["flow_velocity_hat"]) * pair_weight
                predictor_state = source_velocity
                del source_out
                endpoint_t = torch.full_like(t, int(self.scheduler.num_timesteps) - 1)
                endpoint_out = self.denoise_ts_state(
                    encoder_batch,
                    memory=encoder_memory,
                    t_t=predictor_state,
                    t=endpoint_t,
                    self_condition=None,
                    bond_probability=encoder_bond_probability,
                    reaction_latent=encoder_reaction_latent,
                    **(
                        {
                            "reaction_mode_state": encoder_mode_state,
                            "reaction_mode_self_condition": None,
                        }
                        if self.use_reaction_mode_diffusion
                        else {}
                    ),
                )
                endpoint_velocity = (
                    symmetrize_zero_diagonal(endpoint_out["flow_velocity_hat"]) * pair_weight
                )
                corrected_state = 0.5 * (source_velocity + endpoint_velocity)
                flow_diagnostics.update(
                    {
                        "ts_feasibility_encoder_flow_model_calls": t_t.new_tensor(2.0, dtype=torch.float32),
                        "ts_feasibility_encoder_flow_endpoint_readout": t_t.new_tensor(1.0, dtype=torch.float32),
                        "ts_feasibility_encoder_flow_source_velocity_abs_mean": (
                            source_velocity.abs().sum() / pair_count
                        ).float(),
                        "ts_feasibility_encoder_flow_endpoint_velocity_abs_mean": (
                            endpoint_velocity.abs().sum() / pair_count
                        ).float(),
                        "ts_feasibility_encoder_flow_predictor_state_abs_mean": (
                            predictor_state.abs().sum() / pair_count
                        ).float(),
                        "ts_feasibility_encoder_flow_corrected_state_abs_mean": (
                            corrected_state.abs().sum() / pair_count
                        ).float(),
                    }
                )
                return endpoint_out, flow_diagnostics

            if self.ts_feasibility_encoder_no_grad:
                with torch.no_grad():
                    encoder_out, flow_diagnostics = run_encoder_readout()
                encoder_out = {
                    key: value.detach() if torch.is_tensor(value) else value
                    for key, value in encoder_out.items()
                }
                flow_diagnostics = {
                    key: value.detach() if torch.is_tensor(value) else value
                    for key, value in flow_diagnostics.items()
                }
            else:
                encoder_out, flow_diagnostics = run_encoder_readout()
            if encoder_reaction_latent is not None:
                # Reuse the exact z_ER already consumed by this encoder call;
                # RCGI-Set must never invoke ReactionAttention a second time.
                encoder_out = dict(encoder_out)
                encoder_out["ts_feasibility_reaction_latent"] = (
                    encoder_reaction_latent.detach()
                    if self.ts_feasibility_encoder_no_grad
                    else encoder_reaction_latent
                )
            if getattr(
                self.ts_feasibility_head,
                "native_local_pair_evidence_residual",
                False,
            ):
                if encoder_reaction_prediction is None:
                    raise RuntimeError(
                        "native local pair evidence lost the precomputed static reaction output"
                    )
                encoder_out = dict(encoder_out)
                for output_key, prediction_key in (
                    ("ts_feasibility_reaction_atom_state", "atom_state"),
                    ("ts_feasibility_bond_edit_logits", "logits"),
                    ("ts_feasibility_bond_edit_probability", "probability"),
                ):
                    value = encoder_reaction_prediction[prediction_key]
                    encoder_out[output_key] = (
                        value.detach()
                        if self.ts_feasibility_encoder_no_grad
                        else value
                    )
            encoder_diagnostics.update(flow_diagnostics)
        logit = self.ts_feasibility_head(memory, encoder_out, batch=batch).to(dtype=batch["D_R"].dtype)
        return {
            **memory,
            **encoder_diagnostics,
            **self.ts_feasibility_head.last_branch_diagnostics,
            "ts_feasibility_logit": logit,
            "ts_feasibility_prob": logit.sigmoid(),
        }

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
        elif self.use_one_shot_bond_attention:
            if "R_bond_type_matrix" not in batch:
                raise KeyError(
                    "one-shot bond prediction requires reactant bond features"
                )
            one_shot_bond_prediction = self.predict_one_shot_bonds(
                memory=memory,
                reactant_bonds=batch["R_bond_type_matrix"],
            )
            bond_probability = one_shot_bond_prediction["probability"].detach()
            if "P_bond_type_matrix" in batch:
                (
                    one_shot_bond_target,
                    one_shot_bond_valid_mask,
                ) = self.build_one_shot_bond_targets(batch)
        d_ts = batch["D_TS"]
        diffusion_x0 = self.diffusion_target(batch)
        if t is None:
            t = (
                self.sample_ts_flow_timesteps(d_ts.shape[0], device)
                if self.use_ts_flow_matching
                else self.scheduler.sample_timesteps(d_ts.shape[0], device)
            )
        reaction_mode_target = None
        reaction_mode_valid_mask = None
        reaction_mode_state = None
        reaction_mode_gamma = None
        if self.use_reaction_mode_diffusion:
            reaction_mode_target, reaction_mode_valid_mask = self.build_reaction_mode_targets(batch)
            reaction_mode_state, reaction_mode_gamma = self.scheduler.q_sample_reaction_modes(
                reaction_mode_target,
                t,
                valid_mask=reaction_mode_valid_mask,
                generator=reaction_mode_generator,
            )
        if self.use_ts_flow_matching:
            if noise is not None:
                raise ValueError("TS conditional flow matching does not accept Gaussian q-sample noise")
            flow_time = self.ts_flow_time(t).to(device=device, dtype=diffusion_x0.dtype)
            view = (diffusion_x0.shape[0],) + (1,) * (diffusion_x0.ndim - 1)
            t_t = symmetrize_zero_diagonal(flow_time.view(view) * diffusion_x0)
            eps = diffusion_x0
        elif self.use_zero_gap_ts_process:
            q_noise = None
            if noise is not None:
                q_noise = noise
            elif self.ts_gap_noise_scale > 0.0:
                q_noise = sample_symmetric_noise(tuple(diffusion_x0.shape), device=device, dtype=diffusion_x0.dtype)
            t_t, eps = self.scheduler.q_sample_zero_to_x0(
                diffusion_x0,
                t,
                schedule=self.ts_gap_schedule,
                noise=q_noise,
                noise_scale=self.ts_gap_noise_scale,
            )
        elif noise is None:
            t_t, eps = self.scheduler.q_sample_symmetric(diffusion_x0, t)
        else:
            eps = noise
            t_t = self.scheduler.q_sample(diffusion_x0, t, eps)
        self_condition = None
        reaction_mode_self_condition = None
        used_self_conditioning = torch.zeros((), device=device, dtype=d_ts.dtype)
        used_rollout_self_conditioning = torch.zeros((), device=device, dtype=d_ts.dtype)
        if (
            self.use_self_conditioning
            and not self.use_ts_flow_matching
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
                    if self.use_zero_gap_ts_process:
                        prev_t_t, _ = self.scheduler.q_sample_zero_to_x0(
                            diffusion_x0,
                            t_prev,
                            schedule=self.ts_gap_schedule,
                            noise=None,
                            noise_scale=0.0,
                        )
                    else:
                        prev_t_t, _ = self.scheduler.q_sample_symmetric(diffusion_x0, t_prev)
                    prev_mode_state = None
                    if self.use_reaction_mode_diffusion:
                        prev_mode_state, _ = self.scheduler.q_sample_reaction_modes(
                            reaction_mode_target,
                            t_prev,
                            valid_mask=reaction_mode_valid_mask,
                            generator=reaction_mode_generator,
                        )
                    first = self.denoise_ts_state(
                        batch,
                        memory=memory,
                        t_t=prev_t_t,
                        t=t_prev,
                        self_condition=None,
                        bond_probability=bond_probability,
                        reaction_latent=reaction_latent,
                        **(
                            {
                                "reaction_mode_state": prev_mode_state,
                                "reaction_mode_self_condition": None,
                            }
                            if self.use_reaction_mode_diffusion
                            else {}
                        ),
                    )
                    prev_x0 = first["diffusion_x0_hat"].detach()
                    view = (t_t.shape[0],) + (1,) * (t_t.ndim - 1)
                    if self.use_zero_gap_ts_process:
                        frac = self.ts_gap_clean_fraction(t).to(device=device, dtype=t_t.dtype)
                        rollout_t_t = symmetrize_zero_diagonal(frac.view(view) * prev_x0)
                        rollout_eps = symmetrize_zero_diagonal(frac.view(view) * diffusion_x0)
                    else:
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
                if self.use_reaction_mode_diffusion:
                    prev_mode_posterior = first["reaction_mode_posterior"].detach()
                    mode_roll_mask = valid_rollout.view(-1, 1, 1, 1)
                    reaction_mode_self_condition = torch.where(
                        mode_roll_mask,
                        prev_mode_posterior,
                        torch.zeros_like(prev_mode_posterior),
                    ).detach()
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
                            {
                                "reaction_mode_state": reaction_mode_state,
                                "reaction_mode_self_condition": None,
                            }
                            if self.use_reaction_mode_diffusion
                            else {}
                        ),
                    )
                self_condition = first["diffusion_x0_hat"].detach()
                if self.use_reaction_mode_diffusion:
                    reaction_mode_self_condition = first["reaction_mode_posterior"].detach()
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
                {
                    "reaction_mode_state": reaction_mode_state,
                    "reaction_mode_self_condition": reaction_mode_self_condition,
                }
                if self.use_reaction_mode_diffusion
                else {}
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
        if self.use_reaction_mode_diffusion:
            out["reaction_mode_target"] = reaction_mode_target
            out["reaction_mode_state"] = reaction_mode_state
            out["reaction_mode_valid_mask"] = reaction_mode_valid_mask
            out["reaction_mode_supervision_mask"] = (
                reaction_mode_valid_mask
                & (reaction_mode_state == self.reaction_mode_mask_index)
            )
            out["reaction_mode_gamma"] = reaction_mode_gamma.to(device=device, dtype=d_ts.dtype)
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
                if getattr(
                    self.ts_feasibility_head,
                    "native_local_pair_evidence_residual",
                    False,
                ):
                    out["ts_feasibility_reaction_latent"] = (
                        one_shot_bond_prediction["reaction_latent"]
                    )
                    out["ts_feasibility_reaction_atom_state"] = (
                        one_shot_bond_prediction["atom_state"]
                    )
                    out["ts_feasibility_bond_edit_logits"] = (
                        one_shot_bond_prediction["logits"]
                    )
                    out["ts_feasibility_bond_edit_probability"] = (
                        one_shot_bond_prediction["probability"]
                    )
            if one_shot_bond_target is not None:
                out["one_shot_bond_target"] = one_shot_bond_target
        if self.ts_feasibility_head is not None:
            feasibility_logit = self.ts_feasibility_head(memory, out, batch=batch).to(dtype=d_ts.dtype)
            out["ts_feasibility_logit"] = feasibility_logit
            out["ts_feasibility_prob"] = feasibility_logit.sigmoid()
            out.update(self.ts_feasibility_head.last_branch_diagnostics)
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
        loss_flow_matching = process_loss if self.use_ts_flow_matching else zero_process_loss
        loss_ddpm = zero_process_loss if self.use_ts_flow_matching else process_loss
        loss_rec = masked_pair_mse(t_hat0, d_ts, mask)
        loss_delta = loss_rec * 0.0
        if self.predict_type in {"x0_residual", "flow_velocity"}:
            out["delta_true"] = diffusion_x0
            loss_delta = masked_pair_mse(out["delta_hat_0"], diffusion_x0, mask)
        mae = ((t_hat0 - d_ts).abs() * mask.to(t_hat0.dtype)).sum() / mask.sum().clamp_min(1).to(t_hat0.dtype)
        rmse = loss_rec.sqrt()
        sym_err = (out["eps_hat_T"] - out["eps_hat_T"].transpose(1, 2)).abs().amax()
        if self.use_ts_flow_matching:
            model_loss = loss_flow_matching + loss_rec + loss_delta
        else:
            model_loss = loss_ddpm + loss_rec if self.predict_type == "epsilon" else loss_rec + loss_delta
        return {
            **memory,
            **out,
            "t": t,
            "T_t": t_t,
            "eps_T": eps,
            "flow_velocity_target": eps
            if self.use_ts_flow_matching
            else torch.zeros_like(eps),
            "alpha_bar_t": (
                self.ts_flow_time(t).to(device=device, dtype=d_ts.dtype)
                if self.use_ts_flow_matching
                else self.ts_gap_clean_fraction(t).to(device=device, dtype=d_ts.dtype)
                if self.use_zero_gap_ts_process
                else self.scheduler.alpha_bar(t).to(dtype=d_ts.dtype)
            ),
            "flow_time_s": self.ts_flow_time(t).to(device=device, dtype=d_ts.dtype)
            if self.use_ts_flow_matching
            else torch.zeros_like(t, dtype=d_ts.dtype),
            "ts_zero_gap_process_used": torch.ones((), device=device, dtype=d_ts.dtype)
            if self.use_zero_gap_ts_process
            else torch.zeros((), device=device, dtype=d_ts.dtype),
            "ts_flow_matching_process_used": torch.ones((), device=device, dtype=d_ts.dtype)
            if self.use_ts_flow_matching
            else torch.zeros((), device=device, dtype=d_ts.dtype),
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

from __future__ import annotations
from typing import Any
import numpy as np
import torch
from zympro.models.q15_model import ZymProModel
from zympro.training.eval_ts_inference import prepare_static_reaction_context, sample_ts_distances


def _candidate_scalar_features(item: dict[str, Any], *, projection_stress: float) -> np.ndarray:
    values = [
        item.get("selector_score", item.get("score", 0.0)),
        item.get("geometry_score", item.get("score", 0.0)),
        item.get("confidence_score", item.get("confidence", 0.0)),
        item.get("relative_probability", 0.0),
        item.get("rec_loss", item.get("rec_score", 0.0)),
        item.get("delta_loss", item.get("delta_score", 0.0)),
        projection_stress,
        item.get("local_mae_A", item.get("local_consistency", 0.0)),
    ]
    out = np.zeros((8,), dtype=np.float32)
    for i, value in enumerate(values):
        try:
            out[i] = float(value)
        except (TypeError, ValueError):
            out[i] = 0.0
    return np.nan_to_num(out, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)


def _reaction_attention_forward_calls(model: ZymProModel) -> int:
    reaction_attention = getattr(model, "reaction_attention", None)
    if reaction_attention is None or not hasattr(
        reaction_attention,
        "forward_calls",
    ):
        raise RuntimeError(
            "static reaction cache generation requires a ReactionAttention "
            "module with a global forward_calls counter"
        )
    return int(reaction_attention.forward_calls)


@torch.no_grad()
def _sample_cache_candidate_payloads(
    model: ZymProModel,
    batch: dict[str, Any],
    *,
    device: torch.device,
    num_candidates: int,
    ddim_steps: int,
    seed_base: int,
    clip_min: float,
    clip_max: float,
    initial_noise_scale: float | None,
    flow_steps: int | None,
    flow_solver: str,
) -> list[dict[str, Any]]:
    """Sample K candidates while sharing one static E+R representation.

    For the new static path, the global ReactionAttention counter is measured
    around both context preparation and every candidate/geometry step.  A
    delta other than one therefore catches either missing preparation or an
    accidental recomputation anywhere inside sampling.
    """

    candidate_count = max(1, int(num_candidates))
    use_static_reaction = bool(
        getattr(model, "use_static_reaction_latent", False)
    )
    prepared_static_context: dict[str, Any] | None = None
    reaction_attention_calls_before: int | None = None
    if use_static_reaction:
        reaction_attention_calls_before = _reaction_attention_forward_calls(
            model
        )
        prepared_static_context = prepare_static_reaction_context(
            model,
            batch,
            device=device,
        )
        preparation_delta = (
            _reaction_attention_forward_calls(model)
            - reaction_attention_calls_before
        )
        if preparation_delta != 1:
            raise RuntimeError(
                "static Product cache preparation must run ReactionAttention "
                f"exactly once per E+R batch; observed delta={preparation_delta}"
            )

    payloads: list[dict[str, Any]] = []
    for candidate_index in range(candidate_count):
        sampled = sample_ts_distances(
            model,
            batch,
            device=device,
            ddim_steps=int(ddim_steps),
            seed=int(seed_base) + candidate_index * 1_000_003,
            clip_min=float(clip_min),
            clip_max=float(clip_max),
            initial_noise_scale=initial_noise_scale,
            flow_steps=flow_steps,
            flow_solver=str(flow_solver),
            return_sampling_payload=True,
            prepared_static_context=prepared_static_context,
        )
        if not isinstance(sampled, dict):
            raise RuntimeError(
                "one-shot TS sampler did not return its audit payload"
            )
        pred = sampled.get("distance")
        if not isinstance(pred, torch.Tensor):
            raise RuntimeError(
                "TS sampler returned an invalid distance payload"
            )
        bond_diffusion_nfe = int(
            torch.as_tensor(sampled["bond_diffusion_nfe"]).item()
        )
        if bond_diffusion_nfe != 0:
            raise RuntimeError(
                "cache protocol requires bond_diffusion_nfe=0"
            )
        if use_static_reaction:
            reaction_attention_forward_count = int(
                torch.as_tensor(
                    sampled[
                        "reaction_attention_forward_count_per_er"
                    ]
                ).item()
            )
            if reaction_attention_forward_count != 1:
                raise RuntimeError(
                    "static cache protocol requires one ReactionAttention "
                    "forward per E+R batch"
                )
        else:
            bond_forward_count = int(
                torch.as_tensor(sampled["bond_forward_count"]).item()
            )
            if bond_forward_count != 1:
                raise RuntimeError(
                    "legacy one-shot cache protocol requires "
                    "bond forward_count=1 per candidate"
                )
        payloads.append(sampled)

    if use_static_reaction:
        assert reaction_attention_calls_before is not None
        global_forward_delta = (
            _reaction_attention_forward_calls(model)
            - reaction_attention_calls_before
        )
        if global_forward_delta != 1:
            raise RuntimeError(
                "ReactionAttention must be computed once before all candidates "
                "and shared across every geometry step; global forward "
                f"delta={global_forward_delta}"
            )
    return payloads

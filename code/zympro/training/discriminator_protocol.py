from __future__ import annotations

import json
import math
from bisect import bisect_left
from pathlib import Path
from typing import Any, Iterable, Mapping

import numpy as np


LEVELS = ("L1", "L2", "L3")


class SplitNegativePool:
    """Compact split-local exact-sequence negative pool.

    The artifact stores EC and known-positive inverted indices once per split.
    Per-query legal candidates are derived at runtime, so training is not
    restricted to a short manifest roster.
    """

    def __init__(self, payload: Mapping[str, Any], *, split: str) -> None:
        schema = str(payload.get("schema") or "")
        if schema not in {
            "q15_reaction_discriminator_exact_sequence_pool_v1",
            "q15_reaction_discriminator_role_balanced_pool_v2",
            "q15_reaction_discriminator_role_balanced_pool_v3",
        }:
            raise ValueError(f"unsupported discriminator negative-pool schema: {payload.get('schema')!r}")
        self.schema = schema
        split_payload = payload.get("splits", {}).get(str(split))
        if not isinstance(split_payload, Mapping):
            raise KeyError(f"negative pool has no split={split!r}")
        self.split = str(split)
        self._candidates_per_tier = int(
            split_payload.get(
                "candidates_per_tier", payload.get("candidates_per_tier", 1)
            )
        )
        if self._candidates_per_tier <= 0:
            raise ValueError("negative-pool candidates_per_tier must be positive")
        if schema == "q15_reaction_discriminator_role_balanced_pool_v3" and self._candidates_per_tier != 3:
            raise ValueError("v6 negative-pool schema requires candidates_per_tier=3")
        self._uniform_exploration_epsilon = float(
            split_payload.get("uniform_exploration_epsilon", 0.0) or 0.0
        )
        if not 0.0 <= self._uniform_exploration_epsilon < 1.0:
            raise ValueError("negative-pool uniform exploration epsilon must be in [0, 1)")
        identities = split_payload["identities"]
        sequence_ids = [int(value) for value in identities["sequence_ids"]]
        representative_ekeys = [str(value) for value in identities["representative_ekeys"]]
        if len(sequence_ids) != len(representative_ekeys):
            raise ValueError("negative-pool identity arrays have different lengths")
        self._representative_ekey = dict(zip(sequence_ids, representative_ekeys, strict=True))
        raw_aliases = identities.get("ekey_aliases")
        raw_alias_weights = identities.get("ekey_alias_sampling_weights")
        if raw_aliases is None and raw_alias_weights is None:
            self._ekey_aliases: dict[int, tuple[str, ...]] | None = None
            self._ekey_alias_weight: dict[int, tuple[float, ...]] | None = None
        elif raw_aliases is None or raw_alias_weights is None:
            raise ValueError("negative-pool ekey aliases and alias weights must be provided together")
        else:
            aliases = [tuple(str(value) for value in row) for row in raw_aliases]
            alias_weights = [tuple(float(value) for value in row) for row in raw_alias_weights]
            if len(aliases) != len(sequence_ids) or len(alias_weights) != len(sequence_ids):
                raise ValueError("negative-pool ekey-alias arrays have the wrong length")
            for sequence_id, representative, values, weights in zip(
                sequence_ids, representative_ekeys, aliases, alias_weights, strict=True
            ):
                if (
                    not values
                    or representative not in values
                    or len(values) != len(weights)
                    or any(not math.isfinite(value) or value <= 0.0 for value in weights)
                ):
                    raise ValueError(f"malformed ekey aliases for sequence_id={sequence_id}")
            self._ekey_aliases = dict(zip(sequence_ids, aliases, strict=True))
            self._ekey_alias_weight = dict(zip(sequence_ids, alias_weights, strict=True))
        raw_sampling_weights = identities.get("sampling_weights")
        if raw_sampling_weights is None:
            self._sampling_weight: dict[int, float] | None = None
        else:
            sampling_weights = [float(value) for value in raw_sampling_weights]
            if len(sampling_weights) != len(sequence_ids):
                raise ValueError("negative-pool sampling-weight array has the wrong length")
            if any(not math.isfinite(value) or value <= 0.0 for value in sampling_weights):
                raise ValueError("negative-pool sampling weights must be finite and positive")
            self._sampling_weight = dict(
                zip(sequence_ids, sampling_weights, strict=True)
            )
        if self._uniform_exploration_epsilon > 0.0 and self._sampling_weight is None:
            raise ValueError("uniform exploration mixture requires stored identity weights")
        self._by_ec1 = self._read_csr(split_payload["ec1"])
        self._by_ec2 = self._read_csr(split_payload["ec2"])
        self._by_ec3 = self._read_csr(split_payload["ec3"])
        self._by_ec4 = self._read_csr(split_payload["ec4"])
        reactants = self._read_csr(split_payload["reactants"], integer_keys=True)
        work = split_payload["work_rows"]
        work_ids = [int(value) for value in work["work_ids"]]
        positive_sequence_ids = [int(value) for value in work["positive_sequence_ids"]]
        positive_ekeys = [str(value) for value in work["positive_ekeys"]]
        reactant_ids = [int(value) for value in work["reactant_ids"]]
        ecs = [tuple(str(part) for part in value) for value in work["ec"]]
        lengths = {len(work_ids), len(positive_sequence_ids), len(positive_ekeys), len(reactant_ids), len(ecs)}
        if len(lengths) != 1 or any(len(ec) != 4 for ec in ecs):
            raise ValueError("negative-pool work metadata is malformed")
        self._work = {
            work_id: (positive_sequence_id, positive_ekey, reactant_id, ec)
            for work_id, positive_sequence_id, positive_ekey, reactant_id, ec in zip(
                work_ids, positive_sequence_ids, positive_ekeys, reactant_ids, ecs, strict=True
            )
        }
        self._reactant_sequences = {
            int(reactant_id): frozenset(values) for reactant_id, values in reactants.items()
        }
        self._tier_cache: dict[tuple[tuple[str, str, str, str], str], tuple[int, ...]] = {}
        self._weighted_tier_cache: dict[
            tuple[tuple[str, str, str, str], str], tuple[tuple[int, ...], tuple[float, ...], float]
        ] = {}

    @staticmethod
    def _read_csr(
        payload: Mapping[str, Any], *, integer_keys: bool = False
    ) -> dict[Any, tuple[int, ...]]:
        raw_keys = list(payload["keys"])
        keys = [int(value) for value in raw_keys] if integer_keys else [tuple(str(part) for part in value) for value in raw_keys]
        offsets = [int(value) for value in payload["offsets"]]
        values = [int(value) for value in payload["sequence_ids"]]
        if len(offsets) != len(keys) + 1 or offsets[0] != 0 or offsets[-1] != len(values):
            raise ValueError("negative-pool CSR arrays are malformed")
        return {
            key: tuple(values[offsets[index] : offsets[index + 1]])
            for index, key in enumerate(keys)
        }

    @property
    def representative_ekeys(self) -> tuple[str, ...]:
        if self._ekey_aliases is not None:
            return tuple(
                ekey
                for sequence_id in self._representative_ekey
                for ekey in self._ekey_aliases[sequence_id]
            )
        return tuple(self._representative_ekey.values())

    @property
    def sampling_policy(self) -> str:
        if self.schema == "q15_reaction_discriminator_role_balanced_pool_v3":
            if self._sampling_weight is not None and self._uniform_exploration_epsilon > 0.0:
                return "successive_ppswor_variable_k_stored_identity_weights_with_uniform_exploration"
            if self._sampling_weight is not None:
                return "successive_ppswor_variable_k_stored_identity_weights"
            return "successive_uniform_variable_k_without_replacement"
        if self._sampling_weight is not None and self._uniform_exploration_epsilon > 0.0:
            return "stored_identity_weights_with_uniform_exploration"
        return (
            "stored_identity_weights"
            if self._sampling_weight is not None
            else "uniform_identity"
        )

    @property
    def sampling_weight_count(self) -> int:
        return len(self._sampling_weight) if self._sampling_weight is not None else 0

    @property
    def identity_count(self) -> int:
        return len(self._representative_ekey)

    @property
    def candidates_per_tier(self) -> int:
        return self._candidates_per_tier

    @property
    def uniform_exploration_epsilon(self) -> float:
        return self._uniform_exploration_epsilon

    @property
    def ekey_alias_weight_count(self) -> int:
        if self._ekey_alias_weight is None:
            return 0
        return sum(len(values) for values in self._ekey_alias_weight.values())

    def _selected_ekey(
        self,
        *,
        sequence_id: int,
        seed: int,
        epoch: int,
        work_id: int,
        level: str,
    ) -> str:
        if self._ekey_aliases is None or self._ekey_alias_weight is None:
            return self._representative_ekey[sequence_id]
        aliases = self._ekey_aliases[sequence_id]
        weights = self._ekey_alias_weight[sequence_id]
        index = deterministic_weighted_candidate_index(
            seed=seed,
            epoch=epoch,
            work_id=work_id,
            level=level,
            candidate_weights=weights,
            key_suffix=f"ekey-alias:{sequence_id}",
        )
        return aliases[index]

    def has_work_id(self, work_id: int) -> bool:
        return int(work_id) in self._work

    def positive_ekey(self, work_id: int) -> str:
        return self._work[int(work_id)][1]

    def _tier_sequences(self, ec: tuple[str, str, str, str], level: str) -> tuple[int, ...]:
        cache_key = (ec, str(level))
        cached = self._tier_cache.get(cache_key)
        if cached is not None:
            return cached
        ec1, ec2, ec3, ec4 = self._by_ec1, self._by_ec2, self._by_ec3, self._by_ec4
        if level == "L1":
            values = set(ec1.get(ec[:1], ())) - set(ec2.get(ec[:2], ()))
        elif level == "L2":
            values = set(ec2.get(ec[:2], ())) - set(ec3.get(ec[:3], ()))
        elif level == "L3":
            values = set(ec3.get(ec[:3], ())) - set(ec4.get(ec, ()))
        else:
            raise ValueError(f"unsupported EC-negative level: {level!r}")
        result = tuple(sorted(values))
        self._tier_cache[cache_key] = result
        return result

    def candidate_sequence_ids(self, work_id: int, level: str) -> tuple[int, ...]:
        positive_sequence_id, _, reactant_id, ec = self._work[int(work_id)]
        excluded = self._reactant_sequences.get(reactant_id, frozenset())
        return tuple(
            sequence_id
            for sequence_id in self._tier_sequences(ec, str(level))
            if sequence_id != positive_sequence_id and sequence_id not in excluded
        )

    def candidate_ekeys(self, work_id: int, level: str) -> tuple[str, ...]:
        return tuple(
            self._representative_ekey[sequence_id]
            for sequence_id in self.candidate_sequence_ids(work_id, level)
        )

    def select_ekey(self, *, seed: int, epoch: int, work_id: int, level: str) -> str:
        if self._sampling_weight is None:
            candidates = self.candidate_sequence_ids(int(work_id), str(level))
            if not candidates:
                raise RuntimeError(f"negative pool has no legal {level} candidate for work_id={work_id}")
            index = deterministic_candidate_index(
                seed=int(seed),
                epoch=int(epoch),
                work_id=int(work_id),
                level=str(level),
                candidate_count=len(candidates),
            )
            return self._selected_ekey(
                sequence_id=candidates[index],
                seed=int(seed),
                epoch=int(epoch),
                work_id=int(work_id),
                level=str(level),
            )

        normalized_level = str(level).upper()
        positive_sequence_id, _, reactant_id, ec = self._work[int(work_id)]
        excluded = self._reactant_sequences.get(reactant_id, frozenset()) | {
            positive_sequence_id
        }
        cache_key = (ec, normalized_level)
        cached = self._weighted_tier_cache.get(cache_key)
        if cached is None:
            base = self._tier_sequences(ec, normalized_level)
            cumulative: list[float] = []
            total = 0.0
            for sequence_id in base:
                total += self._sampling_weight[sequence_id]
                cumulative.append(total)
            cached = (base, tuple(cumulative), total)
            self._weighted_tier_cache[cache_key] = cached
        base, cumulative, total = cached
        if total <= 0.0:
            raise RuntimeError(f"negative pool has no weighted {level} candidate for work_id={work_id}")

        mixture_key = (
            f"mixture:{int(seed)}:{int(epoch)}:{int(work_id)}:{normalized_level}"
        )
        mixture_unit = ((stable_u64(mixture_key) >> 11) + 0.5) / float(1 << 53)
        if mixture_unit < self._uniform_exploration_epsilon:
            for attempt in range(64):
                key = (
                    f"uniform-explore:{int(seed)}:{int(epoch)}:{int(work_id)}:"
                    f"{normalized_level}:{attempt}"
                )
                selected = base[stable_u64(key) % len(base)]
                if selected not in excluded:
                    return self._selected_ekey(
                        sequence_id=selected,
                        seed=int(seed),
                        epoch=int(epoch),
                        work_id=int(work_id),
                        level=normalized_level,
                    )
            candidates = tuple(value for value in base if value not in excluded)
            if not candidates:
                raise RuntimeError(
                    f"negative pool has no legal {level} candidate for work_id={work_id}"
                )
            selected = candidates[
                stable_u64(
                    f"uniform-explore:{int(seed)}:{int(epoch)}:{int(work_id)}:"
                    f"{normalized_level}:fallback"
                )
                % len(candidates)
            ]
            return self._selected_ekey(
                sequence_id=selected,
                seed=int(seed),
                epoch=int(epoch),
                work_id=int(work_id),
                level=normalized_level,
            )

        # Rejection from the EC-tier base distribution is exactly the stored
        # identity-weight distribution conditioned on this row's exclusions.
        for attempt in range(64):
            key = (
                f"weighted:{int(seed)}:{int(epoch)}:{int(work_id)}:"
                f"{normalized_level}:{attempt}"
            )
            unit = ((stable_u64(key) >> 11) + 0.5) / float(1 << 53)
            index = min(bisect_left(cumulative, unit * total), len(base) - 1)
            selected = base[index]
            if selected not in excluded:
                return self._selected_ekey(
                    sequence_id=selected,
                    seed=int(seed),
                    epoch=int(epoch),
                    work_id=int(work_id),
                    level=normalized_level,
                )

        # Extremely exclusion-heavy rows use an exact conditional fallback.
        candidates = tuple(value for value in base if value not in excluded)
        if not candidates:
            raise RuntimeError(f"negative pool has no legal {level} candidate for work_id={work_id}")
        index = deterministic_weighted_candidate_index(
            seed=int(seed),
            epoch=int(epoch),
            work_id=int(work_id),
            level=normalized_level,
            candidate_weights=[self._sampling_weight[value] for value in candidates],
            key_suffix="fallback",
        )
        return self._selected_ekey(
            sequence_id=candidates[index],
            seed=int(seed),
            epoch=int(epoch),
            work_id=int(work_id),
            level=normalized_level,
        )

    def select_pairs(
        self,
        *,
        seed: int,
        epoch: int,
        work_id: int,
        level: str,
        count: int | None = None,
    ) -> tuple[tuple[int, str], ...]:
        """Select a deterministic without-replacement row-tier roster.

        v6 uses up to three successive PPSWOR draws in every L1/L2/L3 tier,
        with ``K_t=min(3, legal_pool_size)``.  Each draw is conditioned on
        identities already selected in the same tier.
        The fixed uniform-exploration mixture is applied independently at each
        slot.  v1/v2 callers may use the method explicitly, while their legacy
        single-candidate ``select_ekey`` key path remains unchanged.
        """

        normalized_level = str(level).upper()
        if normalized_level not in LEVELS:
            raise ValueError(f"unsupported EC-negative level: {level!r}")
        requested = self._candidates_per_tier if count is None else int(count)
        if requested <= 0:
            raise ValueError("without-replacement candidate count must be positive")
        if (
            self.schema == "q15_reaction_discriminator_role_balanced_pool_v3"
            and requested > self._candidates_per_tier
        ):
            raise RuntimeError(
                f"v6 negative pool caps each tier at {self._candidates_per_tier} "
                f"identities, requested={requested}"
            )

        positive_sequence_id, _, reactant_id, ec = self._work[int(work_id)]
        base = self._tier_sequences(ec, normalized_level)
        excluded = set(self._reactant_sequences.get(reactant_id, frozenset()))
        excluded.add(positive_sequence_id)
        legal_count = 0
        for sequence_id in base:
            if sequence_id not in excluded:
                legal_count += 1
                if legal_count == requested:
                    break
        if self.schema == "q15_reaction_discriminator_role_balanced_pool_v3":
            requested = min(requested, legal_count)
        elif legal_count < requested:
            raise RuntimeError(
                f"negative pool has only {legal_count} legal {normalized_level} "
                f"identities for work_id={work_id}, requested={requested}"
            )
        if requested == 0:
            return ()

        selected: list[tuple[int, str]] = []
        selected_ids: set[int] = set()
        weighted_cache: tuple[tuple[int, ...], tuple[float, ...], float] | None = None
        if self._sampling_weight is not None:
            cache_key = (ec, normalized_level)
            weighted_cache = self._weighted_tier_cache.get(cache_key)
            if weighted_cache is None:
                cumulative_values: list[float] = []
                total_weight = 0.0
                for sequence_id in base:
                    total_weight += self._sampling_weight[sequence_id]
                    cumulative_values.append(total_weight)
                weighted_cache = (base, tuple(cumulative_values), total_weight)
                self._weighted_tier_cache[cache_key] = weighted_cache
        for slot in range(requested):
            use_uniform = self._sampling_weight is None
            if self._sampling_weight is not None and self._uniform_exploration_epsilon > 0.0:
                mixture_key = (
                    f"k3-mixture:{int(seed)}:{int(epoch)}:{int(work_id)}:"
                    f"{normalized_level}:{slot}"
                )
                mixture_unit = ((stable_u64(mixture_key) >> 11) + 0.5) / float(1 << 53)
                use_uniform = mixture_unit < self._uniform_exploration_epsilon

            if use_uniform:
                sequence_id = -1
                for attempt in range(64):
                    index = int(
                        stable_u64(
                            f"k3-uniform:{int(seed)}:{int(epoch)}:{int(work_id)}:"
                            f"{normalized_level}:{slot}:{attempt}"
                        )
                        % len(base)
                    )
                    candidate = base[index]
                    if candidate not in excluded and candidate not in selected_ids:
                        sequence_id = candidate
                        break
                if sequence_id < 0:
                    remaining = tuple(
                        value
                        for value in base
                        if value not in excluded and value not in selected_ids
                    )
                    sequence_id = remaining[
                        stable_u64(
                            f"k3-uniform:{int(seed)}:{int(epoch)}:{int(work_id)}:"
                            f"{normalized_level}:{slot}:fallback"
                        )
                        % len(remaining)
                    ]
            else:
                if self._sampling_weight is None or weighted_cache is None:
                    raise RuntimeError("weighted v6 draw has no stored identity weights")
                weighted_base, cumulative, total = weighted_cache
                sequence_id = -1
                for attempt in range(64):
                    unit = (
                        (
                            stable_u64(
                                f"k3-weighted:{int(seed)}:{int(epoch)}:{int(work_id)}:"
                                f"{normalized_level}:{slot}:{attempt}"
                            )
                            >> 11
                        )
                        + 0.5
                    ) / float(1 << 53)
                    index = min(bisect_left(cumulative, unit * total), len(weighted_base) - 1)
                    candidate = weighted_base[index]
                    if candidate not in excluded and candidate not in selected_ids:
                        sequence_id = candidate
                        break
                if sequence_id < 0:
                    remaining = tuple(
                        value
                        for value in weighted_base
                        if value not in excluded and value not in selected_ids
                    )
                    index = deterministic_weighted_candidate_index(
                        seed=int(seed),
                        epoch=int(epoch),
                        work_id=int(work_id),
                        level=normalized_level,
                        candidate_weights=[self._sampling_weight[value] for value in remaining],
                        key_suffix=f"k3-slot:{slot}:fallback",
                    )
                    sequence_id = remaining[index]
            selected_ids.add(sequence_id)

            if self._ekey_aliases is None or self._ekey_alias_weight is None:
                ekey = self._representative_ekey[sequence_id]
            else:
                aliases = self._ekey_aliases[sequence_id]
                alias_weights = self._ekey_alias_weight[sequence_id]
                alias_index = deterministic_weighted_candidate_index(
                    seed=int(seed),
                    epoch=int(epoch),
                    work_id=int(work_id),
                    level=normalized_level,
                    candidate_weights=alias_weights,
                    key_suffix=f"k3-ekey-alias:{sequence_id}:slot:{slot}",
                )
                ekey = aliases[alias_index]
            selected.append((sequence_id, ekey))
        return tuple(selected)

    def select_ekeys(
        self,
        *,
        seed: int,
        epoch: int,
        work_id: int,
        level: str,
        count: int | None = None,
    ) -> tuple[str, ...]:
        return tuple(
            ekey
            for _, ekey in self.select_pairs(
                seed=seed,
                epoch=epoch,
                work_id=work_id,
                level=level,
                count=count,
            )
        )


def load_split_negative_pool(path: str | Path, split: str) -> SplitNegativePool:
    with Path(path).open("r", encoding="utf-8") as handle:
        payload = json.load(handle)
    return SplitNegativePool(payload, split=str(split))


def stable_u64(text: str) -> int:
    """Project-wide deterministic FNV-1a selector hash."""
    value = 1469598103934665603
    for byte in str(text).encode("utf-8"):
        value ^= int(byte)
        value = (value * 1099511628211) & 0xFFFFFFFFFFFFFFFF
    return value


def deterministic_candidate_index(
    *,
    seed: int,
    epoch: int,
    work_id: int,
    level: str,
    candidate_count: int,
) -> int:
    if candidate_count <= 0:
        raise ValueError("candidate_count must be positive")
    normalized_level = str(level).upper()
    if normalized_level not in LEVELS:
        raise ValueError(f"unsupported EC-negative level: {level!r}")
    key = f"{int(seed)}:{int(epoch)}:{int(work_id)}:{normalized_level}"
    return int(stable_u64(key) % int(candidate_count))


def deterministic_weighted_candidate_index(
    *,
    seed: int,
    epoch: int,
    work_id: int,
    level: str,
    candidate_weights: Iterable[float],
    key_suffix: str = "",
) -> int:
    """Select one candidate with positive weights and a stable epoch-keyed draw."""
    normalized_level = str(level).upper()
    if normalized_level not in LEVELS:
        raise ValueError(f"unsupported EC-negative level: {level!r}")
    weights = [float(value) for value in candidate_weights]
    if not weights or any(not math.isfinite(value) or value <= 0.0 for value in weights):
        raise ValueError("candidate_weights must be a non-empty sequence of finite positive values")
    cumulative: list[float] = []
    total = 0.0
    for value in weights:
        total += value
        cumulative.append(total)
    key = (
        f"weighted:{int(seed)}:{int(epoch)}:{int(work_id)}:{normalized_level}:"
        f"{str(key_suffix)}"
    )
    # Use the high 53 bits so the conversion to float is deterministic and unbiased
    # at IEEE-754 double precision.
    unit = ((stable_u64(key) >> 11) + 0.5) / float(1 << 53)
    selected = bisect_left(cumulative, unit * total)
    return min(selected, len(weights) - 1)


def _arrays(scores: Iterable[float], labels: Iterable[bool]) -> tuple[np.ndarray, np.ndarray]:
    score_array = np.asarray(list(scores), dtype=np.float64)
    label_array = np.asarray(list(labels), dtype=np.bool_)
    if score_array.ndim != 1 or label_array.ndim != 1 or score_array.shape != label_array.shape:
        raise ValueError("scores and labels must be same-length rank-1 arrays")
    finite = np.isfinite(score_array)
    return score_array[finite], label_array[finite]


def binary_auc(scores: Iterable[float], labels: Iterable[bool]) -> float:
    score_array, label_array = _arrays(scores, labels)
    n_pos = int(label_array.sum())
    n_neg = int(label_array.size - n_pos)
    if n_pos <= 0 or n_neg <= 0:
        return float("nan")

    order = np.argsort(score_array, kind="mergesort")
    sorted_scores = score_array[order]
    ranks = np.empty(score_array.size, dtype=np.float64)
    start = 0
    while start < sorted_scores.size:
        end = start + 1
        while end < sorted_scores.size and sorted_scores[end] == sorted_scores[start]:
            end += 1
        ranks[order[start:end]] = 0.5 * ((start + 1) + end)
        start = end
    rank_sum = float(ranks[label_array].sum())
    return float((rank_sum - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg))


def average_precision(scores: Iterable[float], labels: Iterable[bool]) -> float:
    """Threshold-based AP with score ties handled as one group."""
    score_array, label_array = _arrays(scores, labels)
    n_pos = int(label_array.sum())
    if n_pos <= 0:
        return float("nan")

    order = np.argsort(-score_array, kind="mergesort")
    sorted_scores = score_array[order]
    sorted_labels = label_array[order]
    true_positives = 0
    seen = 0
    ap = 0.0
    start = 0
    while start < sorted_scores.size:
        end = start + 1
        while end < sorted_scores.size and sorted_scores[end] == sorted_scores[start]:
            end += 1
        positives_in_group = int(sorted_labels[start:end].sum())
        true_positives += positives_in_group
        seen = end
        if positives_in_group:
            ap += (positives_in_group / n_pos) * (true_positives / seen)
        start = end
    return float(ap)


def bedroc(scores: Iterable[float], labels: Iterable[bool], alpha: float) -> float:
    """Normalized BEDROC with expected rank weights inside tied score groups."""
    score_array, label_array = _arrays(scores, labels)
    total = int(score_array.size)
    n_pos = int(label_array.sum())
    if total <= 0 or n_pos <= 0 or n_pos >= total:
        return float("nan")

    order = np.argsort(-score_array, kind="mergesort")
    sorted_scores = score_array[order]
    sorted_labels = label_array[order]
    all_weights = np.exp(-float(alpha) * np.arange(1, total + 1, dtype=np.float64) / float(total))
    weighted = 0.0
    start = 0
    while start < total:
        end = start + 1
        while end < total and sorted_scores[end] == sorted_scores[start]:
            end += 1
        group_size = end - start
        positives_in_group = int(sorted_labels[start:end].sum())
        weighted += (positives_in_group / group_size) * float(all_weights[start:end].sum())
        start = end

    best = float(all_weights[:n_pos].sum())
    worst = float(all_weights[total - n_pos :].sum())
    denominator = best - worst
    if abs(denominator) <= 1.0e-12:
        return float("nan")
    return float((weighted - worst) / denominator)


def enrichment_factor(scores: Iterable[float], labels: Iterable[bool], fraction: float) -> float:
    """Expected enrichment when a score tie crosses the top-k boundary."""
    score_array, label_array = _arrays(scores, labels)
    total = int(score_array.size)
    n_pos = int(label_array.sum())
    if total <= 0 or n_pos <= 0:
        return float("nan")
    top_k = max(1, int(math.ceil(float(fraction) * total)))

    order = np.argsort(-score_array, kind="mergesort")
    sorted_scores = score_array[order]
    sorted_labels = label_array[order]
    expected_hits = 0.0
    used = 0
    start = 0
    while start < total and used < top_k:
        end = start + 1
        while end < total and sorted_scores[end] == sorted_scores[start]:
            end += 1
        group_size = end - start
        take = min(group_size, top_k - used)
        positives_in_group = int(sorted_labels[start:end].sum())
        expected_hits += take * positives_in_group / group_size
        used += take
        start = end

    prevalence = n_pos / float(total)
    return float((expected_hits / top_k) / prevalence)


def early_recognition_metrics(
    rows: Iterable[Mapping[str, Any]],
    *,
    group_key: str,
) -> dict[str, float]:
    """Return pooled pair-level and macro within-group BEDROC/EF metrics."""
    materialized = [
        row
        for row in rows
        if math.isfinite(float(row.get("score", float("nan"))))
    ]
    scores = [float(row["score"]) for row in materialized]
    labels = [bool(row.get("is_positive", False)) for row in materialized]
    pooled = {
        "pooled_pair_bedroc85": bedroc(scores, labels, 85.0),
        "pooled_pair_bedroc20": bedroc(scores, labels, 20.0),
        "pooled_pair_ef0_05": enrichment_factor(scores, labels, 0.05),
        "pooled_pair_ef0_10": enrichment_factor(scores, labels, 0.10),
    }

    grouped: dict[Any, list[Mapping[str, Any]]] = {}
    for row in materialized:
        grouped.setdefault(row[group_key], []).append(row)
    group_values: dict[str, list[float]] = {
        "macro_group_bedroc85": [],
        "macro_group_bedroc20": [],
        "macro_group_ef0_05": [],
        "macro_group_ef0_10": [],
    }
    for members in grouped.values():
        group_scores = [float(row["score"]) for row in members]
        group_labels = [bool(row.get("is_positive", False)) for row in members]
        values = {
            "macro_group_bedroc85": bedroc(group_scores, group_labels, 85.0),
            "macro_group_bedroc20": bedroc(group_scores, group_labels, 20.0),
            "macro_group_ef0_05": enrichment_factor(group_scores, group_labels, 0.05),
            "macro_group_ef0_10": enrichment_factor(group_scores, group_labels, 0.10),
        }
        for name, value in values.items():
            if math.isfinite(value):
                group_values[name].append(float(value))

    metrics = dict(pooled)
    metrics.update(
        {
            name: float(np.mean(values)) if values else float("nan")
            for name, values in group_values.items()
        }
    )
    metrics["macro_group_count"] = float(
        len(group_values["macro_group_bedroc85"])
    )
    # Backward-compatible aliases: the historical unqualified names are pooled.
    metrics.update(
        {
            "bedroc85": metrics["pooled_pair_bedroc85"],
            "bedroc20": metrics["pooled_pair_bedroc20"],
            "ef0_05": metrics["pooled_pair_ef0_05"],
            "ef0_10": metrics["pooled_pair_ef0_10"],
        }
    )
    return metrics


def pareto_geometric_score(metrics: Mapping[str, float], *, prefix: str = "") -> float:
    """Monotone balanced utility; its observed argmax is Pareto-optimal."""
    names = (
        f"{prefix}auc",
        f"{prefix}aupr",
        f"{prefix}bedroc85",
        f"{prefix}bedroc20",
        f"{prefix}ef0_05",
        f"{prefix}ef0_10",
    )
    values = [float(metrics.get(name, float("nan"))) for name in names]
    if not all(math.isfinite(value) for value in values):
        return float("nan")

    prevalence = float(metrics.get(f"{prefix}positive_prevalence", 0.25))
    normalized = [
        values[0],
        values[1],
        values[2],
        values[3],
        values[4] * prevalence,
        values[5] * prevalence,
    ]
    clipped = np.clip(np.asarray(normalized, dtype=np.float64), 1.0e-12, 1.0)
    return float(np.exp(np.log(clipped).mean()))


def top_enrichment_geometric_score(metrics: Mapping[str, float], *, prefix: str = "") -> float:
    """Balanced top-of-list utility that deliberately excludes ROC-AUC/AUPR."""
    names = (
        f"{prefix}bedroc85",
        f"{prefix}bedroc20",
        f"{prefix}ef0_05",
        f"{prefix}ef0_10",
    )
    values = [float(metrics.get(name, float("nan"))) for name in names]
    if not all(math.isfinite(value) for value in values):
        return float("nan")

    prevalence = float(metrics.get(f"{prefix}positive_prevalence", 0.25))
    normalized = [values[0], values[1], values[2] * prevalence, values[3] * prevalence]
    clipped = np.clip(np.asarray(normalized, dtype=np.float64), 1.0e-12, 1.0)
    return float(np.exp(np.log(clipped).mean()))


def reference_dominance_score(
    metrics: Mapping[str, float],
    reference: Mapping[str, float],
    *,
    auc_key: str = "auc",
) -> dict[str, float]:
    """Select against a fixed baseline without hiding failed constraints.

    The number of matched reference metrics is primary. The worst metric ratio
    breaks ties until every target is matched; after that, AUC breaks ties.
    """
    if not reference:
        return {}
    ratios: list[float] = []
    for key, target_raw in reference.items():
        value = float(metrics.get(str(key), float("nan")))
        target = float(target_raw)
        if not math.isfinite(value) or not math.isfinite(target) or target <= 0.0:
            raise ValueError(
                "reference dominance metric must be finite with a positive target: "
                f"{key} value={value} target={target}"
            )
        ratios.append(value / target)
    met = sum(ratio >= 1.0 for ratio in ratios)
    total = len(ratios)
    min_ratio = min(ratios)
    if met == total:
        auc = float(metrics.get(auc_key, float("nan")))
        if not math.isfinite(auc):
            raise ValueError(f"reference dominance AUC tie breaker is not finite: {auc_key}={auc}")
        score = float(total) + auc
    else:
        # The fractional term cannot outweigh one additional matched metric.
        score = float(met) + 0.5 * float(np.clip(min_ratio, 0.0, 1.0))
    return {
        "reference_metrics_met": float(met),
        "reference_metrics_total": float(total),
        "reference_min_ratio": float(min_ratio),
        "reference_dominance_score": float(score),
    }


def grouped_rank_credits(
    rows: Iterable[Mapping[str, Any]],
    *,
    group_key: str,
    level_key: str = "ec_level_id",
) -> dict[str, float]:
    groups: dict[Any, list[Mapping[str, Any]]] = {}
    for row in rows:
        groups.setdefault(row[group_key], []).append(row)

    rank_credit = 0.0
    reciprocal_rank_credit = 0.0
    hits_at_2_credit = 0.0
    rank_count = 0
    level_credit = {1: 0.0, 2: 0.0, 3: 0.0}
    level_count = {1: 0, 2: 0, 3: 0}
    level_query_macro_credit = {1: 0.0, 2: 0.0, 3: 0.0}
    level_query_macro_count = {1: 0, 2: 0, 3: 0}
    for members in groups.values():
        positives = [float(row["score"]) for row in members if bool(row["is_positive"])]
        negatives = [row for row in members if not bool(row["is_positive"])]
        if not positives or not negatives:
            continue
        finite_pos = [score for score in positives if math.isfinite(score)]
        finite_neg = [row for row in negatives if math.isfinite(float(row["score"]))]
        if not finite_pos or not finite_neg:
            continue
        best_positive = max(finite_pos)
        all_scores = finite_pos + [float(row["score"]) for row in finite_neg]
        higher_count = sum(score > best_positive for score in all_scores)
        tied_count = sum(score == best_positive for score in all_scores)
        positive_ties = sum(score == best_positive for score in finite_pos)
        rank_count += 1
        tie_outcomes = math.comb(tied_count, positive_ties)
        for tied_rank in range(1, tied_count - positive_ties + 2):
            probability = math.comb(tied_count - tied_rank, positive_ties - 1) / tie_outcomes
            absolute_rank = higher_count + tied_rank
            reciprocal_rank_credit += probability / absolute_rank
            if absolute_rank <= 2:
                hits_at_2_credit += probability
            if absolute_rank == 1:
                rank_credit += probability
        query_level_credit = {1: 0.0, 2: 0.0, 3: 0.0}
        query_level_count = {1: 0, 2: 0, 3: 0}
        for row in finite_neg:
            level = int(row.get(level_key, -1))
            if level not in level_count:
                continue
            negative = float(row["score"])
            credit = 1.0 if best_positive > negative else 0.5 if best_positive == negative else 0.0
            level_count[level] += 1
            level_credit[level] += credit
            query_level_count[level] += 1
            query_level_credit[level] += credit
        for level in (1, 2, 3):
            if query_level_count[level] <= 0:
                continue
            level_query_macro_count[level] += 1
            level_query_macro_credit[level] += (
                query_level_credit[level] / query_level_count[level]
            )

    result = {
        "rank_credit": float(rank_credit),
        "reciprocal_rank_credit": float(reciprocal_rank_credit),
        "hits_at_2_credit": float(hits_at_2_credit),
        "rank_count": float(rank_count),
    }
    for level in (1, 2, 3):
        result[f"level_{level}_credit"] = float(level_credit[level])
        result[f"level_{level}_count"] = float(level_count[level])
        result[f"level_{level}_query_macro_credit"] = float(
            level_query_macro_credit[level]
        )
        result[f"level_{level}_query_macro_count"] = float(
            level_query_macro_count[level]
        )
    return result

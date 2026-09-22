from __future__ import annotations

import json
import math
import re
import string
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F


SMILES_PAD_TOKEN_ID = 0
SMILES_BOS_TOKEN_ID = 1
SMILES_EOS_TOKEN_ID = 2
SMILES_UNK_TOKEN_ID = 3
SMILES_CHAR_START_ID = 4
SMILES_VOCAB_CHARS = tuple(chr(i) for i in range(32, 127))
PRODUCT_SMILES_VOCAB_SIZE = SMILES_CHAR_START_ID + len(SMILES_VOCAB_CHARS)
_CHAR_TO_ID = {ch: idx + SMILES_CHAR_START_ID for idx, ch in enumerate(SMILES_VOCAB_CHARS)}
_ID_TO_CHAR = {idx + SMILES_CHAR_START_ID: ch for idx, ch in enumerate(SMILES_VOCAB_CHARS)}

SMILES_TOKENIZER_CHAR = "char"
SMILES_TOKENIZER_REGEX = "regex"
SMILES_TOKENIZER_MOLECULAR_TRANSFORMER = "molecular_transformer"
_REGEX_MULTI_TOKENS = (
    "@@",
    "Cl",
    "Br",
    "Si",
    "Na",
    "Li",
    "Al",
    "Ca",
    "Mg",
    "Zn",
    "Sn",
    "Fe",
    "Cu",
    "Mn",
    "Co",
    "Ni",
    "Se",
    "se",
    "As",
    "as",
    "Hg",
    "Ag",
    "Au",
    "Pt",
    "Pd",
    "Pb",
    "Bi",
    "Sb",
    "Te",
)
_REGEX_RING_TOKENS = tuple(f"%{idx:02d}" for idx in range(100))
SMILES_REGEX_VOCAB_TOKENS = tuple(dict.fromkeys((*_REGEX_RING_TOKENS, *_REGEX_MULTI_TOKENS, *SMILES_VOCAB_CHARS)))
_REGEX_TOKEN_START_ID = SMILES_CHAR_START_ID
PRODUCT_SMILES_REGEX_VOCAB_SIZE = _REGEX_TOKEN_START_ID + len(SMILES_REGEX_VOCAB_TOKENS)
_REGEX_TOKEN_TO_ID = {tok: idx + _REGEX_TOKEN_START_ID for idx, tok in enumerate(SMILES_REGEX_VOCAB_TOKENS)}
_REGEX_ID_TO_TOKEN = {idx + _REGEX_TOKEN_START_ID: tok for idx, tok in enumerate(SMILES_REGEX_VOCAB_TOKENS)}
_REGEX_GREEDY_TOKENS = tuple(sorted(SMILES_REGEX_VOCAB_TOKENS, key=len, reverse=True))
_MT_SPECIAL_TOKENS = {
    "<blank>",
    "<pad>",
    "<s>",
    "</s>",
    "<unk>",
    "[pad]",
    "[bos]",
    "[eos]",
    "[unk]",
}
_MT_TOKEN_RE = re.compile(
    r"(\[[^\]]+]|Br?|Cl?|N|O|S|P|F|I|b|c|n|o|s|p|\(|\)|\.|=|#|-|\+|\\|/|:|~|@|\?|\>|\*|\$|\%[0-9]{2}|[0-9])"
)
_MT_FALLBACK_BRACKET_TOKENS = (
    "[C@H]",
    "[C@@H]",
    "[C@]",
    "[C@@]",
    "[O-]",
    "[OH-]",
    "[N+]",
    "[N-]",
    "[nH]",
    "[n+]",
    "[H]",
    "[H+]",
    "[Na+]",
    "[K+]",
    "[Cl-]",
    "[Br-]",
    "[F-]",
    "[Li+]",
    "[Mg]",
    "[Mg+2]",
    "[Pd]",
    "[Pd+2]",
    "[Fe]",
    "[Fe+2]",
    "[Zn]",
    "[Zn+2]",
    "[Si]",
    "[SiH]",
    "[BH4-]",
)
_MT_FALLBACK_VOCAB_TOKENS = tuple(
    dict.fromkeys((*_MT_FALLBACK_BRACKET_TOKENS, *_REGEX_RING_TOKENS, *_REGEX_MULTI_TOKENS, *SMILES_VOCAB_CHARS))
)
_MT_VOCAB_TOKENS: tuple[str, ...] = _MT_FALLBACK_VOCAB_TOKENS
_MT_TOKEN_TO_ID: dict[str, int] = {}
_MT_ID_TO_TOKEN: dict[int, str] = {}
_MT_BRACKET_ATOM_TOKENS: set[str] = set()
_LEXICAL_STATIC_MASK_CACHE: dict[tuple[str, int, str, str], torch.Tensor] = {}


def _set_molecular_transformer_vocab(tokens: list[str] | tuple[str, ...]) -> None:
    global _MT_VOCAB_TOKENS, _MT_TOKEN_TO_ID, _MT_ID_TO_TOKEN, _MT_BRACKET_ATOM_TOKENS
    _LEXICAL_STATIC_MASK_CACHE.clear()
    clean: list[str] = []
    seen: set[str] = set()
    for raw in tokens:
        token = str(raw)
        if not token:
            continue
        if token.lower() in _MT_SPECIAL_TOKENS:
            continue
        if token in seen:
            continue
        clean.append(token)
        seen.add(token)
    if not clean:
        raise ValueError("MolecularTransformer vocab is empty after removing special tokens")
    _MT_VOCAB_TOKENS = tuple(clean)
    _MT_TOKEN_TO_ID = {tok: idx + SMILES_CHAR_START_ID for idx, tok in enumerate(_MT_VOCAB_TOKENS)}
    _MT_ID_TO_TOKEN = {idx + SMILES_CHAR_START_ID: tok for idx, tok in enumerate(_MT_VOCAB_TOKENS)}
    _MT_BRACKET_ATOM_TOKENS = {tok for tok in _MT_VOCAB_TOKENS if _is_bracket_atom_token(tok)}


def _select_vocab_object(raw: object, *, field: str = "tgt") -> object:
    if isinstance(raw, dict) and "vocab" in raw:
        raw = raw["vocab"]
    if isinstance(raw, dict):
        if field in raw:
            return raw[field]
        if "tgt" in raw:
            return raw["tgt"]
        if "src" in raw:
            return raw["src"]
    if isinstance(raw, (list, tuple)):
        pairs = [item for item in raw if isinstance(item, (list, tuple)) and len(item) == 2]
        if pairs:
            by_name = {str(name): vocab for name, vocab in pairs}
            if field in by_name:
                return by_name[field]
            if "tgt" in by_name:
                return by_name["tgt"]
            if "src" in by_name:
                return by_name["src"]
    return raw


def extract_molecular_transformer_vocab_tokens(path: str | Path, *, field: str = "tgt") -> tuple[str, ...]:
    # The official legacy checkpoint stores torchtext Vocab objects, not only tensors.
    # This path is configured explicitly and must therefore point to a trusted artifact.
    raw = torch.load(Path(path), map_location="cpu", weights_only=False)
    vocab = _select_vocab_object(raw, field=str(field or "tgt"))
    if hasattr(vocab, "itos"):
        tokens = list(getattr(vocab, "itos"))
    elif isinstance(vocab, dict):
        tokens = [str(tok) for tok, _idx in sorted(vocab.items(), key=lambda item: int(item[1]))]
    elif isinstance(vocab, (list, tuple)):
        tokens = [str(tok) for tok in vocab]
    else:
        raise TypeError(f"unsupported MolecularTransformer vocab object: {type(vocab)!r}")
    clean: list[str] = []
    seen: set[str] = set()
    for raw_token in tokens:
        token = str(raw_token)
        if token.lower() in _MT_SPECIAL_TOKENS or not token or token in seen:
            continue
        clean.append(token)
        seen.add(token)
    if not clean:
        raise ValueError(f"no MolecularTransformer vocab tokens found in {path}")
    return tuple(clean)


def load_molecular_transformer_vocab_tokens(path: str | Path) -> tuple[str, ...]:
    raw = json.loads(Path(path).read_text(encoding="utf-8"))
    tokens = raw.get("tokens") if isinstance(raw, dict) else raw
    if not isinstance(tokens, list):
        raise TypeError(f"MolecularTransformer vocab token file must contain a list: {path}")
    clean: list[str] = []
    seen: set[str] = set()
    for raw_token in tokens:
        token = str(raw_token)
        if token.lower() in _MT_SPECIAL_TOKENS or not token or token in seen:
            continue
        clean.append(token)
        seen.add(token)
    if not clean:
        raise ValueError(f"no MolecularTransformer vocab tokens found in {path}")
    return tuple(clean)


def configure_molecular_transformer_vocab(
    *,
    vocab_checkpoint: str | Path | None = None,
    vocab_tokens_path: str | Path | None = None,
    tokens: list[str] | tuple[str, ...] | None = None,
    extra_tokens: list[str] | tuple[str, ...] | None = None,
    field: str = "tgt",
) -> tuple[str, ...]:
    if vocab_tokens_path is not None:
        vocab_tokens = load_molecular_transformer_vocab_tokens(vocab_tokens_path)
    elif vocab_checkpoint is not None:
        vocab_tokens = extract_molecular_transformer_vocab_tokens(vocab_checkpoint, field=field)
    elif tokens is not None:
        vocab_tokens = tuple(str(token) for token in tokens)
    else:
        vocab_tokens = _MT_FALLBACK_VOCAB_TOKENS
    if extra_tokens:
        vocab_tokens = tuple(dict.fromkeys([*vocab_tokens, *(str(token) for token in extra_tokens)]))
    _set_molecular_transformer_vocab(vocab_tokens)
    return _MT_VOCAB_TOKENS


def _is_bracket_atom_token(text: str) -> bool:
    return len(str(text)) > 2 and str(text).startswith("[") and str(text).endswith("]")


_set_molecular_transformer_vocab(_MT_FALLBACK_VOCAB_TOKENS)


def normalize_smiles_tokenizer(tokenizer: str | None = None) -> str:
    value = str(tokenizer or SMILES_TOKENIZER_CHAR).lower()
    if value in {"char", "character", "chars"}:
        return SMILES_TOKENIZER_CHAR
    if value in {"regex", "token", "tokens", "tokenized"}:
        return SMILES_TOKENIZER_REGEX
    if value in {"mt", "molecule_transformer", "molecular_transformer", "moleculartransformer", "molecular-transformer"}:
        return SMILES_TOKENIZER_MOLECULAR_TRANSFORMER
    raise ValueError(f"unsupported Product SMILES tokenizer: {tokenizer!r}")


def product_smiles_vocab_size(tokenizer: str | None = None) -> int:
    mode = normalize_smiles_tokenizer(tokenizer)
    if mode == SMILES_TOKENIZER_REGEX:
        return PRODUCT_SMILES_REGEX_VOCAB_SIZE
    if mode == SMILES_TOKENIZER_MOLECULAR_TRANSFORMER:
        return SMILES_CHAR_START_ID + len(_MT_VOCAB_TOKENS)
    return PRODUCT_SMILES_VOCAB_SIZE


def product_smiles_token_id(token: str, *, tokenizer: str | None = None) -> int:
    mode = normalize_smiles_tokenizer(tokenizer)
    if mode == SMILES_TOKENIZER_REGEX:
        return int(_REGEX_TOKEN_TO_ID.get(str(token), SMILES_UNK_TOKEN_ID))
    if mode == SMILES_TOKENIZER_MOLECULAR_TRANSFORMER:
        return int(_MT_TOKEN_TO_ID.get(str(token), SMILES_UNK_TOKEN_ID))
    if len(str(token)) != 1:
        return SMILES_UNK_TOKEN_ID
    return int(_CHAR_TO_ID.get(str(token), SMILES_UNK_TOKEN_ID))


def product_smiles_token_text(token_id: int, *, tokenizer: str | None = None) -> str:
    token_id = int(token_id)
    if token_id == SMILES_PAD_TOKEN_ID:
        return "<pad>"
    if token_id == SMILES_BOS_TOKEN_ID:
        return "<bos>"
    if token_id == SMILES_EOS_TOKEN_ID:
        return "<eos>"
    if token_id == SMILES_UNK_TOKEN_ID:
        return "<unk>"
    mode = normalize_smiles_tokenizer(tokenizer)
    if mode == SMILES_TOKENIZER_REGEX:
        return _REGEX_ID_TO_TOKEN.get(token_id, "?")
    if mode == SMILES_TOKENIZER_MOLECULAR_TRANSFORMER:
        return _MT_ID_TO_TOKEN.get(token_id, "?")
    return _ID_TO_CHAR.get(token_id, "?")


_ORGANIC_ATOM_TOKENS = {
    "B",
    "C",
    "N",
    "O",
    "P",
    "S",
    "F",
    "I",
    "Cl",
    "Br",
    "Si",
    "Na",
    "Li",
    "Al",
    "Ca",
    "Mg",
    "Zn",
    "Sn",
    "Fe",
    "Cu",
    "Mn",
    "Co",
    "Ni",
    "Se",
    "As",
    "Hg",
    "Ag",
    "Au",
    "Pt",
    "Pd",
    "Pb",
    "Bi",
    "Sb",
    "Te",
    "b",
    "c",
    "n",
    "o",
    "p",
    "s",
    "se",
    "as",
}
_BOND_TOKENS = {"-", "=", "#", ":", "/", "\\"}
_RING_TOKENS = set("0123456789") | set(_REGEX_RING_TOKENS)
_BRACKET_FORBIDDEN_TOKENS = {"<pad>", "<bos>", "<unk>", "<eos>", "[", "(", ")", "."}


def _token_texts_from_ids(token_ids: list[int] | torch.Tensor, *, tokenizer: str | None) -> list[str]:
    if isinstance(token_ids, torch.Tensor):
        ids = [int(x) for x in token_ids.detach().cpu().tolist()]
    else:
        ids = [int(x) for x in token_ids]
    out: list[str] = []
    for token_id in ids:
        text = product_smiles_token_text(token_id, tokenizer=tokenizer)
        if text in {"<pad>", "<bos>"}:
            continue
        if text == "<eos>":
            break
        out.append(text)
    return out


def _is_atom_text(text: str, *, tokenizer: str | None) -> bool:
    mode = normalize_smiles_tokenizer(tokenizer)
    token = str(text)
    return token in _ORGANIC_ATOM_TOKENS or (
        mode == SMILES_TOKENIZER_MOLECULAR_TRANSFORMER and _is_bracket_atom_token(token)
    )


def _smiles_prefix_state(token_ids: list[int] | torch.Tensor, *, tokenizer: str | None) -> dict[str, object]:
    mode = normalize_smiles_tokenizer(tokenizer)
    texts = _token_texts_from_ids(token_ids, tokenizer=tokenizer)
    state = smiles_lexical_initial_state(tokenizer=mode)
    for text in texts:
        state = smiles_lexical_state_update_text(state, text, tokenizer=mode)
    out = dict(state)
    out["texts"] = texts
    return out


def smiles_lexical_initial_state(*, tokenizer: str | None = None) -> dict[str, object]:
    mode = normalize_smiles_tokenizer(tokenizer)
    return {
        "tokenizer": mode,
        "bracket_open": False,
        "bracket_payload": 0,
        "paren_balance": 0,
        "previous": "",
        "last_outside": "",
        "atom_like": False,
        "decoded_len": 0,
    }


def _lexical_state_atom_like(last_outside: str, *, tokenizer: str | None) -> bool:
    return (
        _is_atom_text(last_outside, tokenizer=tokenizer)
        or last_outside == "]"
        or last_outside == ")"
        or last_outside in _RING_TOKENS
    )


def smiles_lexical_state_update_text(
    state: dict[str, object],
    text: str,
    *,
    tokenizer: str | None = None,
) -> dict[str, object]:
    """Return the next compact lexical state after appending one token text."""

    mode = normalize_smiles_tokenizer(tokenizer or state.get("tokenizer"))
    token = str(text)
    if token in {"<pad>", "<bos>"}:
        return dict(state)
    if token == "<eos>":
        return dict(state)

    out = dict(state)
    bracket_open = bool(out.get("bracket_open", False))
    bracket_payload = int(out.get("bracket_payload", 0))
    paren_balance = int(out.get("paren_balance", 0))
    last_outside = str(out.get("last_outside", ""))

    if mode == SMILES_TOKENIZER_MOLECULAR_TRANSFORMER and _is_bracket_atom_token(token):
        last_outside = token
        bracket_open = False
    elif bracket_open:
        if token == "]":
            bracket_open = False
            last_outside = token
        else:
            bracket_payload += 1
    else:
        if token == "[":
            bracket_open = True
            bracket_payload = 0
        elif token == "(":
            paren_balance += 1
        elif token == ")":
            paren_balance = max(0, paren_balance - 1)
        last_outside = token

    out.update(
        {
            "tokenizer": mode,
            "bracket_open": bracket_open,
            "bracket_payload": bracket_payload,
            "paren_balance": paren_balance,
            "previous": token,
            "last_outside": last_outside,
            "atom_like": _lexical_state_atom_like(last_outside, tokenizer=mode),
            "decoded_len": int(out.get("decoded_len", 0)) + 1,
        }
    )
    return out


def smiles_lexical_state_update(
    state: dict[str, object],
    token_id: int,
    *,
    tokenizer: str | None = None,
) -> dict[str, object]:
    mode = normalize_smiles_tokenizer(tokenizer or state.get("tokenizer"))
    text = product_smiles_token_text(int(token_id), tokenizer=mode)
    return smiles_lexical_state_update_text(state, text, tokenizer=mode)


def smiles_lexical_state_from_tokens(
    token_ids: list[int] | torch.Tensor,
    *,
    tokenizer: str | None = None,
) -> dict[str, object]:
    mode = normalize_smiles_tokenizer(tokenizer)
    state = smiles_lexical_initial_state(tokenizer=mode)
    if isinstance(token_ids, torch.Tensor):
        ids = [int(x) for x in token_ids.detach().cpu().tolist()]
    else:
        ids = [int(x) for x in token_ids]
    for token_id in ids:
        text = product_smiles_token_text(token_id, tokenizer=mode)
        if text == "<eos>":
            break
        state = smiles_lexical_state_update_text(state, text, tokenizer=mode)
    return state


def _lexical_device_key(device: torch.device | None) -> str:
    if device is None:
        return "cpu"
    return str(device)


def _cached_lexical_static_mask(
    mode: str,
    *,
    kind: str,
    vocab_size: int,
    device: torch.device | None,
) -> torch.Tensor:
    key = (str(mode), int(vocab_size), str(kind), _lexical_device_key(device))
    cached = _LEXICAL_STATIC_MASK_CACHE.get(key)
    if cached is not None:
        return cached
    cpu_mask = torch.zeros((int(vocab_size),), dtype=torch.bool)

    def _mark(text: str) -> None:
        idx = product_smiles_token_id(text, tokenizer=mode)
        if 0 <= idx < int(vocab_size) and idx != SMILES_UNK_TOKEN_ID:
            cpu_mask[idx] = True

    if kind == "atoms":
        for text in _ORGANIC_ATOM_TOKENS:
            _mark(text)
        if mode == SMILES_TOKENIZER_MOLECULAR_TRANSFORMER:
            for text in _MT_BRACKET_ATOM_TOKENS:
                _mark(text)
        else:
            _mark("[")
    elif kind == "bonds":
        for text in _BOND_TOKENS:
            _mark(text)
    elif kind == "rings":
        for text in _RING_TOKENS:
            _mark(text)
    elif kind == "bracket_payload":
        for idx in range(SMILES_CHAR_START_ID, int(vocab_size)):
            text = product_smiles_token_text(idx, tokenizer=mode)
            if text not in _BRACKET_FORBIDDEN_TOKENS:
                cpu_mask[idx] = True
    else:
        raise ValueError(f"unknown lexical static mask kind: {kind!r}")
    mask = cpu_mask if device is None else cpu_mask.to(device=device)
    _LEXICAL_STATIC_MASK_CACHE[key] = mask
    return mask


def smiles_lexical_allowed_mask(
    token_ids: list[int] | torch.Tensor,
    *,
    tokenizer: str | None = None,
    min_len: int = 1,
    max_paren_depth: int = 12,
    device: torch.device | None = None,
) -> torch.Tensor:
    """Return a lightweight SMILES lexical-state mask for beam decoding.

    This is intentionally a decoder-side guard, not a replacement for RDKit
    validation. It prevents obvious invalid continuations that make beam search
    spend most probability mass on impossible strings.
    """

    mode = normalize_smiles_tokenizer(tokenizer)
    vocab_size = product_smiles_vocab_size(mode)
    state = smiles_lexical_state_from_tokens(token_ids, tokenizer=mode)
    return smiles_lexical_allowed_mask_from_state(
        state,
        tokenizer=mode,
        min_len=min_len,
        max_paren_depth=max_paren_depth,
        device=device,
    )


def smiles_lexical_allowed_mask_from_state(
    state: dict[str, object],
    *,
    tokenizer: str | None = None,
    min_len: int = 1,
    max_paren_depth: int = 12,
    device: torch.device | None = None,
) -> torch.Tensor:
    mode = normalize_smiles_tokenizer(tokenizer or state.get("tokenizer"))
    vocab_size = product_smiles_vocab_size(mode)
    previous = str(state["previous"])
    last_outside = str(state["last_outside"])
    bracket_open = bool(state["bracket_open"])
    bracket_payload = int(state["bracket_payload"])
    paren_balance = int(state["paren_balance"])
    atom_like = bool(state["atom_like"])
    decoded_len = int(state.get("decoded_len", 0))
    allowed = torch.zeros((vocab_size,), dtype=torch.bool, device=device)

    def _allow(text: str) -> None:
        idx = product_smiles_token_id(text, tokenizer=mode)
        if 0 <= idx < vocab_size and idx != SMILES_UNK_TOKEN_ID:
            allowed[idx] = True

    def _allow_atoms() -> None:
        allowed.logical_or_(
            _cached_lexical_static_mask(mode, kind="atoms", vocab_size=vocab_size, device=device)
        )

    if bracket_open:
        allowed.logical_or_(
            _cached_lexical_static_mask(mode, kind="bracket_payload", vocab_size=vocab_size, device=device)
        )
        if bracket_payload > 0:
            _allow("]")
        return allowed

    expecting_atom = (
        decoded_len == 0
        or previous in {"", ".", "("}
        or previous in _BOND_TOKENS
    )
    if expecting_atom:
        _allow_atoms()
        if previous == "(":
            allowed.logical_or_(
                _cached_lexical_static_mask(mode, kind="bonds", vocab_size=vocab_size, device=device)
            )
        return allowed

    if atom_like:
        _allow_atoms()
        allowed.logical_or_(
            _cached_lexical_static_mask(mode, kind="bonds", vocab_size=vocab_size, device=device)
        )
        allowed.logical_or_(
            _cached_lexical_static_mask(mode, kind="rings", vocab_size=vocab_size, device=device)
        )
        if paren_balance < int(max_paren_depth):
            _allow("(")
        if paren_balance > 0 and last_outside not in _BOND_TOKENS and last_outside != ".":
            _allow(")")
        _allow(".")
        if decoded_len >= int(min_len) and paren_balance == 0:
            allowed[SMILES_EOS_TOKEN_ID] = True
        return allowed

    _allow_atoms()
    return allowed


def _regex_tokenize_smiles(smiles: str) -> list[str]:
    text = str(smiles)
    out: list[str] = []
    pos = 0
    while pos < len(text):
        matched = None
        for token in _REGEX_GREEDY_TOKENS:
            if text.startswith(token, pos):
                matched = token
                break
        if matched is None:
            out.append(text[pos])
            pos += 1
        else:
            out.append(matched)
            pos += len(matched)
    return out


def _molecular_transformer_tokenize_smiles(smiles: str) -> list[str]:
    text = str(smiles)
    out: list[str] = []
    pos = 0
    while pos < len(text):
        match = _MT_TOKEN_RE.match(text, pos)
        if match is None:
            out.append(text[pos])
            pos += 1
        else:
            token = match.group(0)
            out.append(token)
            pos = int(match.end())
    return out


def tokenize_product_smiles(smiles: str, *, tokenizer: str | None = None) -> list[str]:
    mode = normalize_smiles_tokenizer(tokenizer)
    if mode == SMILES_TOKENIZER_REGEX:
        return _regex_tokenize_smiles(str(smiles))
    if mode == SMILES_TOKENIZER_MOLECULAR_TRANSFORMER:
        return _molecular_transformer_tokenize_smiles(str(smiles))
    return list(str(smiles))


def encode_product_smiles(
    smiles: str,
    *,
    max_len: int,
    strict: bool = True,
    tokenizer: str | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    mode = normalize_smiles_tokenizer(tokenizer)
    tokens = [SMILES_BOS_TOKEN_ID]
    for token in tokenize_product_smiles(str(smiles), tokenizer=mode):
        token_id = product_smiles_token_id(token, tokenizer=mode)
        if strict and token_id == SMILES_UNK_TOKEN_ID:
            raise RuntimeError(f"product SMILES token {token!r} is absent from the {mode} vocabulary")
        tokens.append(token_id)
    tokens.append(SMILES_EOS_TOKEN_ID)
    if len(tokens) > int(max_len):
        if strict:
            raise RuntimeError(f"product SMILES length {len(tokens)} exceeds max_len={int(max_len)}")
        tokens = tokens[: int(max_len)]
        tokens[-1] = SMILES_EOS_TOKEN_ID
    valid = [True] * len(tokens)
    pad = int(max_len) - len(tokens)
    if pad > 0:
        tokens.extend([SMILES_PAD_TOKEN_ID] * pad)
        valid.extend([False] * pad)
    return torch.tensor(tokens, dtype=torch.long), torch.tensor(valid, dtype=torch.bool)


def decode_product_smiles_token_ids(token_ids: list[int] | torch.Tensor, *, tokenizer: str | None = None) -> str:
    mode = normalize_smiles_tokenizer(tokenizer)
    if isinstance(token_ids, torch.Tensor):
        ids = [int(x) for x in token_ids.detach().cpu().tolist()]
    else:
        ids = [int(x) for x in token_ids]
    chars: list[str] = []
    for token_id in ids:
        if token_id in {SMILES_PAD_TOKEN_ID, SMILES_EOS_TOKEN_ID}:
            break
        if token_id == SMILES_BOS_TOKEN_ID:
            continue
        if token_id == SMILES_UNK_TOKEN_ID:
            chars.append("?")
            continue
        if mode == SMILES_TOKENIZER_REGEX:
            chars.append(_REGEX_ID_TO_TOKEN.get(token_id, "?"))
        elif mode == SMILES_TOKENIZER_MOLECULAR_TRANSFORMER:
            chars.append(_MT_ID_TO_TOKEN.get(token_id, "?"))
        else:
            chars.append(_ID_TO_CHAR.get(token_id, "?"))
    return "".join(chars)


class ProductSMILESDecoderLayer(nn.Module):
    def __init__(self, d_model: int, num_heads: int, dropout: float = 0.0, hidden_mult: float = 4.0) -> None:
        super().__init__()
        hidden_dim = max(int(d_model), int(round(float(d_model) * float(hidden_mult))))
        self.self_attn = nn.MultiheadAttention(int(d_model), int(num_heads), dropout=float(dropout), batch_first=True)
        self.cross_attn = nn.MultiheadAttention(int(d_model), int(num_heads), dropout=float(dropout), batch_first=True)
        self.ffn = nn.Sequential(
            nn.Linear(int(d_model), hidden_dim),
            nn.GELU(),
            nn.Dropout(float(dropout)),
            nn.Linear(hidden_dim, int(d_model)),
        )
        self.norm_self = nn.LayerNorm(int(d_model))
        self.norm_cross = nn.LayerNorm(int(d_model))
        self.norm_ffn = nn.LayerNorm(int(d_model))
        self.dropout = nn.Dropout(float(dropout))

    def forward(
        self,
        x: torch.Tensor,
        memory: torch.Tensor,
        *,
        causal_mask: torch.Tensor,
        memory_key_padding_mask: torch.Tensor,
    ) -> torch.Tensor:
        y = self.norm_self(x)
        y, _ = self.self_attn(y, y, y, attn_mask=causal_mask, need_weights=False)
        x = x + self.dropout(y)
        y = self.norm_cross(x)
        y, _ = self.cross_attn(
            y,
            memory,
            memory,
            key_padding_mask=memory_key_padding_mask,
            need_weights=False,
        )
        x = x + self.dropout(y)
        y = self.ffn(self.norm_ffn(x))
        return x + self.dropout(y)


class ProductSMILESSourceEncoderLayer(nn.Module):
    def __init__(self, d_model: int, num_heads: int, dropout: float = 0.0, hidden_mult: float = 4.0) -> None:
        super().__init__()
        hidden_dim = max(int(d_model), int(round(float(d_model) * float(hidden_mult))))
        self.self_attn = nn.MultiheadAttention(int(d_model), int(num_heads), dropout=float(dropout), batch_first=True)
        self.ffn = nn.Sequential(
            nn.Linear(int(d_model), hidden_dim),
            nn.GELU(),
            nn.Dropout(float(dropout)),
            nn.Linear(hidden_dim, int(d_model)),
        )
        self.norm_self = nn.LayerNorm(int(d_model))
        self.norm_ffn = nn.LayerNorm(int(d_model))
        self.dropout = nn.Dropout(float(dropout))

    def forward(
        self,
        x: torch.Tensor,
        *,
        key_padding_mask: torch.Tensor,
        attn_bias: torch.Tensor | None = None,
    ) -> torch.Tensor:
        y = self.norm_self(x)
        attn_mask = None
        if attn_bias is not None:
            if attn_bias.ndim != 4:
                raise ValueError(f"source attn_bias must have shape (batch, heads, length, length), got {tuple(attn_bias.shape)}")
            batch, heads, q_len, k_len = attn_bias.shape
            if int(batch) != int(x.shape[0]) or int(q_len) != int(x.shape[1]) or int(k_len) != int(x.shape[1]):
                raise ValueError(
                    "source attn_bias shape mismatch: "
                    f"bias={tuple(attn_bias.shape)} x={tuple(x.shape)}"
                )
            attn_mask = attn_bias.to(device=x.device, dtype=x.dtype).reshape(batch * heads, q_len, k_len)
        padding_mask = key_padding_mask
        if attn_mask is not None:
            mask_value = torch.finfo(x.dtype).min if x.dtype.is_floating_point else -1.0e9
            padding_mask = torch.zeros_like(key_padding_mask, dtype=x.dtype).masked_fill(
                key_padding_mask.to(device=x.device).bool(),
                mask_value,
            )
        y, _ = self.self_attn(y, y, y, attn_mask=attn_mask, key_padding_mask=padding_mask, need_weights=False)
        x = x + self.dropout(y)
        y = self.ffn(self.norm_ffn(x))
        return x + self.dropout(y)


class ProductSMILESDecoder(nn.Module):
    def __init__(
        self,
        *,
        d_model: int,
        d_pair: int,
        vocab_size: int = PRODUCT_SMILES_VOCAB_SIZE,
        max_len: int = 512,
        num_layers: int = 4,
        num_heads: int = 8,
        dropout: float = 0.05,
        hidden_mult: float = 4.0,
        memory_mode: str = "atom_only",
        source_num_layers: int = 2,
        source_copy_logit_bias: float = 0.0,
        source_copy_mode: str = "bias",
        source_copy_gate_init: float = 0.0,
        source_copy_gate_cap_start: float = 1.0,
        source_copy_gate_cap_end: float = 1.0,
        source_copy_gate_cap_warmup_steps: int = 0,
        source_copy_step_offset: int = 0,
        atom_memory_scale: float = 1.0,
        pair_memory_scale: float = 1.0,
        atom_memory_unmask_start_step: int = 0,
        atom_memory_unmask_warmup_steps: int = 0,
        source_graph_gate_init: float = 0.0,
        source_graph_scale: float = 1.0,
        source_pair_bias: bool = False,
        source_pair_bias_gate_init: float = 0.0,
        source_pair_bias_scale: float = 1.0,
        source_pair_bias_max: float = 4.0,
        use_candidate_scorer: bool = False,
        candidate_scorer_dropout: float = 0.05,
        candidate_scorer_hidden_mult: float = 2.0,
    ) -> None:
        super().__init__()
        self.d_model = int(d_model)
        self.vocab_size = int(vocab_size)
        self.max_len = int(max_len)
        self.source_copy_logit_bias = float(source_copy_logit_bias)
        self.source_copy_gate_cap_start = float(source_copy_gate_cap_start)
        self.source_copy_gate_cap_end = float(source_copy_gate_cap_end)
        self.source_copy_gate_cap_warmup_steps = int(source_copy_gate_cap_warmup_steps)
        self.source_copy_step_offset = max(0, int(source_copy_step_offset))
        self.source_copy_step = 0
        self.source_copy_mode = str(source_copy_mode or "bias").lower()
        if self.source_copy_mode in {"static", "static_bias", "logit_bias"}:
            self.source_copy_mode = "bias"
        if self.source_copy_mode in {"pointer", "copy", "ptr_gen"}:
            self.source_copy_mode = "pointer_generator"
        if self.source_copy_mode not in {"none", "bias", "pointer_generator"}:
            raise ValueError(f"unsupported Product SMILES source_copy_mode: {source_copy_mode}")
        self.memory_mode = str(memory_mode or "atom_only").lower()
        if self.memory_mode in {"source_primary_graph", "graph_source", "graph_biased_source"}:
            self.memory_mode = "source_primary"
        if self.memory_mode not in {"atom_only", "source_only", "hybrid", "concat", "source_primary"}:
            raise ValueError(f"unsupported Product SMILES memory_mode: {memory_mode}")
        self.atom_memory_scale = float(atom_memory_scale)
        self.pair_memory_scale = float(pair_memory_scale)
        self.source_graph_scale = float(source_graph_scale)
        self.use_source_pair_bias = bool(source_pair_bias)
        self.source_pair_bias_scale = float(source_pair_bias_scale)
        self.source_pair_bias_max = max(0.0, float(source_pair_bias_max))
        self.atom_memory_unmask_start_step = max(0, int(atom_memory_unmask_start_step))
        self.atom_memory_unmask_warmup_steps = max(0, int(atom_memory_unmask_warmup_steps))
        if self.atom_memory_scale < 0.0:
            raise ValueError("Product SMILES atom_memory_scale must be non-negative")
        if self.pair_memory_scale < 0.0:
            raise ValueError("Product SMILES pair_memory_scale must be non-negative")
        self.token_emb = nn.Embedding(self.vocab_size, int(d_model))
        self.pos_emb = nn.Embedding(self.max_len, int(d_model))
        self.atom_memory_type = nn.Parameter(torch.zeros(int(d_model)))
        self.source_memory_type = nn.Parameter(torch.zeros(int(d_model)))
        self.pair_to_atom_memory = nn.Sequential(
            nn.LayerNorm(int(d_pair)),
            nn.Linear(int(d_pair), int(d_model)),
            nn.GELU(),
            nn.Linear(int(d_model), int(d_model)),
        )
        self.source_layers = nn.ModuleList(
            [
                ProductSMILESSourceEncoderLayer(
                    d_model=int(d_model),
                    num_heads=int(num_heads),
                    dropout=float(dropout),
                    hidden_mult=float(hidden_mult),
                )
                for _ in range(max(0, int(source_num_layers)))
            ]
        )
        self.source_norm = nn.LayerNorm(int(d_model))
        self.source_graph_proj = nn.Sequential(
            nn.LayerNorm(int(d_model)),
            nn.Linear(int(d_model), int(d_model)),
        )
        final_source_graph = self.source_graph_proj[-1]
        if isinstance(final_source_graph, nn.Linear):
            nn.init.zeros_(final_source_graph.weight)
            if final_source_graph.bias is not None:
                nn.init.zeros_(final_source_graph.bias)
        self.source_graph_gate = nn.Parameter(torch.tensor(float(source_graph_gate_init)))
        self.source_pair_bias_proj = nn.Sequential(
            nn.LayerNorm(int(d_pair)),
            nn.Linear(int(d_pair), int(num_heads)),
        )
        final_pair_bias = self.source_pair_bias_proj[-1]
        if isinstance(final_pair_bias, nn.Linear):
            nn.init.zeros_(final_pair_bias.weight)
            if final_pair_bias.bias is not None:
                nn.init.zeros_(final_pair_bias.bias)
        self.source_pair_bias_gate = nn.Parameter(torch.tensor(float(source_pair_bias_gate_init)))
        self.layers = nn.ModuleList(
            [
                ProductSMILESDecoderLayer(
                    d_model=int(d_model),
                    num_heads=int(num_heads),
                    dropout=float(dropout),
                    hidden_mult=float(hidden_mult),
                )
                for _ in range(int(num_layers))
            ]
        )
        self.out_norm = nn.LayerNorm(int(d_model))
        self.out_proj = nn.Linear(int(d_model), self.vocab_size)
        self.use_candidate_scorer = bool(use_candidate_scorer)
        candidate_hidden = max(1, int(round(float(candidate_scorer_hidden_mult) * float(d_model))))
        self.candidate_scorer = (
            nn.Sequential(
                nn.LayerNorm(int(d_model) * 4 + 4),
                nn.Linear(int(d_model) * 4 + 4, candidate_hidden),
                nn.GELU(),
                nn.Dropout(float(candidate_scorer_dropout)),
                nn.Linear(candidate_hidden, 1),
            )
            if self.use_candidate_scorer
            else None
        )
        self.copy_query = nn.Linear(int(d_model), int(d_model), bias=False)
        self.copy_key = nn.Linear(int(d_model), int(d_model), bias=False)
        self.copy_gate = nn.Sequential(
            nn.Linear(int(d_model) * 2, int(d_model)),
            nn.GELU(),
            nn.Linear(int(d_model), 1),
        )
        final_gate = self.copy_gate[-1]
        if isinstance(final_gate, nn.Linear) and final_gate.bias is not None:
            nn.init.constant_(final_gate.bias, float(source_copy_gate_init))
        self.last_source_copy_gate_mean: torch.Tensor | None = None
        self.last_source_copy_gate_cap: torch.Tensor | None = None
        self.last_source_copy_gate: torch.Tensor | None = None

    def set_source_copy_step(self, step: int) -> None:
        self.source_copy_step = max(0, int(step))

    def source_copy_gate_cap(self, *, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
        warmup = max(0, int(self.source_copy_gate_cap_warmup_steps))
        if warmup <= 0:
            cap = float(self.source_copy_gate_cap_end)
        else:
            effective_step = max(0, int(self.source_copy_step) - int(self.source_copy_step_offset))
            frac = min(1.0, max(0.0, float(effective_step) / float(warmup)))
            cap = float(self.source_copy_gate_cap_start) + (
                float(self.source_copy_gate_cap_end) - float(self.source_copy_gate_cap_start)
            ) * frac
        cap = max(0.0, min(1.0, cap))
        return torch.tensor(cap, device=device, dtype=dtype)

    def atom_memory_unmask_fraction(self) -> float:
        start = max(0, int(self.atom_memory_unmask_start_step))
        warmup = max(0, int(self.atom_memory_unmask_warmup_steps))
        step = max(0, int(self.source_copy_step))
        if start <= 0 and warmup <= 0:
            return 1.0
        if step < start:
            return 0.0
        if warmup <= 0:
            return 1.0
        return min(1.0, max(0.0, float(step - start) / float(warmup)))

    def encode_source(
        self,
        source_token_ids: torch.Tensor,
        source_valid_mask: torch.Tensor | None = None,
        source_token_feature: torch.Tensor | None = None,
        source_token_feature_mask: torch.Tensor | None = None,
        source_pair_attn_bias: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if source_token_ids.ndim != 2:
            raise ValueError(
                f"source_token_ids must have shape (batch, length), got {tuple(source_token_ids.shape)}"
            )
        if int(source_token_ids.shape[1]) > self.max_len:
            raise RuntimeError(
                f"SMILES source length {int(source_token_ids.shape[1])} exceeds max_len={self.max_len}"
            )
        if source_valid_mask is None:
            source_mask = source_token_ids.ne(SMILES_PAD_TOKEN_ID)
        else:
            source_mask = source_valid_mask.to(device=source_token_ids.device).bool()
        batch_size, seq_len = source_token_ids.shape
        pos = torch.arange(seq_len, device=source_token_ids.device).unsqueeze(0).expand(batch_size, seq_len)
        x = self.token_emb(source_token_ids.clamp(0, self.vocab_size - 1)) + self.pos_emb(pos)
        if source_token_feature is not None:
            if source_token_feature.shape[:2] != source_token_ids.shape or int(source_token_feature.shape[-1]) != self.d_model:
                raise ValueError(
                    "source_token_feature must have shape (batch, length, d_model), got "
                    f"{tuple(source_token_feature.shape)} for source ids {tuple(source_token_ids.shape)}"
                )
            graph_delta = self.source_graph_proj(source_token_feature.to(device=x.device, dtype=x.dtype))
            if source_token_feature_mask is not None:
                if tuple(source_token_feature_mask.shape) != tuple(source_token_ids.shape):
                    raise ValueError(
                        "source_token_feature_mask must have shape (batch, length), got "
                        f"{tuple(source_token_feature_mask.shape)} for source ids {tuple(source_token_ids.shape)}"
                    )
                graph_delta = graph_delta * source_token_feature_mask.to(device=x.device, dtype=x.dtype).unsqueeze(-1)
            gate = torch.tanh(self.source_graph_gate).to(device=x.device, dtype=x.dtype)
            x = x + float(self.source_graph_scale) * gate * graph_delta
        key_padding_mask = ~source_mask
        for layer in self.source_layers:
            x = layer(x, key_padding_mask=key_padding_mask, attn_bias=source_pair_attn_bias)
        return self.source_norm(x), source_mask

    def source_graph_gate_value(self, *, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
        return torch.tanh(self.source_graph_gate).to(device=device, dtype=dtype)

    def source_pair_bias_gate_value(self, *, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
        return torch.tanh(self.source_pair_bias_gate).to(device=device, dtype=dtype)

    def source_token_atom_feature(
        self,
        atom_memory: torch.Tensor,
        atom_mask: torch.Tensor,
        pair_memory: torch.Tensor | None,
        source_token_atom_mask: torch.Tensor | None,
    ) -> tuple[torch.Tensor | None, torch.Tensor | None]:
        if source_token_atom_mask is None:
            return None, None
        if source_token_atom_mask.ndim != 3:
            raise ValueError(
                "source_token_atom_mask must have shape (batch, source_length, n_atoms), got "
                f"{tuple(source_token_atom_mask.shape)}"
            )
        if (
            int(source_token_atom_mask.shape[0]) != int(atom_memory.shape[0])
            or int(source_token_atom_mask.shape[2]) != int(atom_memory.shape[1])
        ):
            raise ValueError(
                "source_token_atom_mask shape mismatch: "
                f"mask={tuple(source_token_atom_mask.shape)} atom_memory={tuple(atom_memory.shape)}"
            )
        atom_valid = atom_mask.to(device=atom_memory.device).bool()
        atom_feature = atom_memory
        if pair_memory is not None:
            pair = pair_memory.to(device=atom_memory.device, dtype=atom_memory.dtype)
            partner_mask = atom_valid.to(dtype=pair.dtype).unsqueeze(1).unsqueeze(-1)
            denom = partner_mask.sum(dim=2).clamp_min(1.0)
            pair_summary = (pair * partner_mask).sum(dim=2) / denom
            atom_feature = atom_feature + self.pair_to_atom_memory(pair_summary)
        weights = source_token_atom_mask.to(device=atom_memory.device, dtype=atom_memory.dtype)
        weights = weights * atom_valid.unsqueeze(1).to(dtype=weights.dtype)
        denom = weights.sum(dim=-1, keepdim=True).clamp_min(1.0)
        pooled = torch.bmm(weights, atom_feature) / denom
        has_atom = weights.sum(dim=-1, keepdim=True) > 0
        pooled = pooled * has_atom.to(dtype=pooled.dtype)
        return pooled, has_atom.squeeze(-1)

    def source_token_pair_attn_bias(
        self,
        pair_memory: torch.Tensor | None,
        atom_mask: torch.Tensor,
        source_token_atom_mask: torch.Tensor | None,
    ) -> tuple[torch.Tensor | None, torch.Tensor | None]:
        if not self.use_source_pair_bias or pair_memory is None or source_token_atom_mask is None:
            return None, None
        if source_token_atom_mask.ndim != 3:
            raise ValueError(
                "source_token_atom_mask must have shape (batch, source_length, n_atoms), got "
                f"{tuple(source_token_atom_mask.shape)}"
            )
        if (
            int(source_token_atom_mask.shape[0]) != int(pair_memory.shape[0])
            or int(source_token_atom_mask.shape[2]) != int(pair_memory.shape[1])
            or int(pair_memory.shape[1]) != int(pair_memory.shape[2])
        ):
            raise ValueError(
                "source pair-bias mask shape mismatch: "
                f"mask={tuple(source_token_atom_mask.shape)} pair_memory={tuple(pair_memory.shape)}"
            )
        atom_valid = atom_mask.to(device=pair_memory.device).bool()
        weights = source_token_atom_mask.to(device=pair_memory.device, dtype=pair_memory.dtype)
        weights = weights * atom_valid.unsqueeze(1).to(dtype=weights.dtype)
        denom = weights.sum(dim=-1, keepdim=True).clamp_min(1.0)
        weights = weights / denom
        has_atom = weights.sum(dim=-1) > 0
        pair = pair_memory.to(device=pair_memory.device, dtype=pair_memory.dtype)
        left_pooled = torch.einsum("bli,bijd->bljd", weights, pair)
        token_pair = torch.einsum("bljd,bmj->blmd", left_pooled, weights)
        bias = self.source_pair_bias_proj(token_pair).permute(0, 3, 1, 2).contiguous()
        gate = self.source_pair_bias_gate_value(device=bias.device, dtype=bias.dtype)
        bias = bias * (float(self.source_pair_bias_scale) * gate)
        if self.source_pair_bias_max > 0.0:
            bias = bias.clamp(min=-float(self.source_pair_bias_max), max=float(self.source_pair_bias_max))
        valid_pair = has_atom.unsqueeze(2) & has_atom.unsqueeze(1)
        bias = bias * valid_pair.unsqueeze(1).to(dtype=bias.dtype)
        return bias, valid_pair

    def source_copy_mask(
        self,
        source_token_ids: torch.Tensor | None,
        source_valid_mask: torch.Tensor | None = None,
    ) -> torch.Tensor | None:
        if source_token_ids is None:
            return None
        if source_token_ids.ndim != 2:
            raise ValueError(
                f"source_token_ids must have shape (batch, length), got {tuple(source_token_ids.shape)}"
            )
        source_ids = source_token_ids.long().clamp(0, self.vocab_size - 1)
        if source_valid_mask is None:
            valid = source_ids.ne(SMILES_PAD_TOKEN_ID)
        else:
            valid = source_valid_mask.to(device=source_ids.device).bool()
        valid = (
            valid
            & source_ids.ne(SMILES_PAD_TOKEN_ID)
            & source_ids.ne(SMILES_BOS_TOKEN_ID)
            & source_ids.ne(SMILES_EOS_TOKEN_ID)
            & source_ids.ne(SMILES_UNK_TOKEN_ID)
        )
        one_hot = F.one_hot(source_ids, num_classes=self.vocab_size).bool()
        return (one_hot & valid.unsqueeze(-1)).any(dim=1)

    def source_copy_position_mask(
        self,
        source_token_ids: torch.Tensor | None,
        source_valid_mask: torch.Tensor | None = None,
    ) -> torch.Tensor | None:
        if source_token_ids is None:
            return None
        if source_token_ids.ndim != 2:
            raise ValueError(
                f"source_token_ids must have shape (batch, length), got {tuple(source_token_ids.shape)}"
            )
        source_ids = source_token_ids.long().clamp(0, self.vocab_size - 1)
        if source_valid_mask is None:
            valid = source_ids.ne(SMILES_PAD_TOKEN_ID)
        else:
            valid = source_valid_mask.to(device=source_ids.device).bool()
        return (
            valid
            & source_ids.ne(SMILES_PAD_TOKEN_ID)
            & source_ids.ne(SMILES_BOS_TOKEN_ID)
            & source_ids.ne(SMILES_EOS_TOKEN_ID)
            & source_ids.ne(SMILES_UNK_TOKEN_ID)
        )

    def apply_source_copy_bias(
        self,
        logits: torch.Tensor,
        source_token_ids: torch.Tensor | None,
        source_valid_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if self.source_copy_mode == "none":
            return logits
        if self.source_copy_logit_bias == 0.0 or source_token_ids is None:
            return logits
        copy_mask = self.source_copy_mask(source_token_ids, source_valid_mask)
        if copy_mask is None:
            return logits
        bias = copy_mask.to(device=logits.device, dtype=logits.dtype) * float(self.source_copy_logit_bias)
        if logits.ndim == 3:
            return logits + bias.unsqueeze(1)
        if logits.ndim == 2:
            return logits + bias
        raise ValueError(
            f"SMILES logits must have shape (batch, vocab) or (batch, length, vocab), got {tuple(logits.shape)}"
        )

    def apply_source_copy_distribution(
        self,
        hidden: torch.Tensor,
        vocab_logits: torch.Tensor,
        decode_memory: dict[str, torch.Tensor],
    ) -> torch.Tensor:
        if self.source_copy_mode != "pointer_generator":
            self.last_source_copy_gate_mean = None
            self.last_source_copy_gate = None
            self.last_source_copy_gate_cap = None
            return self.apply_source_copy_bias(
                vocab_logits,
                decode_memory.get("source_token_ids"),
                decode_memory.get("source_valid_mask"),
            )
        source_token_ids = decode_memory.get("source_token_ids")
        source_memory = decode_memory.get("source_memory")
        source_valid_mask = decode_memory.get("source_valid_mask")
        if source_token_ids is None or source_memory is None:
            self.last_source_copy_gate_mean = None
            self.last_source_copy_gate = None
            self.last_source_copy_gate_cap = None
            return self.apply_source_copy_bias(vocab_logits, source_token_ids, source_valid_mask)
        source_ids = source_token_ids.to(device=hidden.device).long().clamp(0, self.vocab_size - 1)
        source_memory = source_memory.to(device=hidden.device, dtype=hidden.dtype)
        copy_valid = self.source_copy_position_mask(source_ids, source_valid_mask)
        if copy_valid is None:
            return self.apply_source_copy_bias(vocab_logits, source_ids, source_valid_mask)
        copy_valid = copy_valid.to(device=hidden.device).bool()
        if copy_valid.ndim != 2 or source_memory.shape[:2] != copy_valid.shape:
            raise ValueError(
                "source copy memory/mask shape mismatch: "
                f"memory={tuple(source_memory.shape)} mask={tuple(copy_valid.shape)}"
            )

        generator_logits = self.apply_source_copy_bias(vocab_logits, source_ids, copy_valid)
        generator_probs = F.softmax(generator_logits.float(), dim=-1).to(dtype=hidden.dtype)
        query = self.copy_query(hidden)
        key = self.copy_key(source_memory)
        scores = torch.einsum("btd,bsd->bts", query, key) / math.sqrt(max(1, int(query.shape[-1])))
        scores = scores.masked_fill(~copy_valid.unsqueeze(1), -1.0e9)
        copy_pos_probs = F.softmax(scores.float(), dim=-1).to(dtype=hidden.dtype)
        copy_pos_probs = copy_pos_probs * copy_valid.unsqueeze(1).to(dtype=hidden.dtype)
        copy_pos_probs = copy_pos_probs / copy_pos_probs.sum(dim=-1, keepdim=True).clamp_min(1.0e-9)
        copy_vocab_probs = generator_probs.new_zeros(generator_probs.shape)
        scatter_ids = source_ids.unsqueeze(1).expand(-1, int(hidden.shape[1]), -1)
        copy_vocab_probs.scatter_add_(dim=-1, index=scatter_ids, src=copy_pos_probs)
        copy_context = torch.bmm(copy_pos_probs, source_memory)
        copy_gate = torch.sigmoid(self.copy_gate(torch.cat([hidden, copy_context], dim=-1)))
        gate_cap = self.source_copy_gate_cap(device=hidden.device, dtype=hidden.dtype)
        copy_gate = copy_gate * gate_cap
        has_copy = copy_valid.any(dim=1).to(device=hidden.device, dtype=hidden.dtype).view(-1, 1, 1)
        copy_gate = copy_gate * has_copy
        self.last_source_copy_gate = copy_gate
        self.last_source_copy_gate_mean = copy_gate.detach().float().mean()
        self.last_source_copy_gate_cap = gate_cap.detach().float()
        final_probs = (1.0 - copy_gate) * generator_probs + copy_gate * copy_vocab_probs
        return final_probs.clamp_min(1.0e-12).log()

    def prepare_decode_memory(
        self,
        atom_memory: torch.Tensor,
        atom_mask: torch.Tensor,
        pair_memory: torch.Tensor | None = None,
        source_token_ids: torch.Tensor | None = None,
        source_valid_mask: torch.Tensor | None = None,
        source_token_atom_mask: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        mask = atom_mask.to(device=atom_memory.device).bool()
        atom_unmask_fraction = self.atom_memory_unmask_fraction()
        atom_memory_mask = mask if atom_unmask_fraction > 0.0 else torch.zeros_like(mask)
        memory = atom_memory * (float(self.atom_memory_scale) * atom_unmask_fraction)
        if pair_memory is not None:
            pair = pair_memory.to(device=atom_memory.device, dtype=atom_memory.dtype)
            partner_mask = mask.to(dtype=pair.dtype).unsqueeze(1).unsqueeze(-1)
            denom = partner_mask.sum(dim=2).clamp_min(1.0)
            pair_summary = (pair * partner_mask).sum(dim=2) / denom
            memory = memory + self.pair_to_atom_memory(pair_summary) * (
                float(self.pair_memory_scale) * atom_unmask_fraction
            )
        if self.memory_mode in {"source_only", "hybrid", "concat", "source_primary"}:
            if source_token_ids is None:
                raise RuntimeError(
                    f"Product SMILES memory_mode={self.memory_mode!r} requires source_token_ids"
                )
            source_ids = source_token_ids.to(device=atom_memory.device).long()
            source_mask_in = None if source_valid_mask is None else source_valid_mask.to(device=atom_memory.device)
            source_feature, source_has_aligned_atom = self.source_token_atom_feature(
                atom_memory,
                atom_mask,
                pair_memory,
                source_token_atom_mask,
            )
            source_pair_attn_bias, source_has_aligned_pair = self.source_token_pair_attn_bias(
                pair_memory,
                atom_mask,
                source_token_atom_mask,
            )
            source_memory, source_mask = self.encode_source(
                source_ids,
                source_mask_in,
                source_feature,
                source_has_aligned_atom,
                source_pair_attn_bias,
            )
            source_memory = source_memory + self.source_memory_type.to(dtype=source_memory.dtype).view(1, 1, -1)
            source_stats: dict[str, torch.Tensor] = {}
            if source_has_aligned_atom is not None:
                source_stats["source_has_aligned_atom"] = source_has_aligned_atom.to(device=source_mask.device)
                gate_value = self.source_graph_gate_value(
                    device=source_memory.device,
                    dtype=source_memory.dtype,
                )
                source_stats["source_graph_gate"] = gate_value.view(1).expand(int(source_memory.shape[0]))
            if source_has_aligned_pair is not None:
                source_stats["source_has_aligned_pair"] = source_has_aligned_pair.to(device=source_mask.device)
                pair_gate = self.source_pair_bias_gate_value(
                    device=source_memory.device,
                    dtype=source_memory.dtype,
                )
                source_stats["source_pair_bias_gate"] = pair_gate.view(1).expand(int(source_memory.shape[0]))
            if self.memory_mode in {"source_only", "source_primary"}:
                out = {
                    "memory": source_memory,
                    "memory_key_padding_mask": ~source_mask,
                    "source_memory": source_memory,
                    "source_token_ids": source_ids,
                    "source_valid_mask": source_mask,
                }
                out.update(source_stats)
                return out
            memory = memory + self.atom_memory_type.to(dtype=memory.dtype).view(1, 1, -1)
            memory = torch.cat([memory, source_memory.to(dtype=memory.dtype)], dim=1)
            mask = torch.cat([atom_memory_mask, source_mask.to(device=mask.device)], dim=1)
            out = {
                "memory": memory,
                "memory_key_padding_mask": ~mask,
                "source_memory": source_memory,
                "source_token_ids": source_ids,
                "source_valid_mask": source_mask,
            }
            out.update(source_stats)
            return out
        return {
            "memory": memory,
            "memory_key_padding_mask": ~mask,
        }

    def hidden_from_memory(
        self,
        decode_memory: dict[str, torch.Tensor],
        token_ids: torch.Tensor,
    ) -> torch.Tensor:
        if token_ids.ndim != 2:
            raise ValueError(f"token_ids must have shape (batch, length), got {tuple(token_ids.shape)}")
        if int(token_ids.shape[1]) > self.max_len:
            raise RuntimeError(f"SMILES sequence length {int(token_ids.shape[1])} exceeds max_len={self.max_len}")
        batch_size, seq_len = token_ids.shape
        pos = torch.arange(seq_len, device=token_ids.device).unsqueeze(0).expand(batch_size, seq_len)
        x = self.token_emb(token_ids.clamp(0, self.vocab_size - 1)) + self.pos_emb(pos)
        causal_mask = torch.triu(
            torch.ones((seq_len, seq_len), device=token_ids.device, dtype=torch.bool),
            diagonal=1,
        )
        for layer in self.layers:
            x = layer(
                x,
                decode_memory["memory"],
                causal_mask=causal_mask,
                memory_key_padding_mask=decode_memory["memory_key_padding_mask"],
            )
        return self.out_norm(x)

    def forward_from_memory(
        self,
        decode_memory: dict[str, torch.Tensor],
        token_ids: torch.Tensor,
    ) -> torch.Tensor:
        hidden = self.hidden_from_memory(decode_memory, token_ids)
        logits = self.out_proj(hidden)
        return self.apply_source_copy_distribution(hidden, logits, decode_memory)

    def forward(
        self,
        atom_memory: torch.Tensor,
        atom_mask: torch.Tensor,
        token_ids: torch.Tensor,
        pair_memory: torch.Tensor | None = None,
        source_token_ids: torch.Tensor | None = None,
        source_valid_mask: torch.Tensor | None = None,
        source_token_atom_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if token_ids.ndim != 2:
            raise ValueError(f"token_ids must have shape (batch, length), got {tuple(token_ids.shape)}")
        if int(token_ids.shape[1]) > self.max_len:
            raise RuntimeError(f"SMILES teacher length {int(token_ids.shape[1])} exceeds max_len={self.max_len}")
        decode_memory = self.prepare_decode_memory(
            atom_memory,
            atom_mask,
            pair_memory,
            source_token_ids=source_token_ids,
            source_valid_mask=source_valid_mask,
            source_token_atom_mask=source_token_atom_mask,
        )
        return self.forward_from_memory(decode_memory, token_ids)

    def next_logits_from_memory(self, decode_memory: dict[str, torch.Tensor], prefix_token_ids: torch.Tensor) -> torch.Tensor:
        if prefix_token_ids.ndim != 2:
            raise ValueError(
                f"prefix_token_ids must have shape (batch, length), got {tuple(prefix_token_ids.shape)}"
            )
        if int(prefix_token_ids.shape[1]) > self.max_len:
            raise RuntimeError(f"SMILES prefix length {int(prefix_token_ids.shape[1])} exceeds max_len={self.max_len}")
        hidden = self.hidden_from_memory(decode_memory, prefix_token_ids)[:, -1:]
        logits = self.out_proj(hidden)
        return self.apply_source_copy_distribution(hidden, logits, decode_memory)[:, -1]

    def _repeat_decode_memory_for_candidates(
        self,
        decode_memory: dict[str, torch.Tensor],
        repeats: int,
    ) -> dict[str, torch.Tensor]:
        out: dict[str, torch.Tensor] = {}
        batch = int(decode_memory["memory"].shape[0])
        for key, value in decode_memory.items():
            if not isinstance(value, torch.Tensor):
                continue
            if value.ndim > 0 and int(value.shape[0]) == batch:
                out[key] = value.repeat_interleave(int(repeats), dim=0)
            else:
                out[key] = value
        return out

    def candidate_scores_from_memory(
        self,
        decode_memory: dict[str, torch.Tensor],
        candidate_token_ids: torch.Tensor,
        candidate_valid_mask: torch.Tensor | None = None,
        *,
        detach_hidden: bool = False,
    ) -> torch.Tensor:
        if self.candidate_scorer is None:
            raise RuntimeError("Product SMILES candidate scorer is disabled")
        if candidate_token_ids.ndim == 2:
            squeeze = True
            candidate_token_ids = candidate_token_ids.unsqueeze(1)
            if candidate_valid_mask is not None:
                candidate_valid_mask = candidate_valid_mask.unsqueeze(1)
        elif candidate_token_ids.ndim == 3:
            squeeze = False
        else:
            raise ValueError(
                "candidate_token_ids must have shape (batch, candidates, length) "
                f"or (batch, length), got {tuple(candidate_token_ids.shape)}"
            )
        batch, num_candidates, seq_len = candidate_token_ids.shape
        if int(seq_len) > self.max_len:
            raise RuntimeError(f"SMILES candidate length {int(seq_len)} exceeds max_len={self.max_len}")
        flat_ids = candidate_token_ids.reshape(batch * num_candidates, seq_len).long()
        if candidate_valid_mask is None:
            flat_valid = flat_ids.ne(SMILES_PAD_TOKEN_ID)
        else:
            flat_valid = candidate_valid_mask.reshape(batch * num_candidates, seq_len).to(device=flat_ids.device).bool()
        repeated_memory = self._repeat_decode_memory_for_candidates(decode_memory, int(num_candidates))
        hidden = self.hidden_from_memory(repeated_memory, flat_ids.clamp(0, self.vocab_size - 1))
        if detach_hidden:
            hidden = hidden.detach()
        pool_mask = (
            flat_valid
            & flat_ids.ne(SMILES_PAD_TOKEN_ID)
            & flat_ids.ne(SMILES_BOS_TOKEN_ID)
            & flat_ids.ne(SMILES_UNK_TOKEN_ID)
        )
        pool_f = pool_mask.to(dtype=hidden.dtype)
        denom = pool_f.sum(dim=1, keepdim=True).clamp_min(1.0)
        candidate_mean = (hidden * pool_f.unsqueeze(-1)).sum(dim=1) / denom
        positions = torch.arange(int(seq_len), device=hidden.device).view(1, -1).expand_as(pool_mask)
        last_index = positions.masked_fill(~pool_mask, 0).max(dim=1).values
        candidate_last = hidden[torch.arange(hidden.shape[0], device=hidden.device), last_index]

        memory = repeated_memory["memory"].to(device=hidden.device, dtype=hidden.dtype)
        memory_mask = ~repeated_memory["memory_key_padding_mask"].to(device=hidden.device).bool()
        memory_f = memory_mask.to(dtype=hidden.dtype)
        memory_mean = (memory * memory_f.unsqueeze(-1)).sum(dim=1) / memory_f.sum(dim=1, keepdim=True).clamp_min(1.0)
        source_memory = repeated_memory.get("source_memory")
        source_valid = repeated_memory.get("source_valid_mask")
        if isinstance(source_memory, torch.Tensor) and isinstance(source_valid, torch.Tensor):
            source = source_memory.to(device=hidden.device, dtype=hidden.dtype)
            source_mask = source_valid.to(device=hidden.device).bool()
            source_f = source_mask.to(dtype=hidden.dtype)
            source_mean = (source * source_f.unsqueeze(-1)).sum(dim=1) / source_f.sum(dim=1, keepdim=True).clamp_min(1.0)
        else:
            source_mean = torch.zeros_like(memory_mean)
        scalar = torch.stack(
            [
                denom.squeeze(1) / float(max(1, self.max_len)),
                pool_mask.any(dim=1).to(dtype=hidden.dtype),
                pool_mask.eq(False).all(dim=1).to(dtype=hidden.dtype),
                flat_ids.eq(SMILES_EOS_TOKEN_ID).any(dim=1).to(dtype=hidden.dtype),
            ],
            dim=1,
        )
        features = torch.cat([candidate_mean, candidate_last, memory_mean, source_mean, scalar], dim=-1)
        scores = self.candidate_scorer(features).squeeze(-1)
        scores = scores.reshape(batch, num_candidates)
        return scores[:, 0] if squeeze else scores

"""Cross-tokenizer exact entity final-token locator (fast offset_mapping + decode fallback)."""

from __future__ import annotations

import re
from typing import List, Tuple

import torch


def _find_char_spans(text: str, entity: str) -> List[Tuple[int, int]]:
    """Find all word-boundary spans of `entity` in `text`, falling back to substring."""
    if not entity:
        return []
    pattern = r"(?<!\w)" + re.escape(entity) + r"(?!\w)"
    spans = [(m.start(), m.end()) for m in re.finditer(pattern, text)]
    if not spans:
        spans = [(m.start(), m.end()) for m in re.finditer(pattern, text, flags=re.IGNORECASE)]
    if spans:
        return spans

    idx = text.find(entity)
    if idx == -1:
        idx = text.lower().find(entity.lower())
    return [(idx, idx + len(entity))] if idx != -1 else []


def find_all_entity_final_token_pos(
    tokenizer,
    text: str,
    input_ids: torch.Tensor,
    entity: str,
) -> List[int]:
    """Locate the final subword token position `p` for every occurrence of `entity`."""
    seq_len = int(input_ids.shape[0])
    if seq_len == 0:
        return [0]

    char_spans = _find_char_spans(text, entity)
    if char_spans and getattr(tokenizer, "is_fast", False):
        try:
            enc = tokenizer(text, return_offsets_mapping=True, add_special_tokens=True)
            offsets = enc.get("offset_mapping")
            enc_ids = enc.get("input_ids")
            if offsets and enc_ids and len(offsets) == seq_len:
                positions: List[int] = []
                for ent_start, ent_end in char_spans:
                    last_match = -1
                    for idx, (s, e) in enumerate(offsets):
                        if e <= s:
                            continue
                        if s < ent_end and e > ent_start:
                            last_match = idx
                    if last_match != -1 and last_match not in positions:
                        positions.append(last_match)
                if positions:
                    return positions
        except Exception:
            pass

    # Progressive decode fallback (slow/custom tokenizers)
    tokens = [tokenizer.decode([tid]) for tid in input_ids.tolist()]
    full_text = ""
    tok_spans: List[Tuple[int, int, int]] = []
    for i, piece in enumerate(tokens):
        start = len(full_text)
        full_text += piece
        tok_spans.append((start, len(full_text), i))

    fallback_spans = _find_char_spans(full_text, entity)
    if not fallback_spans:
        return [seq_len - 1]

    positions = []
    for _, target_end in fallback_spans:
        for _, end, i in tok_spans:
            if end >= target_end:
                if i not in positions:
                    positions.append(i)
                break
    return positions or [seq_len - 1]


def find_entity_final_token_pos(
    tokenizer,
    text: str,
    input_ids: torch.Tensor,
    entity: str,
) -> int:
    """Locate the exact final subword token position `p` of `entity` in `input_ids`."""
    return find_all_entity_final_token_pos(tokenizer, text, input_ids, entity)[0]

"""Cross-tokenizer exact entity final-token locator (fast offset_mapping + decode fallback)."""

from __future__ import annotations

from typing import List, Tuple

import torch


def _find_char_span(text: str, entity: str) -> Tuple[int, int] | None:
    idx = text.find(entity)
    if idx == -1:
        idx = text.lower().find(entity.lower())
    if idx == -1:
        return None
    return idx, idx + len(entity)


def find_entity_final_token_pos(
    tokenizer,
    text: str,
    input_ids: torch.Tensor,
    entity: str,
) -> int:
    """Locate the exact final subword token position `p` of `entity` in `input_ids`.

    Uses HuggingFace fast-tokenizer ``return_offsets_mapping=True`` when supported
    for exact alignment across BPE (Qwen/Llama-3/GPT-2), SentencePiece (Mistral/Gemma),
    and WordPiece, falling back cleanly to progressive token decoding otherwise.
    """
    seq_len = int(input_ids.shape[0])
    if seq_len == 0:
        return 0

    span = _find_char_span(text, entity)
    if span is not None and getattr(tokenizer, "is_fast", False):
        try:
            enc = tokenizer(text, return_offsets_mapping=True, add_special_tokens=True)
            offsets = enc.get("offset_mapping")
            enc_ids = enc.get("input_ids")
            if offsets and enc_ids and len(offsets) == seq_len:
                ent_start, ent_end = span
                last_match = -1
                for idx, (s, e) in enumerate(offsets):
                    if e <= s:
                        continue
                    if s < ent_end and e > ent_start:
                        last_match = idx
                if last_match != -1:
                    return last_match
        except Exception:
            pass

    # Progressive decode fallback (works with slow/custom tokenizers)
    tokens = [tokenizer.decode([tid]) for tid in input_ids.tolist()]
    full_text = ""
    spans: List[Tuple[int, int, int]] = []
    for i, piece in enumerate(tokens):
        start = len(full_text)
        full_text += piece
        spans.append((start, len(full_text), i))

    fallback_span = _find_char_span(full_text, entity)
    if fallback_span is None:
        return seq_len - 1

    _, target_end = fallback_span
    for _, end, i in spans:
        if end >= target_end:
            return i
    return seq_len - 1

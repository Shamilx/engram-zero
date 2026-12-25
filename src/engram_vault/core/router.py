"""Closed-schema RBAC router with multi-entity span matching and Layer-L//3 residual-delta disambiguation."""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Callable, Dict, List, Optional, Tuple

import torch
import torch.nn.functional as F

from engram_vault.core.hash_table import MultiHeadHashTable


@dataclass
class RouteResult:
    vault_id: str
    entity: str
    relation: str
    key: str
    confidence: float
    method: str
    matched_text: Optional[str] = None


# Multilingual relation synonym families for open-world lexical + semantic routing
_RELATION_SYNONYMS: Dict[str, Tuple[str, ...]] = {
    "ceo": ("chief", "executive", "director", "head", "leader", "boss", "founder", "rehber", "rəhbər", "rəhbəri", "direktor", "direktoru"),
    "budget": ("cost", "spending", "limit", "funding", "allocation", "cap", "budce", "büdcə", "büdcəsi", "xərc"),
    "country": ("nation", "homeland", "state", "nationality", "olke", "ölkə", "ölkəsi"),
    "capital": ("paytaxt", "paytaxtı"),
    "deadline": ("due", "target", "date", "eta", "schedule", "tarix", "son"),
    "language": ("tongue", "speak", "spoken", "dil", "dili"),
    "location": ("hq", "headquarters", "office", "address", "city", "unvan", "ünvan", "yer"),
    "owner": ("lead", "manager", "maintainer", "responsible", "mesul", "məsul", "sahib"),
    "status": ("state", "phase", "progress", "vəziyyət", "veziyyet"),
    "price": ("fee", "rate", "cost", "qiymət", "qiymet"),
}


class VaultRouter:
    """Matches prompts strictly against authorized vaults (zero cross-RBAC visibility)."""

    _WORD_RE = re.compile(r"\w+")

    def __init__(self) -> None:
        # Cache: id(table) -> (entity_version, first_word_index, fallback_terms)
        # Entry tuple: (term_lower, canonical_entity, prefix_len_before_tok, is_alias)
        self._index_cache: Dict[
            int,
            Tuple[
                int,
                Dict[str, List[Tuple[str, str, int, bool]]],
                List[Tuple[str, str, bool]],
            ],
        ] = {}

    def _get_entity_index(
        self, table: MultiHeadHashTable
    ) -> Tuple[Dict[str, List[Tuple[str, str, int, bool]]], List[Tuple[str, str, bool]]]:
        tid = id(table)
        ver = getattr(table, "entity_version", -1)
        cached = self._index_cache.get(tid)
        if cached is not None and cached[0] == ver:
            return cached[1], cached[2]

        first_tok_map: Dict[str, List[Tuple[str, str, int, bool]]] = {}
        fallback: List[Tuple[str, str, bool]] = []

        def _register_term(term: str, canonical_entity: str, is_alias: bool) -> None:
            if not term.strip():
                return
            term_lower = term.lower()
            m = self._WORD_RE.search(term_lower)
            if m is not None:
                first_tok_map.setdefault(m.group(0), []).append(
                    (term_lower, canonical_entity, m.start(), is_alias)
                )
            else:
                fallback.append((term_lower, canonical_entity, is_alias))

        for entity in table.entity_relations.keys():
            _register_term(entity, entity, False)
            for alias in getattr(table, "entity_aliases", {}).get(entity, ()):
                _register_term(alias, entity, True)

        for items in first_tok_map.values():
            items.sort(key=lambda x: (-len(x[0]), x[3]))
        self._index_cache[tid] = (ver, first_tok_map, fallback)
        return first_tok_map, fallback

    @staticmethod
    def _is_word_char(ch: str) -> bool:
        return ch.isalnum() or ch == "_"

    @staticmethod
    def _lexical_score(prompt: str, relation: str) -> float:
        p_toks = set(re.findall(r"\w+", prompt.lower()))
        rel_clean = relation.lower().replace("_", " ")
        r_toks = set(re.findall(r"\w+", rel_clean))
        if not r_toks:
            return 0.0
        direct = len(p_toks & r_toks) / len(r_toks)
        if direct >= 1.0:
            return 1.0
        # Check relation synonym families for open-world phrasing
        syn_hit = 0.0
        for rt in r_toks:
            syns = _RELATION_SYNONYMS.get(rt)
            if syns and any(s in p_toks for s in syns):
                syn_hit = max(syn_hit, 0.85)
        return max(direct, syn_hit)

    def _disambiguate_relation(
        self,
        prompt: str,
        vault_id: str,
        entity: str,
        table: MultiHeadHashTable,
        delta_fn: Optional[Callable[[str, str], torch.Tensor]] = None,
        matched_text: Optional[str] = None,
        is_alias: bool = False,
    ) -> Optional[RouteResult]:
        relations = sorted(table.entity_relations.get(entity, ()))
        if not relations:
            return None

        target_span = matched_text or entity
        prefix = "alias:" if is_alias else ""

        if len(relations) == 1:
            rel = relations[0]
            return RouteResult(
                vault_id=vault_id,
                entity=entity,
                relation=rel,
                key=table.make_key(entity, rel),
                confidence=1.0,
                method=f"{prefix}single_key",
                matched_text=target_span,
            )

        best_rel = relations[0]
        best_score = -1e9
        best_method = f"{prefix}lexical"

        if delta_fn is not None:
            q_delta = F.normalize(delta_fn(prompt, target_span).detach().float().cpu(), dim=0)
            scored_any = False
            for rel in relations:
                entry = table.entries.get(table.make_key(entity, rel))
                if entry is not None and entry.delta_sig is not None:
                    sig = F.normalize(torch.tensor(entry.delta_sig, dtype=torch.float32), dim=0)
                    lex = self._lexical_score(prompt, rel)
                    score = float(torch.dot(q_delta, sig)) + 0.20 * lex
                    scored_any = True
                    if score > best_score:
                        best_score = score
                        best_rel = rel
                        best_method = f"{prefix}residual_delta+lexical"
            if scored_any:
                return RouteResult(
                    vault_id=vault_id,
                    entity=entity,
                    relation=best_rel,
                    key=table.make_key(entity, best_rel),
                    confidence=round(max(0.0, min(1.0, best_score)), 4),
                    method=best_method,
                    matched_text=target_span,
                )

        for rel in relations:
            score = self._lexical_score(prompt, rel)
            if score > best_score:
                best_score = score
                best_rel = rel

        return RouteResult(
            vault_id=vault_id,
            entity=entity,
            relation=best_rel,
            key=table.make_key(entity, best_rel),
            confidence=round(best_score, 4),
            method=best_method,
            matched_text=target_span,
        )

    def _semantic_open_world_fallback(
        self,
        prompt: str,
        authorized_tables: Dict[str, MultiHeadHashTable],
        semantic_fn: Optional[Callable[[str], torch.Tensor]] = None,
        semantic_threshold: float = 0.78,
    ) -> Optional[RouteResult]:
        """Tier 2/3 Open-World fallback when no entity or alias appears verbatim in `prompt`.

        Anisotropy guard: Layer L//3 hidden states of Transformers share a common cone
        (~0.55-0.75 cosine even on unrelated prompts). To preserve 100% locality, a
        semantic fallback requires either a relation lexical/synonym hit (`lex > 0`)
        with `cos + 0.25 * lex >= semantic_threshold`, or an ultra-high raw cosine
        (`cos >= max(0.88, semantic_threshold)`).
        """
        q_sem: Optional[torch.Tensor] = None
        if semantic_fn is not None:
            has_any_sig = any(
                e.semantic_sig is not None
                for tbl in authorized_tables.values()
                for e in tbl.entries.values()
            )
            if has_any_sig:
                q_sem = F.normalize(semantic_fn(prompt).detach().float().cpu(), dim=0)

        best_res: Optional[RouteResult] = None
        best_score = -1e9
        lex_candidates: List[Tuple[float, str, str, str, str]] = []
        raw_cos_floor = max(0.88, semantic_threshold)

        for vault_id, table in authorized_tables.items():
            for key, entry in table.entries.items():
                lex = self._lexical_score(prompt, entry.relation)
                if lex >= 0.80:
                    lex_candidates.append((lex, vault_id, entry.entity, entry.relation, key))
                if q_sem is not None and entry.semantic_sig is not None:
                    sig = F.normalize(torch.tensor(entry.semantic_sig, dtype=torch.float32), dim=0)
                    if sig.shape == q_sem.shape:
                        cos = float(torch.dot(q_sem, sig))
                        if lex <= 0.0 and cos < raw_cos_floor:
                            continue
                        score = cos + 0.25 * lex
                        if score > best_score:
                            best_score = score
                            best_res = RouteResult(
                                vault_id=vault_id,
                                entity=entry.entity,
                                relation=entry.relation,
                                key=key,
                                confidence=round(max(0.0, min(1.0, score)), 4),
                                method="open_world_semantic",
                                matched_text=None,
                            )

        if best_res is not None and best_score >= semantic_threshold:
            return best_res

        # If no semantic signature was available (e.g. unit test or legacy vault),
        # allow unambiguous strong relation-synonym match (exactly 1 unique match).
        if q_sem is None and len(lex_candidates) == 1:
            lex, vault_id, entity, relation, key = lex_candidates[0]
            return RouteResult(
                vault_id=vault_id,
                entity=entity,
                relation=relation,
                key=key,
                confidence=round(lex, 4),
                method="open_world_relation_synonym",
                matched_text=None,
            )
        return None

    def route_all(
        self,
        prompt: str,
        authorized_tables: Dict[str, MultiHeadHashTable],
        delta_fn: Optional[Callable[[str, str], torch.Tensor]] = None,
        semantic_fn: Optional[Callable[[str], torch.Tensor]] = None,
        semantic_threshold: float = 0.78,
    ) -> List[RouteResult]:
        """Find all non-overlapping entity/alias matches in `prompt`, with open-world semantic fallback."""
        lower_prompt = prompt.lower()
        plen = len(lower_prompt)
        prompt_tokens = [(m.group(0), m.start()) for m in self._WORD_RE.finditer(lower_prompt)]
        raw_matches: List[Tuple[int, int, int, str, str, MultiHeadHashTable, str, bool]] = []

        for vault_id, table in authorized_tables.items():
            first_tok_map, fallback = self._get_entity_index(table)
            for tok, tok_start in prompt_tokens:
                candidates = first_tok_map.get(tok)
                if not candidates:
                    continue
                for term_lower, entity, prefix_len, is_alias in candidates:
                    start = tok_start - prefix_len
                    end = start + len(term_lower)
                    if start < 0 or end > plen:
                        continue
                    if lower_prompt[start:end] != term_lower:
                        continue
                    if start > 0 and self._is_word_char(lower_prompt[start - 1]):
                        continue
                    if end < plen and self._is_word_char(lower_prompt[end]):
                        continue
                    raw_matches.append(
                        (len(term_lower), start, end, vault_id, entity, table, prompt[start:end], is_alias)
                    )

            for term_lower, entity, is_alias in fallback:
                pattern = r"(?<!\w)" + re.escape(term_lower) + r"(?!\w)"
                for m in re.finditer(pattern, lower_prompt):
                    raw_matches.append(
                        (len(term_lower), m.start(), m.end(), vault_id, entity, table, prompt[m.start():m.end()], is_alias)
                    )

        if not raw_matches:
            fb = self._semantic_open_world_fallback(
                prompt=prompt,
                authorized_tables=authorized_tables,
                semantic_fn=semantic_fn,
                semantic_threshold=semantic_threshold,
            )
            return [fb] if fb is not None else []

        # Longest match wins on overlapping spans (canonical entity beats equal-length alias)
        raw_matches.sort(key=lambda x: (-x[0], x[7], x[1]))
        occupied: List[Tuple[int, int]] = []
        selected: List[Tuple[int, str, str, MultiHeadHashTable, str, bool]] = []
        seen_entities: set[Tuple[str, str]] = set()

        for _, start, end, vault_id, entity, table, matched_text, is_alias in raw_matches:
            if any(not (end <= s or start >= e) for s, e in occupied):
                continue
            occupied.append((start, end))
            if (vault_id, entity) not in seen_entities:
                seen_entities.add((vault_id, entity))
                selected.append((start, vault_id, entity, table, matched_text, is_alias))

        selected.sort(key=lambda x: x[0])
        results: List[RouteResult] = []
        for _, vault_id, entity, table, matched_text, is_alias in selected:
            res = self._disambiguate_relation(
                prompt,
                vault_id,
                entity,
                table,
                delta_fn=delta_fn,
                matched_text=matched_text,
                is_alias=is_alias,
            )
            if res is not None:
                results.append(res)
        return results

    def route(
        self,
        prompt: str,
        authorized_tables: Dict[str, MultiHeadHashTable],
        delta_fn: Optional[Callable[[str, str], torch.Tensor]] = None,
        semantic_fn: Optional[Callable[[str], torch.Tensor]] = None,
        semantic_threshold: float = 0.78,
    ) -> Optional[RouteResult]:
        results = self.route_all(
            prompt,
            authorized_tables,
            delta_fn=delta_fn,
            semantic_fn=semantic_fn,
            semantic_threshold=semantic_threshold,
        )
        return results[0] if results else None

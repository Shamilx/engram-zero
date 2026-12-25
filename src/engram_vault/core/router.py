"""Closed-schema RBAC router with multi-entity span matching, private-to-private multi-hop graph resolution, and open-world semantic routing."""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Callable, Dict, List, Optional, Set, Tuple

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
    inject_mode: str = "residual"          # "residual" | "target_shift"
    inject_span: Optional[str] = None      # exact token span to inject at (overrides matched_text when set)
    hop_chain: Optional[List[str]] = None  # private multi-hop chain e.g. ["ProjectValkyrie::lead", "ElenaRostova::office"]


# Multilingual relation synonym families for open-world lexical + semantic + multi-hop routing
_RELATION_SYNONYMS: Dict[str, Tuple[str, ...]] = {
    "ceo": ("chief", "executive", "director", "head", "leader", "boss", "founder", "rehber", "rəhbər", "rəhbəri", "direktor", "direktoru"),
    "lead": ("leader", "owner", "head", "manager", "director", "chief", "ceo", "boss", "responsible", "maintainer"),
    "office": ("city", "location", "hq", "headquarters", "work", "works", "working", "based", "branch", "address", "located"),
    "budget": ("cost", "spending", "limit", "funding", "allocation", "cap", "budce", "büdcə", "büdcəsi", "xərc"),
    "country": ("nation", "homeland", "state", "nationality", "olke", "ölkə", "ölkəsi"),
    "capital": ("paytaxt", "paytaxtı"),
    "deadline": ("due", "target", "date", "eta", "schedule", "tarix", "son"),
    "language": ("tongue", "speak", "spoken", "dil", "dili"),
    "location": ("hq", "headquarters", "office", "address", "city", "work", "works", "working", "unvan", "ünvan", "yer"),
    "owner": ("lead", "leader", "manager", "maintainer", "responsible", "mesul", "məsul", "sahib"),
    "status": ("state", "phase", "progress", "vəziyyət", "veziyyet"),
    "price": ("fee", "rate", "cost", "qiymət", "qiymet"),
    "revenue": ("sales", "income", "earnings", "turnover"),
    "role": ("title", "position", "job"),
}

# Capitalized contractions & relation/common acronyms that are NOT unknown proper-noun entities
_SAFE_CAPITALIZED_WORDS: Set[str] = {
    "what", "who", "where", "when", "why", "how", "which", "whose", "whom",
    "is", "are", "was", "were", "do", "does", "did", "can", "could", "will", "would", "should",
    "the", "a", "an", "this", "that", "these", "those", "it", "he", "she", "they", "we", "i", "our", "my", "your",
    "there", "here", "let", "please", "tell", "give", "show", "list", "answer", "explain", "describe", "compare",
    "q", "a", "ceo", "cfo", "cto", "coo", "cio", "cmo", "vp", "svp", "evp", "hq", "hr", "it", "id", "ip", "api", "url",
    "usd", "eur", "gbp", "chf", "q1", "q2", "q3", "q4", "fy", "ok", "yes", "no",
    # Common chat-template markers / system prompt words
    "system", "user", "assistant", "concisely", "fact",
}

_POSSESSIVE_ENTITY_RE = re.compile(r"\b([A-Z][A-Za-z0-9_-]{1,})(?:'s|’s)\b")
_PREP_ENTITY_RE = re.compile(
    r"\b(?:of|for|at|by|about|in|from)\s+([A-Z][A-Za-z0-9_-]{1,})\b"
)
_CAMEL_OR_CODE_RE = re.compile(r"\b(?:[A-Z][a-z]+[A-Z][A-Za-z0-9]*|[A-Z][A-Za-z0-9]*-[A-Za-z0-9]+|[A-Z][a-z]+\d+)\b")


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

    @staticmethod
    def _find_relation_span(prompt: str, relation: str) -> Optional[str]:
        """Locate the exact matched relation or synonym token substring in `prompt`."""
        rel_clean = relation.lower().replace("_", " ")
        r_toks = re.findall(r"\w+", rel_clean)
        if not r_toks:
            return None

        # Prefer direct relation words first (last occurrence in case of chat system prompt)
        for rt in reversed(r_toks):
            matches = list(re.finditer(r"(?<!\w)" + re.escape(rt) + r"(?!\w)", prompt, flags=re.IGNORECASE))
            if matches:
                return matches[-1].group(0)

        # Next check relation synonym families (prefer noun-like synonyms in order)
        for rt in r_toks:
            for syn in _RELATION_SYNONYMS.get(rt, ()):
                matches = list(re.finditer(r"(?<!\w)" + re.escape(syn) + r"(?!\w)", prompt, flags=re.IGNORECASE))
                if matches:
                    return matches[-1].group(0)
        return None

    @staticmethod
    def _strip_chat_boilerplate(prompt: str) -> str:
        """Extract the user turn when `prompt` is chat-template formatted, for clean entity detection."""
        # Qwen/ChatML style: <|im_start|>user\n...<|im_end|>
        m = re.findall(r"<\|im_start\|>user\s*(.*?)<\|im_end\|>", prompt, flags=re.DOTALL)
        if m:
            return m[-1].strip()
        # Llama-3 style: <|start_header_id|>user<|end_header_id|>\n...<|eot_id|>
        m2 = re.findall(r"<\|start_header_id\|>user<\|end_header_id\|>\s*(.*?)<\|eot_id\|>", prompt, flags=re.DOTALL)
        if m2:
            return m2[-1].strip()
        return prompt

    @classmethod
    def _has_explicit_unknown_entity(cls, prompt: str, known_relations: Set[str]) -> bool:
        """Return True if `prompt` explicitly names a proper-noun entity not present in authorized vaults.

        Prevents cross-entity bleed after physical deletion (e.g., querying deleted "Zorvax"
        must NEVER fall back to "HeliosTarget") and preserves 100% locality on world facts
        (e.g., "What is the capital of Germany?").
        """
        text = cls._strip_chat_boilerplate(prompt).strip()
        if not text:
            return False

        safe = _SAFE_CAPITALIZED_WORDS | {r.lower() for r in known_relations}
        for syns in _RELATION_SYNONYMS.values():
            safe.update(syns)

        # 1. Possessive proper noun anywhere: "Zorvax's ...", "Apple's ..."
        for m in _POSSESSIVE_ENTITY_RE.finditer(text):
            tok = m.group(1)
            if tok.lower() not in safe:
                return True

        # 2. Proper noun after preposition: "of Zorvax", "of Germany", "at Globex"
        for m in _PREP_ENTITY_RE.finditer(text):
            tok = m.group(1)
            if tok.lower() not in safe:
                return True

        # 3. CamelCase / hyphenated code name / alphanumeric ID: "HeliosTarget", "Z-Corp", "ScaleNode0001"
        for m in _CAMEL_OR_CODE_RE.finditer(text):
            tok = m.group(0)
            if tok.lower() not in safe:
                return True

        # 4. Mid-sentence capitalized proper noun (after sentence start, not after .?!\n)
        for m in re.finditer(r"\b([A-Z][A-Za-z0-9_-]{1,})\b", text):
            if m.start() == 0:
                continue
            prefix = text[: m.start()].rstrip()
            if not prefix or prefix[-1] in ".?!:\n":
                continue
            tok = m.group(1)
            if tok.lower() not in safe:
                return True

        return False

    def _build_authorized_entity_map(
        self, authorized_tables: Dict[str, MultiHeadHashTable]
    ) -> Dict[str, List[Tuple[str, str, MultiHeadHashTable]]]:
        """Build O(1) lowercase entity/alias -> [(vault_id, canonical_entity, table)] strictly inside authorized vaults."""
        ent_map: Dict[str, List[Tuple[str, str, MultiHeadHashTable]]] = {}
        for vid, tbl in authorized_tables.items():
            for ent in tbl.entity_relations.keys():
                ent_map.setdefault(ent.lower(), []).append((vid, ent, tbl))
                for al in getattr(tbl, "entity_aliases", {}).get(ent, ()):
                    ent_map.setdefault(al.lower(), []).append((vid, ent, tbl))
        return ent_map

    def _resolve_private_chain(
        self,
        prompt: str,
        start_vault_id: str,
        start_entity: str,
        start_table: MultiHeadHashTable,
        matched_text: str,
        authorized_tables: Dict[str, MultiHeadHashTable],
        max_hops: int = 3,
    ) -> Optional[RouteResult]:
        """O(1)-per-hop transitive resolver for private-to-private chains inside authorized vaults.

        Example:
          `ProjectValkyrie::lead = ElenaRostova` AND `ElenaRostova::office = Zurich`.
          Query: "Which city does the lead of ProjectValkyrie work in?"
          Resolves chain `["ProjectValkyrie::lead", "ElenaRostova::office"]` and returns
          a `target_shift` route pointing to `ElenaRostova::office` (Zurich) at zero extra
          prompt tokens while remaining 100% RBAC-isolated.
        """
        start_rels = sorted(start_table.entity_relations.get(start_entity, ()))
        if not start_rels:
            return None

        ent_map = self._build_authorized_entity_map(authorized_tables)
        # Quick O(1) check: does ANY outgoing value from start_entity exist as an authorized entity?
        has_edge = False
        for rel in start_rels:
            e = start_table.entries.get(start_table.make_key(start_entity, rel))
            if e is not None and e.value.strip().lower() in ent_map:
                has_edge = True
                break
        if not has_edge:
            return None

        best_candidate: Optional[Tuple[float, RouteResult]] = None
        direct_best_lex = max((self._lexical_score(prompt, r) for r in start_rels), default=0.0)

        def _dfs(
            cur_vid: str,
            cur_ent: str,
            cur_tbl: MultiHeadHashTable,
            chain_keys: List[str],
            hop_rels: List[str],
            visited: Set[Tuple[str, str]],
        ) -> None:
            nonlocal best_candidate
            if len(chain_keys) >= max_hops:
                return
            for rel in sorted(cur_tbl.entity_relations.get(cur_ent, ())):
                key = cur_tbl.make_key(cur_ent, rel)
                entry = cur_tbl.entries.get(key)
                if entry is None:
                    continue
                new_chain = chain_keys + [key]
                new_rels = hop_rels + [rel]

                # If depth >= 2, evaluate whether this terminal hop is what the prompt asks for
                if len(new_chain) >= 2:
                    lex_first = self._lexical_score(prompt, new_rels[0])
                    lex_last = self._lexical_score(prompt, rel)
                    # Prompt must ask for the terminal relation (lex_last >= 0.5) AND either mention
                    # the first hop relation or have an unambiguous single outgoing edge on start_entity.
                    first_ok = lex_first > 0.0 or len(start_rels) == 1
                    # Do NOT hijack if start_entity ITSELF already directly answers this exact relation
                    # unless the intermediate hop relation was explicitly named in the prompt!
                    already_direct = (rel in start_rels) and (lex_first == 0.0)
                    # If the same relation repeats in the chain (e.g. manager -> manager), require
                    # it (or its synonyms) to appear at least as many times in the prompt.
                    rel_repeats = sum(1 for r in new_rels if r == rel)
                    if rel_repeats > 1:
                        terms = set(re.findall(r"\w+", rel.lower().replace("_", " ")))
                        for t in list(terms):
                            terms.update(_RELATION_SYNONYMS.get(t, ()))
                        p_words = re.findall(r"\w+", prompt.lower())
                        occ = sum(1 for w in p_words if w in terms)
                        if occ < rel_repeats:
                            already_direct = True

                    if lex_last >= 0.5 and first_ok and not already_direct:
                        # Compute composite score favoring explicit bridge mentions + deeper matched hops
                        hop_lex_sum = sum(self._lexical_score(prompt, r) for r in new_rels)
                        score = hop_lex_sum + 0.15 * len(new_chain)
                        # Prefer injecting at the intermediate hop relation span (e.g. "lead"), else entity
                        hop_span = self._find_relation_span(prompt, new_rels[0]) or matched_text
                        res = RouteResult(
                            vault_id=cur_vid,
                            entity=cur_ent,
                            relation=rel,
                            key=key,
                            confidence=round(min(1.0, 0.5 + 0.25 * hop_lex_sum), 4),
                            method=f"private_multihop:{len(new_chain)}hop",
                            matched_text=matched_text,
                            inject_mode="target_shift",
                            inject_span=hop_span,
                            hop_chain=new_chain,
                        )
                        if best_candidate is None or score > best_candidate[0]:
                            best_candidate = (score, res)

                # Recurse if entry.value is itself a known authorized entity/alias
                val_lower = entry.value.strip().lower()
                for nxt_vid, nxt_ent, nxt_tbl in ent_map.get(val_lower, ()):
                    node = (nxt_vid, nxt_ent.lower())
                    if node not in visited:
                        _dfs(
                            nxt_vid,
                            nxt_ent,
                            nxt_tbl,
                            new_chain,
                            new_rels,
                            visited | {node},
                        )

        _dfs(
            start_vault_id,
            start_entity,
            start_table,
            [],
            [],
            {(start_vault_id, start_entity.lower())},
        )
        if best_candidate is None:
            return None
        # Extra guard: if start_entity had a direct 1.0 match AND zero intermediate bridge was mentioned, prefer direct
        if direct_best_lex >= 1.0 and best_candidate[1].hop_chain:
            first_rel = best_candidate[1].hop_chain[0].split("::", 1)[1]
            if self._lexical_score(prompt, first_rel) == 0.0:
                return None
        return best_candidate[1]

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
                key = table.make_key(entity, rel)
                sig_t = table.get_delta_sig(key)
                if sig_t is not None and sig_t.shape == q_delta.shape:
                    sig = F.normalize(sig_t, dim=0)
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

        Guards (100% locality + 0% post-delete cross-entity bleed):
        1. Explicit Unknown-Entity Guard: if `prompt` explicitly names an unknown/deleted
           proper-noun entity (e.g., "Zorvax's country's capital is" after deleting Zorvax,
           or "What is the capital of Germany?"), return None immediately.
        2. Anisotropy Guard: requires either a relation lexical/synonym hit (`lex > 0`) with
           `cos + 0.25 * lex >= semantic_threshold`, or an ultra-high raw cosine
           (`cos >= max(0.88, semantic_threshold)`).
        3. Ambiguity Margin Guard: when multiple different entities share the exact same
           matched relation with near-tied scores (`top1 - top2 < 0.04`), refuse to guess.
        """
        known_relations: Set[str] = {
            e.relation
            for tbl in authorized_tables.values()
            for e in tbl.entries.values()
        }
        if not known_relations:
            return None

        if self._has_explicit_unknown_entity(prompt, known_relations):
            return None

        q_sem: Optional[torch.Tensor] = None
        if semantic_fn is not None:
            has_any_sig = any(
                tbl.get_semantic_sig(k) is not None
                for tbl in authorized_tables.values()
                for k in tbl.entries.keys()
            )
            if has_any_sig:
                q_sem = F.normalize(semantic_fn(prompt).detach().float().cpu(), dim=0)

        scored: List[Tuple[float, RouteResult]] = []
        lex_candidates: List[Tuple[float, str, str, str, str]] = []
        raw_cos_floor = max(0.88, semantic_threshold)

        for vault_id, table in authorized_tables.items():
            for key, entry in table.entries.items():
                lex = self._lexical_score(prompt, entry.relation)
                if lex >= 0.80:
                    lex_candidates.append((lex, vault_id, entry.entity, entry.relation, key))
                if q_sem is not None:
                    sig_t = table.get_semantic_sig(key)
                    if sig_t is not None and sig_t.shape == q_sem.shape:
                        sig = F.normalize(sig_t, dim=0)
                        cos = float(torch.dot(q_sem, sig))
                        if lex <= 0.0 and cos < raw_cos_floor:
                            continue
                        score = cos + 0.25 * lex
                        rel_span = self._find_relation_span(prompt, entry.relation)
                        scored.append(
                            (
                                score,
                                RouteResult(
                                    vault_id=vault_id,
                                    entity=entry.entity,
                                    relation=entry.relation,
                                    key=key,
                                    confidence=round(max(0.0, min(1.0, score)), 4),
                                    method="open_world_semantic",
                                    matched_text=None,
                                    inject_mode="target_shift",
                                    inject_span=rel_span,
                                ),
                            )
                        )

        if scored:
            scored.sort(key=lambda x: x[0], reverse=True)
            top_score, top_res = scored[0]
            if top_score >= semantic_threshold:
                if len(scored) >= 2:
                    second_score, second_res = scored[1]
                    if (
                        second_res.relation == top_res.relation
                        and second_res.entity != top_res.entity
                        and (top_score - second_score) < 0.04
                    ):
                        return None
                return top_res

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
                inject_mode="target_shift",
                inject_span=self._find_relation_span(prompt, relation),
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
        """Find all non-overlapping entity/alias matches in `prompt`, with private multi-hop & open-world fallback."""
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
            # Check for private-to-private multi-hop chain inside authorized vaults first
            chain_res = self._resolve_private_chain(
                prompt=prompt,
                start_vault_id=vault_id,
                start_entity=entity,
                start_table=table,
                matched_text=matched_text,
                authorized_tables=authorized_tables,
            )
            if chain_res is not None:
                results.append(chain_res)
                continue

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

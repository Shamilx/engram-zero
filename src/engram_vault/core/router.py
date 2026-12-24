"""Closed-schema RBAC router with within-entity Layer-L//3 residual-delta disambiguation."""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Callable, Dict, List, Optional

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


class VaultRouter:
    """Matches prompts strictly against authorized vaults (zero cross-RBAC visibility)."""

    @staticmethod
    def _lexical_score(prompt: str, relation: str) -> float:
        p_toks = set(re.findall(r"[a-z0-9]+", prompt.lower()))
        r_toks = set(re.findall(r"[a-z0-9]+", relation.lower().replace("_", " ")))
        if not r_toks:
            return 0.0
        return len(p_toks & r_toks) / len(r_toks)

    def route(
        self,
        prompt: str,
        authorized_tables: Dict[str, MultiHeadHashTable],
        delta_fn: Optional[Callable[[str, str], torch.Tensor]] = None,
    ) -> Optional[RouteResult]:
        lower_prompt = prompt.lower()
        candidates: List[tuple[int, str, str, MultiHeadHashTable]] = []

        for vault_id, table in authorized_tables.items():
            for entity in table.entity_relations.keys():
                if not entity.strip():
                    continue
                pattern = r"(?<!\w)" + re.escape(entity.lower()) + r"(?!\w)"
                if re.search(pattern, lower_prompt):
                    candidates.append((len(entity), vault_id, entity, table))

        if not candidates:
            return None

        candidates.sort(key=lambda x: x[0], reverse=True)
        _, vault_id, entity, table = candidates[0]
        relations = sorted(table.entity_relations.get(entity, ()))
        if not relations:
            return None

        if len(relations) == 1:
            rel = relations[0]
            return RouteResult(
                vault_id=vault_id,
                entity=entity,
                relation=rel,
                key=table.make_key(entity, rel),
                confidence=1.0,
                method="single_key",
            )

        best_rel = relations[0]
        best_score = -1e9
        best_method = "lexical"

        if delta_fn is not None:
            q_delta = F.normalize(delta_fn(prompt, entity).detach().float().cpu(), dim=0)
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
                        best_method = "residual_delta+lexical"
            if scored_any:
                return RouteResult(
                    vault_id=vault_id,
                    entity=entity,
                    relation=best_rel,
                    key=table.make_key(entity, best_rel),
                    confidence=round(max(0.0, min(1.0, best_score)), 4),
                    method=best_method,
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
            method="lexical",
        )

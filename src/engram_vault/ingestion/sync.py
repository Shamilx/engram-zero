"""Idempotent bulk / CRM webhook vault state synchronizer."""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

from engram_vault.core.hash_table import MultiHeadHashTable
from engram_vault.core.writer import WriteMode


@dataclass
class FactInput:
    entity: str
    relation: str
    value: str


@dataclass
class SyncReport:
    vault_id: str
    added: List[str] = field(default_factory=list)
    updated: List[str] = field(default_factory=list)
    deleted: List[str] = field(default_factory=list)
    skipped: List[str] = field(default_factory=list)
    total_time_ms: float = 0.0
    delete_latencies_ms: List[float] = field(default_factory=list)

    def to_dict(self) -> Dict:
        return {
            "vault_id": self.vault_id,
            "added": self.added,
            "updated": self.updated,
            "deleted": self.deleted,
            "skipped": self.skipped,
            "counts": {
                "added": len(self.added),
                "updated": len(self.updated),
                "deleted": len(self.deleted),
                "skipped": len(self.skipped),
            },
            "total_time_ms": round(self.total_time_ms, 2),
            "delete_latencies_ms": [round(x, 5) for x in self.delete_latencies_ms],
        }


def sync_vault_state(
    engine,
    vault_id: str,
    desired_facts: List[FactInput],
    prune_missing: bool = False,
    mode: WriteMode | str = WriteMode.BALANCED,
    steps: Optional[int] = None,
    role: str = "admin",
    operator: str = "sync_job",
) -> SyncReport:
    """Idempotently reconcile `desired_facts` against the vault's current fact ledger."""
    t0 = time.perf_counter()
    vault = engine.vaults.get_or_create_for_write(vault_id=vault_id, role=role)
    report = SyncReport(vault_id=vault.vault_id)

    desired_map: Dict[str, FactInput] = {}
    for item in desired_facts:
        key = MultiHeadHashTable.make_key(item.entity, item.relation)
        desired_map[key] = FactInput(
            entity=item.entity.strip(),
            relation=item.relation.strip().lower(),
            value=item.value.strip(),
        )

    existing_entries = dict(vault.hash_table.entries)

    # 1. Collect new/changed facts for a single batched write + single disk flush
    to_write: List[Tuple[str, str, str]] = []
    for key, fact in desired_map.items():
        cur = existing_entries.get(key)
        if cur is not None and cur.value == fact.value:
            report.skipped.append(key)
            continue
        to_write.append((fact.entity, fact.relation, fact.value))
        if cur is None:
            report.added.append(key)
        else:
            report.updated.append(key)

    if to_write:
        engine.write_batch(
            vault_id=vault.vault_id,
            items=to_write,
            role=role,
            operator=operator,
            mode=mode,
            steps=steps,
        )

    # 2. Optionally prune keys no longer present in desired state (<1ms physical erasure)
    if prune_missing:
        for key, cur in existing_entries.items():
            if key not in desired_map:
                del_res = engine.delete(
                    vault_id=vault.vault_id,
                    entity=cur.entity,
                    relation=cur.relation,
                    role=role,
                    operator=operator,
                )
                report.deleted.append(key)
                report.delete_latencies_ms.append(float(del_res["erase_ms"]))

    report.total_time_ms = (time.perf_counter() - t0) * 1000.0
    return report

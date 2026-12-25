"""Cross-model vault recompilation (`engram migrate`)."""

from __future__ import annotations

import time
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

from engram_vault.core.writer import WriteMode
from engram_vault.storage.vault import Vault


@dataclass
class MigrationReport:
    src_path: str
    dst_path: str
    source_model_id: str
    target_model_id: str
    source_fingerprint: str
    target_fingerprint: str
    facts_migrated: int
    total_ms: float


def migrate_vault(
    src_path: str | Path,
    target_engine,
    dst_path: str | Path,
    mode: WriteMode | str = WriteMode.BALANCED,
    steps: Optional[int] = None,
    src_encryption_key: Optional[str] = None,
    dst_encryption_key: Optional[str] = None,
) -> MigrationReport:
    """Recompile all stored facts from `src_path` onto `target_engine`'s frozen backbone.

    Intentionally bypasses the Model Fingerprint Guard when reading `src_path`,
    re-writes every `(entity, relation, value)` into a fresh target Vault bound to
    `target_engine.spec`, and atomically saves the migrated `.engram` file to `dst_path`.
    """
    t0 = time.perf_counter()
    old_vault = Vault.load(src_path, encryption_key=src_encryption_key, allow_mismatch=True)
    new_vault = Vault(
        vault_id=old_vault.vault_id,
        model_spec=target_engine.spec,
        num_heads=old_vault.hash_table.num_heads,
        num_buckets=old_vault.hash_table.num_buckets,
    )

    items = [
        (e.entity, e.relation, e.value, list(e.aliases) if e.aliases else None)
        for e in old_vault.hash_table.entries.values()
    ]
    tels = target_engine.writer.write_batch(
        hash_table=new_vault.hash_table,
        items=items,
        mode=mode,
        steps=steps,
    )
    count = len(tels)

    saved = new_vault.save(dst_path, encryption_key=dst_encryption_key)
    total_ms = (time.perf_counter() - t0) * 1000.0
    return MigrationReport(
        src_path=str(src_path),
        dst_path=str(saved),
        source_model_id=old_vault.model_spec.model_id,
        target_model_id=target_engine.spec.model_id,
        source_fingerprint=old_vault.fingerprint,
        target_fingerprint=new_vault.fingerprint,
        facts_migrated=count,
        total_ms=round(total_ms, 2),
    )

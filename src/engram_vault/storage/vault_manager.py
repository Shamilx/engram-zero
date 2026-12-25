"""Multi-vault RBAC policy enforcement, atomic persistence, and SHA-256 hash-chained Audit Log."""

from __future__ import annotations

import hashlib
import json
import os
import threading
import time
from collections import deque
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Dict, List, Optional

from engram_vault.adapters.model_inspector import ModelSpec
from engram_vault.core.hash_table import MultiHeadHashTable
from engram_vault.core.kv_store import KVQuantMode
from engram_vault.storage.vault import ModelFingerprintMismatchError, Vault

DEFAULT_VAULTS = ("public_ops", "exec_finance")

ROLE_POLICIES: Dict[str, Dict[str, List[str]]] = {
    "employee": {
        "read_vaults": ["public_ops"],
        "write_vaults": ["public_ops"],
        "delete_vaults": ["public_ops"],
    },
    "analyst": {
        "read_vaults": ["public_ops"],
        "write_vaults": ["public_ops"],
        "delete_vaults": ["public_ops"],
    },
    "executive": {
        "read_vaults": ["public_ops", "exec_finance", "exec_mergers"],
        "write_vaults": ["public_ops", "exec_finance", "exec_mergers"],
        "delete_vaults": ["public_ops", "exec_finance", "exec_mergers"],
    },
    "admin": {
        "read_vaults": ["*"],
        "write_vaults": ["*"],
        "delete_vaults": ["*"],
    },
}


@dataclass(frozen=True)
class AuditRecord:
    """Immutable SHA-256 hash-chained audit entry."""

    seq: int
    timestamp: float
    action: str
    vault_id: str
    key_hash: str
    latency_ms: float
    operator: str
    role: str
    detail: str
    prev_hash: str
    entry_hash: str


class AuditLedger:
    """Append-only JSONL audit log with SHA-256 hash chaining."""

    GENESIS_HASH = "0" * 64

    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.RLock()
        self._seq = 0
        self._last_hash = self.GENESIS_HASH
        self._load_tail()

    def _load_tail(self) -> None:
        if not self.path.exists():
            return
        with self.path.open("r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                rec = json.loads(line)
                self._seq = rec["seq"]
                self._last_hash = rec["entry_hash"]

    @staticmethod
    def _compute_hash(prev_hash: str, payload: Dict) -> str:
        canonical = json.dumps(payload, sort_keys=True, separators=(",", ":"))
        return hashlib.sha256((prev_hash + canonical).encode("utf-8")).hexdigest()

    def append(
        self,
        action: str,
        vault_id: str,
        key_hash: str,
        latency_ms: float,
        operator: str,
        role: str,
        detail: str = "",
    ) -> AuditRecord:
        with self._lock:
            self._seq += 1
            payload = {
                "seq": self._seq,
                "timestamp": round(time.time(), 4),
                "action": action,
                "vault_id": vault_id,
                "key_hash": key_hash,
                "latency_ms": round(latency_ms, 5),
                "operator": operator,
                "role": role,
                "detail": detail,
                "prev_hash": self._last_hash,
            }
            entry_hash = self._compute_hash(self._last_hash, payload)
            rec = AuditRecord(**payload, entry_hash=entry_hash)
            with self.path.open("a", encoding="utf-8") as f:
                f.write(json.dumps(asdict(rec), ensure_ascii=False) + "\n")
                f.flush()
            self._last_hash = entry_hash
            return rec

    def read_recent(self, limit: int = 50) -> List[Dict]:
        with self._lock:
            if not self.path.exists():
                return []
            tail: deque[str] = deque(maxlen=max(1, limit))
            with self.path.open("r", encoding="utf-8") as f:
                for ln in f:
                    s = ln.strip()
                    if s:
                        tail.append(s)
            records = []
            for ln in reversed(tail):
                try:
                    records.append(json.loads(ln))
                except json.JSONDecodeError:
                    continue
            return records

    def verify_chain(self) -> Dict:
        with self._lock:
            if not self.path.exists():
                return {
                    "valid": True,
                    "entries": 0,
                    "total_records": 0,
                    "broken_at": None,
                    "corrupted_index": None,
                    "head_hash": self.GENESIS_HASH[:16],
                }
            prev = self.GENESIS_HASH
            count = 0
            with self.path.open("r", encoding="utf-8") as f:
                for line in f:
                    line = line.strip()
                    if not line:
                        continue
                    count += 1
                    try:
                        rec = json.loads(line)
                    except json.JSONDecodeError:
                        return {
                            "valid": False,
                            "entries": count,
                            "total_records": count,
                            "broken_at": count,
                            "corrupted_index": count,
                            "head_hash": prev[:16],
                        }
                    stored_hash = rec.get("entry_hash")
                    payload = {k: v for k, v in rec.items() if k != "entry_hash"}
                    expected = self._compute_hash(prev, payload)
                    if rec.get("prev_hash") != prev or stored_hash != expected:
                        seq = rec.get("seq", count)
                        return {
                            "valid": False,
                            "entries": count,
                            "total_records": count,
                            "broken_at": seq,
                            "corrupted_index": seq,
                            "head_hash": prev[:16],
                        }
                    prev = stored_hash
            return {
                "valid": True,
                "entries": count,
                "total_records": count,
                "broken_at": None,
                "corrupted_index": None,
                "head_hash": prev,
            }

    def generate_erasure_certificate(self, audit_hash: str, model_fingerprint: str) -> Optional[Dict]:
        """Build a verifiable Physical Memory Erasure Certificate with zero plaintext PII."""
        from datetime import datetime, timezone

        with self._lock:
            if not self.path.exists():
                return None
            target_rec = None
            with self.path.open("r", encoding="utf-8") as f:
                for line in f:
                    line = line.strip()
                    if not line:
                        continue
                    rec = json.loads(line)
                    eh = rec.get("entry_hash", "")
                    if eh == audit_hash or eh.startswith(audit_hash):
                        target_rec = rec
                        break
            if target_rec is None or target_rec.get("action") != "DELETE":
                return None
            chain = self.verify_chain()
            ts_utc = datetime.fromtimestamp(target_rec["timestamp"], tz=timezone.utc).isoformat()
            return {
                "certificate_version": "1.0",
                "event_type": "PHYSICAL_WEIGHT_SLICE_ZEROING",
                "vault_id": target_rec["vault_id"],
                "key_sha256": target_rec["key_hash"],
                "erasure_latency_ms": target_rec["latency_ms"],
                "timestamp_utc": ts_utc,
                "operator": target_rec["operator"],
                "role": target_rec["role"],
                "model_fingerprint": model_fingerprint,
                "prev_audit_hash": target_rec["prev_hash"],
                "audit_hash": target_rec["entry_hash"],
                "chain_verified": bool(chain["valid"]),
            }


class VaultManager:
    """Manages isolated per-vault `.engram` instances, RBAC checks, and audit logging."""

    def __init__(
        self,
        model_spec: ModelSpec,
        vault_dir: str | Path = "./vault_data",
        num_heads: int = 4,
        num_buckets: int = 4096,
        encryption_key: Optional[str] = None,
        auto_resize: bool = False,
        kv_quantization: KVQuantMode = "int8",
    ) -> None:
        self.model_spec = model_spec
        self.vault_dir = Path(vault_dir)
        self.vault_dir.mkdir(parents=True, exist_ok=True)
        self.num_heads = num_heads
        self.num_buckets = num_buckets
        self.auto_resize = auto_resize
        self.kv_quantization: KVQuantMode = kv_quantization
        self.encryption_key = encryption_key or os.environ.get("ENGRAM_VAULT_KEY")
        self.audit = AuditLedger(self.vault_dir / "audit_log.jsonl")
        self._lock = threading.RLock()
        self._vaults: Dict[str, Vault] = {}
        self._role_policies: Dict[str, Dict[str, List[str]]] = {
            r: {perm: list(vs) for perm, vs in perms.items()}
            for r, perms in ROLE_POLICIES.items()
        }

        for p in sorted(self.vault_dir.glob("*.engram")):
            try:
                v = Vault.load(
                    p,
                    expected_fingerprint=self.model_spec.fingerprint,
                    encryption_key=self.encryption_key,
                    auto_resize=self.auto_resize,
                )
                self._vaults[v.vault_id] = v
            except ModelFingerprintMismatchError:
                # Skip vaults belonging to a different model until explicitly migrated
                continue

        for vid in DEFAULT_VAULTS:
            if vid not in self._vaults:
                self._create_vault_unlocked(vid)

    @staticmethod
    def safe_vault_id(vault_id: str) -> str:
        clean = "".join(c for c in vault_id.strip() if c.isalnum() or c in ("-", "_"))
        if not clean:
            raise ValueError("Invalid vault_id.")
        return clean

    def vault_path(self, vault_id: str) -> Path:
        return self.vault_dir / f"{self.safe_vault_id(vault_id)}.engram"

    def _create_vault_unlocked(self, vault_id: str) -> Vault:
        vid = self.safe_vault_id(vault_id)
        v = Vault(
            vault_id=vid,
            model_spec=self.model_spec,
            num_heads=self.num_heads,
            num_buckets=self.num_buckets,
            auto_resize=self.auto_resize,
            kv_quantization=self.kv_quantization,
        )
        self._vaults[vid] = v
        v.save(self.vault_path(vid), encryption_key=self.encryption_key)
        return v

    def register_role(
        self,
        role: str,
        read_vaults: List[str],
        write_vaults: Optional[List[str]] = None,
        delete_vaults: Optional[List[str]] = None,
    ) -> None:
        """Register a custom multi-tenant RBAC role scoped to specific isolated vaults."""
        with self._lock:
            self._role_policies[role] = {
                "read_vaults": [self.safe_vault_id(v) if v != "*" else "*" for v in read_vaults],
                "write_vaults": [
                    self.safe_vault_id(v) if v != "*" else "*"
                    for v in (write_vaults if write_vaults is not None else read_vaults)
                ],
                "delete_vaults": [
                    self.safe_vault_id(v) if v != "*" else "*"
                    for v in (delete_vaults if delete_vaults is not None else read_vaults)
                ],
            }

    def check_rbac(self, role: str, vault_id: str, perm: str) -> None:
        policy = self._role_policies.get(role)
        if policy is None:
            raise PermissionError(f"Unknown role '{role}'.")
        allowed = policy[perm]
        if "*" in allowed or vault_id in allowed:
            return
        self.audit.append(
            action="ACCESS_DENIED",
            vault_id=vault_id,
            key_hash="-",
            latency_ms=0.0,
            operator=role,
            role=role,
            detail=f"Denied {perm} on vault '{vault_id}'",
        )
        raise PermissionError(f"Role '{role}' is not authorized for {perm} on vault '{vault_id}'.")

    def authorized_vault_ids(self, role: str, perm: str = "read_vaults") -> List[str]:
        policy = self._role_policies.get(role)
        if policy is None:
            raise PermissionError(f"Unknown role '{role}'.")
        allowed = policy[perm]
        with self._lock:
            if "*" in allowed:
                return sorted(self._vaults.keys())
            return [v for v in sorted(self._vaults.keys()) if v in allowed]

    def get_or_create_for_write(self, vault_id: str, role: str) -> Vault:
        vid = self.safe_vault_id(vault_id)
        self.check_rbac(role, vid, "write_vaults")
        with self._lock:
            return self._vaults.get(vid) or self._create_vault_unlocked(vid)

    def get_for_delete(self, vault_id: str, role: str) -> Vault:
        vid = self.safe_vault_id(vault_id)
        self.check_rbac(role, vid, "delete_vaults")
        with self._lock:
            if vid not in self._vaults:
                raise KeyError(f"Vault '{vid}' not found.")
            return self._vaults[vid]

    def save_vault(self, vault_id: str) -> Path:
        vid = self.safe_vault_id(vault_id)
        with self._lock:
            return self._vaults[vid].save(self.vault_path(vid), encryption_key=self.encryption_key)

    def authorized_vaults(
        self, role: str, requested_vault_ids: Optional[List[str]] = None
    ) -> tuple[List[str], Dict[str, Vault]]:
        allowed_ids = self.authorized_vault_ids(role, "read_vaults")
        if requested_vault_ids is not None:
            scoped_ids = []
            for raw_vid in requested_vault_ids:
                vid = self.safe_vault_id(raw_vid)
                self.check_rbac(role, vid, "read_vaults")
                if vid in allowed_ids:
                    scoped_ids.append(vid)
        else:
            scoped_ids = allowed_ids
        with self._lock:
            vaults = {vid: self._vaults[vid] for vid in scoped_ids if vid in self._vaults}
        return scoped_ids, vaults

    def authorized_tables(
        self, role: str, requested_vault_ids: Optional[List[str]] = None
    ) -> tuple[List[str], Dict[str, MultiHeadHashTable]]:
        scoped_ids, vaults = self.authorized_vaults(role=role, requested_vault_ids=requested_vault_ids)
        return scoped_ids, {vid: v.hash_table for vid, v in vaults.items()}

    def list_vaults(self, role: str) -> List[Dict]:
        auth_ids = set(self.authorized_vault_ids(role, "read_vaults"))
        with self._lock:
            out = []
            for vid, v in sorted(self._vaults.items()):
                authorized = vid in auth_ids
                ht = v.hash_table
                out.append({
                    "vault_id": vid,
                    "authorized": authorized,
                    "facts_count": len(ht.entries) if authorized else None,
                    "ram_mb": round(ht.ram_mb(), 2),
                    "kv_blocks_count": len(v.kv_store.blocks) if authorized else None,
                    "kv_ram_mb": round(v.kv_store.ram_mb(), 3) if authorized else None,
                    "collision_rate_pct": round(ht.collision_rate(), 4) if authorized else None,
                    "model_fingerprint": v.fingerprint,
                })
            return out

    def list_vault_facts(self, vault_id: str, role: str) -> List[Dict]:
        vid = self.safe_vault_id(vault_id)
        self.check_rbac(role, vid, "read_vaults")
        with self._lock:
            if vid not in self._vaults:
                raise KeyError(f"Vault '{vid}' not found.")
            return self._vaults[vid].hash_table.list_facts()

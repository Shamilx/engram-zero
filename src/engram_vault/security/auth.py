"""SHA-256 hashed role-bound API key store (`<vault_dir>/api_keys.json`) with atomic persistence & hot-reload."""

from __future__ import annotations

import hashlib
import json
import os
import secrets
import threading
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

from engram_vault.storage.vault_manager import ROLE_POLICIES


@dataclass
class ApiKeyRecord:
    key_id: str
    key_sha256: str
    role: str
    label: str
    created_at: float


class ApiKeyStore:
    """Stores SHA-256 hashes of role-bound API keys (never plaintext), with atomic writes & live mtime reload."""

    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.RLock()
        self._records: Dict[str, ApiKeyRecord] = {}
        self._last_mtime_ns: int = -1
        self._reload_if_changed()

    @staticmethod
    def hash_key(plaintext_key: str) -> str:
        return hashlib.sha256(plaintext_key.encode("utf-8")).hexdigest()

    def _reload_if_changed(self) -> None:
        if not self.path.exists():
            self._records.clear()
            self._last_mtime_ns = -1
            return
        mtime = self.path.stat().st_mtime_ns
        if mtime == self._last_mtime_ns:
            return
        data = json.loads(self.path.read_text(encoding="utf-8"))
        loaded: Dict[str, ApiKeyRecord] = {}
        for item in data.get("keys", []):
            rec = ApiKeyRecord(**item)
            loaded[rec.key_sha256] = rec
        self._records = loaded
        self._last_mtime_ns = mtime

    def _save_atomic(self) -> None:
        payload = {"keys": [asdict(r) for r in self._records.values()]}
        tmp = self.path.with_suffix(f"{self.path.suffix}.tmp.{os.getpid()}.{threading.get_ident()}")
        try:
            tmp.write_text(json.dumps(payload, indent=2), encoding="utf-8")
            os.replace(tmp, self.path)
            self._last_mtime_ns = self.path.stat().st_mtime_ns
        except Exception:
            tmp.unlink(missing_ok=True)
            raise

    def generate_key(self, role: str, label: str = "default") -> Tuple[str, ApiKeyRecord]:
        if role not in ROLE_POLICIES:
            raise ValueError(f"Unknown role '{role}'. Allowed: {sorted(ROLE_POLICIES.keys())}")
        plaintext = f"evk_{secrets.token_hex(20)}"
        digest = self.hash_key(plaintext)
        rec = ApiKeyRecord(
            key_id=digest[:12],
            key_sha256=digest,
            role=role,
            label=label.strip() or "default",
            created_at=round(time.time(), 4),
        )
        with self._lock:
            self._reload_if_changed()
            self._records[digest] = rec
            self._save_atomic()
        return plaintext, rec

    def revoke_key(self, key_id: str) -> bool:
        """Revoke an API key by its `key_id` prefix or full `key_sha256`."""
        with self._lock:
            self._reload_if_changed()
            target = next(
                (digest for digest, rec in self._records.items() if rec.key_id == key_id or digest == key_id),
                None,
            )
            if target is None:
                return False
            del self._records[target]
            self._save_atomic()
            return True

    def resolve(self, plaintext_key: str) -> Optional[ApiKeyRecord]:
        if not plaintext_key:
            return None
        digest = self.hash_key(plaintext_key.strip())
        with self._lock:
            self._reload_if_changed()
            return self._records.get(digest)

    def list_keys(self) -> List[Dict]:
        with self._lock:
            self._reload_if_changed()
            return [asdict(r) for r in self._records.values()]

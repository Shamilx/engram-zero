"""SHA-256 hashed role-bound API key store (`<vault_dir>/api_keys.json`)."""

from __future__ import annotations

import hashlib
import json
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
    """Stores SHA-256 hashes of role-bound API keys (never plaintext)."""

    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.RLock()
        self._records: Dict[str, ApiKeyRecord] = {}
        self._load()

    @staticmethod
    def hash_key(plaintext_key: str) -> str:
        return hashlib.sha256(plaintext_key.encode("utf-8")).hexdigest()

    def _load(self) -> None:
        if not self.path.exists():
            return
        data = json.loads(self.path.read_text(encoding="utf-8"))
        for item in data.get("keys", []):
            rec = ApiKeyRecord(**item)
            self._records[rec.key_sha256] = rec

    def _save(self) -> None:
        payload = {"keys": [asdict(r) for r in self._records.values()]}
        self.path.write_text(json.dumps(payload, indent=2), encoding="utf-8")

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
            self._records[digest] = rec
            self._save()
        return plaintext, rec

    def resolve(self, plaintext_key: str) -> Optional[ApiKeyRecord]:
        if not plaintext_key:
            return None
        digest = self.hash_key(plaintext_key.strip())
        with self._lock:
            return self._records.get(digest)

    def list_keys(self) -> List[Dict]:
        with self._lock:
            return [asdict(r) for r in self._records.values()]

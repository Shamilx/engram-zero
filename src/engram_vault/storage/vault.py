"""Vault abstraction with Model Fingerprint Guard, atomic Sparse v2 persistence, and optional ledger encryption."""

from __future__ import annotations

import base64
import hashlib
import hmac
import json
import os
import secrets
import threading
import zipfile
from pathlib import Path
from typing import Dict, Optional

from engram_vault.adapters.model_inspector import ModelSpec
from engram_vault.core.hash_table import MultiHeadHashTable
from engram_vault.core.kv_store import KVBlockStore, KVQuantMode


class ModelFingerprintMismatchError(ValueError):
    """Raised when loading a .engram vault compiled for a different backbone geometry/fingerprint."""


def _keystream(key_bytes: bytes, nonce: bytes, length: int) -> bytes:
    out = bytearray()
    counter = 0
    while len(out) < length:
        block = hashlib.sha256(key_bytes + nonce + counter.to_bytes(4, "big")).digest()
        out.extend(block)
        counter += 1
    return bytes(out[:length])


def _encrypt_ledger(plaintext: bytes, secret: str) -> bytes:
    key = hashlib.sha256(secret.encode("utf-8")).digest()
    nonce = secrets.token_bytes(16)
    ks = _keystream(key, nonce, len(plaintext))
    ct = bytes(a ^ b for a, b in zip(plaintext, ks))
    tag = hmac.new(key, nonce + ct, hashlib.sha256).digest()
    envelope = {
        "encrypted": True,
        "cipher": "sha256-ctr-hmac",
        "nonce": base64.b64encode(nonce).decode("ascii"),
        "tag": base64.b64encode(tag).decode("ascii"),
        "ciphertext": base64.b64encode(ct).decode("ascii"),
    }
    return json.dumps(envelope, indent=2).encode("utf-8")


def _decrypt_ledger(raw: bytes, secret: Optional[str]) -> bytes:
    obj = json.loads(raw.decode("utf-8"))
    if not isinstance(obj, dict) or not obj.get("encrypted"):
        return raw
    if not secret:
        raise ValueError("Vault fact ledger is encrypted; provide `encryption_key` or set ENGRAM_VAULT_KEY.")
    key = hashlib.sha256(secret.encode("utf-8")).digest()
    nonce = base64.b64decode(obj["nonce"])
    tag = base64.b64decode(obj["tag"])
    ct = base64.b64decode(obj["ciphertext"])
    expected_tag = hmac.new(key, nonce + ct, hashlib.sha256).digest()
    if not hmac.compare_digest(tag, expected_tag):
        raise ValueError("Invalid encryption key or tampered encrypted fact ledger.")
    ks = _keystream(key, nonce, len(ct))
    return bytes(a ^ b for a, b in zip(ct, ks))


class Vault:
    """High-level isolated memory vault binding a MultiHeadHashTable to a ModelSpec."""

    def __init__(
        self,
        vault_id: str,
        model_spec: ModelSpec,
        num_heads: int = 4,
        num_buckets: int = 4096,
        auto_resize: bool = False,
        kv_quantization: KVQuantMode = "int8",
    ) -> None:
        self.vault_id = vault_id
        self.model_spec = model_spec
        self.hash_table = MultiHeadHashTable(
            vault_id=vault_id,
            hidden_size=model_spec.hidden_size,
            num_heads=num_heads,
            num_buckets=num_buckets,
            auto_resize=auto_resize,
        )
        self.kv_store = KVBlockStore(vault_id=vault_id, quantization=kv_quantization)

    @property
    def fingerprint(self) -> str:
        return self.model_spec.fingerprint

    def save(self, path: str | Path, encryption_key: Optional[str] = None) -> Path:
        """Atomically persist Sparse v2 `.engram` archive (tmp + os.replace)."""
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        tmp_path = target.with_suffix(f"{target.suffix}.tmp.{os.getpid()}.{threading.get_ident()}")

        weights_bytes = self.hash_table.serialize_sparse_weights()
        kv_bytes = self.kv_store.serialize_kv_bytes()
        header = {
            "format_version": MultiHeadHashTable.FORMAT_VERSION,
            "vault_id": self.vault_id,
            "model_id": self.model_spec.model_id,
            "arch_class": self.model_spec.arch_class,
            "num_layers": self.model_spec.num_layers,
            "hidden_size": self.model_spec.hidden_size,
            "hook_layer": self.model_spec.hook_layer,
            "layer_path": self.model_spec.layer_path,
            "model_fingerprint": self.model_spec.fingerprint,
            "num_heads": self.hash_table.num_heads,
            "num_buckets": self.hash_table.num_buckets,
            "kv_blocks_count": len(self.kv_store.blocks),
            "kv_quantization": self.kv_store.quantization,
        }
        ledger_raw = json.dumps(
            self.hash_table.export_entries_dict(), indent=2, ensure_ascii=False
        ).encode("utf-8")
        ledger_bytes = _encrypt_ledger(ledger_raw, encryption_key) if encryption_key else ledger_raw
        kv_manifest_bytes: Optional[bytes] = None
        if kv_bytes is not None:
            man_raw = json.dumps(
                self.kv_store.export_kv_manifest(), indent=2, ensure_ascii=False
            ).encode("utf-8")
            kv_manifest_bytes = _encrypt_ledger(man_raw, encryption_key) if encryption_key else man_raw

        try:
            with zipfile.ZipFile(tmp_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
                zf.writestr("header.json", json.dumps(header, indent=2).encode("utf-8"))
                zf.writestr("ledger.json", ledger_bytes)
                zf.writestr("weights.safetensors", weights_bytes)
                if kv_bytes is not None and kv_manifest_bytes is not None:
                    zf.writestr("kv_manifest.json", kv_manifest_bytes)
                    zf.writestr("kv_blocks.safetensors", kv_bytes)
            os.replace(tmp_path, target)
        except Exception:
            tmp_path.unlink(missing_ok=True)
            raise
        return target

    @classmethod
    def inspect_archive(cls, path: str | Path, encryption_key: Optional[str] = None) -> Dict:
        """Read header and fact ledger metadata from a `.engram` file without loading a model."""
        in_path = Path(path)
        with zipfile.ZipFile(in_path, "r") as zf:
            names = set(zf.namelist())
            if "header.json" in names:
                header = json.loads(zf.read("header.json").decode("utf-8"))
                ledger_raw = _decrypt_ledger(zf.read("ledger.json"), encryption_key)
                entries = json.loads(ledger_raw.decode("utf-8"))
            elif "metadata.json" in names:
                meta = json.loads(zf.read("metadata.json").decode("utf-8"))
                header = {k: v for k, v in meta.items() if k != "entries"}
                entries = meta.get("entries", {})
            else:
                raise ValueError(f"Invalid .engram archive: {in_path}")

        facts = [
            {
                "key": k,
                "entity": v["entity"],
                "relation": v["relation"],
                "value": v["value"],
                "steps": v.get("steps", 0),
                "write_ms": round(v.get("write_ms", 0.0), 2),
            }
            for k, v in entries.items()
        ]
        return {
            "path": str(in_path),
            "size_kb": round(in_path.stat().st_size / 1024.0, 2),
            "header": header,
            "facts_count": len(facts),
            "facts": facts,
        }

    @classmethod
    def load(
        cls,
        path: str | Path,
        expected_fingerprint: Optional[str] = None,
        encryption_key: Optional[str] = None,
        allow_mismatch: bool = False,
        auto_resize: bool = False,
    ) -> "Vault":
        """Load a `.engram` archive, enforcing the Model Fingerprint Guard unless migrating."""
        in_path = Path(path)
        with zipfile.ZipFile(in_path, "r") as zf:
            names = set(zf.namelist())
            if "header.json" in names:
                header = json.loads(zf.read("header.json").decode("utf-8"))
                ledger_raw = _decrypt_ledger(zf.read("ledger.json"), encryption_key)
                entries = json.loads(ledger_raw.decode("utf-8"))
            elif "metadata.json" in names:
                meta = json.loads(zf.read("metadata.json").decode("utf-8"))
                header = {k: v for k, v in meta.items() if k != "entries"}
                entries = meta.get("entries", {})
            else:
                raise ValueError(f"Invalid .engram archive: {in_path}")
            weights_bytes = zf.read("weights.safetensors")
            kv_bytes = zf.read("kv_blocks.safetensors") if "kv_blocks.safetensors" in names else None
            kv_manifest = None
            if kv_bytes is not None and "kv_manifest.json" in names:
                man_raw = _decrypt_ledger(zf.read("kv_manifest.json"), encryption_key)
                kv_manifest = json.loads(man_raw.decode("utf-8"))

        stored_fp = header.get("model_fingerprint", "")
        if expected_fingerprint and stored_fp and stored_fp != expected_fingerprint and not allow_mismatch:
            raise ModelFingerprintMismatchError(
                f"Vault '{header.get('vault_id')}' was compiled for model '{header.get('model_id')}' "
                f"(fingerprint={stored_fp}), but attached model has fingerprint={expected_fingerprint}. "
                "Run `engram migrate` to recompile this vault onto the new backbone."
            )

        spec = ModelSpec(
            model_id=header.get("model_id", "unknown"),
            arch_class=header.get("arch_class", "unknown"),
            num_layers=int(header.get("num_layers", 0)),
            hidden_size=int(header["hidden_size"]),
            hook_layer=int(header.get("hook_layer", -1)),
            layer_path=header.get("layer_path", ""),
            fingerprint=stored_fp,
        )
        vault = cls(
            vault_id=header["vault_id"],
            model_spec=spec,
            num_heads=int(header["num_heads"]),
            num_buckets=int(header["num_buckets"]),
            auto_resize=auto_resize,
            kv_quantization=header.get("kv_quantization", "int8"),
        )
        vault.hash_table.import_entries_dict(entries)
        vault.hash_table.load_weights_bytes(weights_bytes)
        if kv_bytes is not None and kv_manifest is not None:
            vault.kv_store.load_kv_bytes(kv_bytes, kv_manifest)
        return vault

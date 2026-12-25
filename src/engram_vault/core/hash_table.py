"""Elastic float32 RAM multi-head BLAKE2b hash table with Sparse v2 .engram serialization."""

from __future__ import annotations

import hashlib
import time
from dataclasses import asdict, dataclass
from typing import Dict, List, Optional, Set, Tuple

import torch
import torch.nn as nn
from safetensors.torch import load as safetensors_load
from safetensors.torch import save as safetensors_save


@dataclass
class FactEntry:
    """Metadata and source record for a single entity::relation fact inside a vault."""

    entity: str
    relation: str
    value: str
    updated_at: float
    steps: int
    write_ms: float
    delta_sig: Optional[List[float]] = None
    aliases: Optional[List[str]] = None
    semantic_sig: Optional[List[float]] = None

    @property
    def key(self) -> str:
        return MultiHeadHashTable.make_key(self.entity, self.relation)


class MultiHeadHashTable:
    """Isolated per-vault CPU RAM hash table in strict torch.float32 master precision.

    RAM shape: (H, B, d // H), float32.
    Disk format (Sparse v2): stores ONLY non-zero occupied (head, bucket) slices
    in `weights.safetensors`, keeping .engram files kilobyte-scale on disk.
    """

    FORMAT_VERSION = "2.0-sparse"

    def __init__(
        self,
        vault_id: str,
        hidden_size: int,
        num_heads: int = 4,
        num_buckets: int = 4096,
        auto_resize: bool = False,
        max_buckets: int = 65536,
        resize_occupancy_threshold: float = 15.0,
    ) -> None:
        if hidden_size <= 0 or num_heads <= 0 or num_buckets <= 0:
            raise ValueError("hidden_size, num_heads, and num_buckets must be positive integers.")
        if hidden_size % num_heads != 0:
            raise ValueError(
                f"hidden_size ({hidden_size}) must be divisible by num_heads ({num_heads})."
            )

        self.vault_id = vault_id
        self.hidden_size = hidden_size
        self.num_heads = num_heads
        self.num_buckets = num_buckets
        self.head_dim = hidden_size // num_heads
        self.auto_resize = auto_resize
        self.max_buckets = max(num_buckets, max_buckets)
        self.resize_occupancy_threshold = resize_occupancy_threshold

        with torch.inference_mode(False):
            self.table = torch.zeros(
                (num_heads, num_buckets, self.head_dim),
                dtype=torch.float32,
                device="cpu",
            )
        self.entries: Dict[str, FactEntry] = {}
        self.entity_relations: Dict[str, Set[str]] = {}
        self.entity_aliases: Dict[str, Set[str]] = {}
        self.slot_keys: Dict[Tuple[int, int], Set[str]] = {}
        self.slot_owner: Dict[Tuple[int, int], str] = {}
        self.entity_version: int = 0

    @staticmethod
    def make_key(entity: str, relation: str) -> str:
        return f"{entity.strip()}::{relation.strip().lower()}"

    @staticmethod
    def key_sha256(key: str) -> str:
        return hashlib.sha256(key.encode("utf-8")).hexdigest()[:16]

    def bucket_indices(self, key: str, track: bool = True) -> List[int]:
        indices: List[int] = []
        for h in range(self.num_heads):
            digest = hashlib.blake2b(f"{h}:{key}".encode("utf-8"), digest_size=8).digest()
            idx = int.from_bytes(digest, "little") % self.num_buckets
            indices.append(idx)
            if track:
                self.slot_keys.setdefault((h, idx), set()).add(key)
        return indices

    def has_key(self, entity: str, relation: str) -> bool:
        return self.make_key(entity, relation) in self.entries

    def resize_buckets(self, new_num_buckets: int) -> int:
        """Elastically rehash all active float32 slices into a larger bucket table."""
        if new_num_buckets <= self.num_buckets:
            return self.num_buckets

        saved_vectors: Dict[str, torch.Tensor] = {
            key: self.read_vector(key, torch.device("cpu"), torch.float32).clone()
            for key in self.entries
        }
        self.num_buckets = int(new_num_buckets)
        with torch.inference_mode(False):
            self.table = torch.zeros(
                (self.num_heads, self.num_buckets, self.head_dim),
                dtype=torch.float32,
                device="cpu",
            )
        self.slot_keys.clear()
        self.slot_owner.clear()
        for key, vec in saved_vectors.items():
            idxs = self.bucket_indices(key, track=True)
            for h, idx in enumerate(idxs):
                self.table[h, idx] = vec[h * self.head_dim : (h + 1) * self.head_dim]
                self.slot_owner[(h, idx)] = key
        return self.num_buckets

    def prepare_leaf(
        self,
        key: str,
        device: torch.device,
        init_vec: Optional[torch.Tensor] = None,
    ) -> Tuple[List[int], nn.Parameter]:
        if (
            self.auto_resize
            and self.num_buckets < self.max_buckets
            and self.occupancy_rate() >= self.resize_occupancy_threshold
        ):
            self.resize_buckets(min(self.max_buckets, self.num_buckets * 2))

        indices = self.bucket_indices(key, track=False)
        if init_vec is not None:
            vec = init_vec.detach().clone().to(device=device, dtype=torch.float32)
        else:
            slices = [self.table[h, idx].clone() for h, idx in enumerate(indices)]
            vec = torch.cat(slices, dim=0).to(device=device, dtype=torch.float32)
            if vec.abs().sum().item() == 0.0:
                vec.normal_(0.0, 0.02)
        return indices, nn.Parameter(vec)

    def commit(self, indices: List[int], vector: torch.Tensor, entry: FactEntry) -> None:
        vec = vector.detach().cpu().to(torch.float32)
        for h, idx in enumerate(indices):
            self.table[h, idx] = vec[h * self.head_dim : (h + 1) * self.head_dim]
            self.slot_keys.setdefault((h, idx), set()).add(entry.key)
            self.slot_owner[(h, idx)] = entry.key
        self.entries[entry.key] = entry
        ent_clean = entry.entity.strip()
        if ent_clean not in self.entity_relations:
            self.entity_relations[ent_clean] = set()
            self.entity_version += 1
        self.entity_relations[ent_clean].add(entry.relation.strip().lower())
        if entry.aliases:
            alias_set = self.entity_aliases.setdefault(ent_clean, set())
            before = len(alias_set)
            for al in entry.aliases:
                al_clean = al.strip()
                if al_clean and al_clean.lower() != ent_clean.lower():
                    alias_set.add(al_clean)
            if len(alias_set) != before:
                self.entity_version += 1

    def add_alias(self, entity: str, alias: str) -> bool:
        """Register an alias/synonym for an existing entity so the router matches it."""
        ent_clean = entity.strip()
        al_clean = alias.strip()
        if not ent_clean or not al_clean or ent_clean not in self.entity_relations:
            return False
        if al_clean.lower() == ent_clean.lower():
            return False
        alias_set = self.entity_aliases.setdefault(ent_clean, set())
        if al_clean not in alias_set:
            alias_set.add(al_clean)
            self.entity_version += 1
            for rel in self.entity_relations[ent_clean]:
                e = self.entries.get(self.make_key(ent_clean, rel))
                if e is not None:
                    cur = list(e.aliases or [])
                    if al_clean not in cur:
                        cur.append(al_clean)
                        e.aliases = cur
            return True
        return False

    def read_vector(self, key: str, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
        indices = self.bucket_indices(key, track=False)
        slices = [self.table[h, idx] for h, idx in enumerate(indices)]
        return torch.cat(slices, dim=0).to(device=device, dtype=dtype)

    def delete_key(self, entity: str, relation: str) -> Tuple[bool, float]:
        """Physically zero out M[h, idx_h] = 0.0 in RAM and remove key from registry.

        Returns `(existed, latency_ms)`.
        """
        t0 = time.perf_counter()
        key = self.make_key(entity, relation)
        existed = key in self.entries
        indices = self.bucket_indices(key, track=False)
        for h, idx in enumerate(indices):
            owner = self.slot_owner.get((h, idx))
            if owner is None or owner == key:
                self.table[h, idx].zero_()
                self.slot_owner.pop((h, idx), None)
            if (h, idx) in self.slot_keys:
                self.slot_keys[(h, idx)].discard(key)
                if not self.slot_keys[(h, idx)]:
                    del self.slot_keys[(h, idx)]

        self.entries.pop(key, None)
        ent_clean = entity.strip()
        rel_clean = relation.strip().lower()
        if ent_clean in self.entity_relations:
            self.entity_relations[ent_clean].discard(rel_clean)
            if not self.entity_relations[ent_clean]:
                del self.entity_relations[ent_clean]
                self.entity_aliases.pop(ent_clean, None)
                self.entity_version += 1

        return existed, (time.perf_counter() - t0) * 1000.0

    def collision_rate(self) -> float:
        total = len(self.slot_keys)
        if total == 0:
            return 0.0
        collided = sum(1 for ks in self.slot_keys.values() if len(ks) > 1)
        return 100.0 * collided / total

    def occupancy_rate(self) -> float:
        return 100.0 * len(self.slot_keys) / (self.num_heads * self.num_buckets)

    def ram_mb(self) -> float:
        return (self.table.numel() * self.table.element_size()) / (1024 * 1024)

    def list_facts(self) -> List[Dict]:
        items = [
            {
                "key": e.key,
                "entity": e.entity,
                "relation": e.relation,
                "value": e.value,
                "updated_at": e.updated_at,
                "steps": e.steps,
                "write_ms": round(e.write_ms, 2),
            }
            for e in self.entries.values()
        ]
        items.sort(key=lambda x: x["updated_at"], reverse=True)
        return items

    def serialize_sparse_weights(self) -> bytes:
        """Encode ONLY non-zero occupied (head, bucket) slices into safetensors bytes."""
        active_slots = sorted(self.slot_keys.keys())
        if not active_slots:
            return safetensors_save({
                "active_heads": torch.empty((0,), dtype=torch.int64),
                "active_buckets": torch.empty((0,), dtype=torch.int64),
                "active_slices": torch.empty((0, self.head_dim), dtype=torch.float32),
            })

        heads_t = torch.tensor([h for h, _ in active_slots], dtype=torch.int64)
        buckets_t = torch.tensor([b for _, b in active_slots], dtype=torch.int64)
        slices_t = torch.stack([self.table[h, b] for h, b in active_slots], dim=0).contiguous()
        return safetensors_save({
            "active_heads": heads_t,
            "active_buckets": buckets_t,
            "active_slices": slices_t,
        })

    def load_weights_bytes(self, weights_bytes: bytes) -> None:
        """Load either Sparse v2 (`active_slices`) or legacy Dense v1 (`table`) safetensors."""
        tensors = safetensors_load(weights_bytes)
        self.table.zero_()
        if "active_slices" in tensors:
            heads = tensors["active_heads"].tolist()
            buckets = tensors["active_buckets"].tolist()
            slices = tensors["active_slices"].to(dtype=torch.float32, device="cpu")
            for idx, (h, b) in enumerate(zip(heads, buckets)):
                self.table[h, b] = slices[idx]
        elif "table" in tensors:
            self.table.copy_(tensors["table"].to(dtype=torch.float32, device="cpu"))
        else:
            raise ValueError("Unrecognized .engram weights payload.")

    def export_entries_dict(self) -> Dict[str, Dict]:
        return {k: asdict(v) for k, v in self.entries.items()}

    def import_entries_dict(self, entries_dict: Dict[str, Dict]) -> None:
        self.entries.clear()
        self.entity_relations.clear()
        self.entity_aliases.clear()
        self.slot_keys.clear()
        self.slot_owner.clear()
        valid_fields = {f for f in FactEntry.__dataclass_fields__}
        # Replay in updated_at order so latest writer owns any collided slot
        ordered = sorted(entries_dict.items(), key=lambda kv: kv[1].get("updated_at", 0.0))
        for key, ed in ordered:
            filtered = {k: v for k, v in ed.items() if k in valid_fields}
            entry = FactEntry(**filtered)
            self.entries[key] = entry
            ent_clean = entry.entity.strip()
            self.entity_relations.setdefault(ent_clean, set()).add(
                entry.relation.strip().lower()
            )
            if entry.aliases:
                alias_set = self.entity_aliases.setdefault(ent_clean, set())
                for al in entry.aliases:
                    al_clean = str(al).strip()
                    if al_clean and al_clean.lower() != ent_clean.lower():
                        alias_set.add(al_clean)
            for h, idx in enumerate(self.bucket_indices(key, track=True)):
                self.slot_owner[(h, idx)] = key
        self.entity_version += 1

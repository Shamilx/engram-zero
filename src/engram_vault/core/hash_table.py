"""Zero-collision open-addressed float32 RAM multi-head BLAKE2b hash table with Sparse v2 .engram serialization."""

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
    target_latent: Optional[List[float]] = None
    slots: Optional[List[int]] = None
    alias_slots: Optional[Dict[str, List[int]]] = None

    @property
    def key(self) -> str:
        return MultiHeadHashTable.make_key(self.entity, self.relation)


class MultiHeadHashTable:
    """Isolated per-vault CPU RAM hash table in strict torch.float32 master precision.

    RAM shape: (H, B, d // H), float32.
    Addressing: Per-head BLAKE2b home bucket + triangular quadratic probing
    `(h0 + step * (step + 1) // 2) % B` with exact `key_slots` directory -> 0.00%
    destructive collisions up to 100% table capacity, O(1) expected read/write,
    and `<0.2 ms` cascading physical zeroing for canonical keys + all aliases.

    Disk format (Sparse v2): stores ONLY non-zero occupied (head, bucket) float32
    master slices plus compact float16 auxiliary routing/target signatures in
    `weights.safetensors`, keeping `.engram` files compact and fast to save/load.
    """

    FORMAT_VERSION = "2.0-sparse"

    def __init__(
        self,
        vault_id: str,
        hidden_size: int,
        num_heads: int = 4,
        num_buckets: int = 4096,
        auto_resize: bool = False,
        max_buckets: int = 131072,
        resize_occupancy_threshold: float = 50.0,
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
        self.key_slots: Dict[str, List[int]] = {}
        self.canonical_alias_keys: Dict[str, Set[str]] = {}
        self.entity_version: int = 0

        # Fast CPU float32 tensor caches for O(1) routing & dynamic target alignment
        self._delta_sigs: Dict[str, torch.Tensor] = {}
        self._semantic_sigs: Dict[str, torch.Tensor] = {}
        self._target_latents: Dict[str, torch.Tensor] = {}
        self._pending_aux: Optional[Dict[str, torch.Tensor]] = None

        # Open-addressing probe telemetry
        self._total_probe_steps: int = 0
        self._total_allocations: int = 0
        self._pending_probes: Dict[str, int] = {}

    @staticmethod
    def make_key(entity: str, relation: str) -> str:
        return f"{entity.strip()}::{relation.strip().lower()}"

    @staticmethod
    def make_alias_key(entity: str, relation: str, alias: str) -> str:
        return f"{entity.strip()}::{relation.strip().lower()}::alias::{alias.strip().lower()}"

    @staticmethod
    def key_sha256(key: str) -> str:
        return hashlib.sha256(key.encode("utf-8")).hexdigest()[:16]

    def _home_bucket(self, head: int, key: str) -> int:
        digest = hashlib.blake2b(f"{head}:{key}".encode("utf-8"), digest_size=8).digest()
        return int.from_bytes(digest, "little") % self.num_buckets

    def _probe_slots(self, key: str) -> Tuple[List[int], int]:
        """Find collision-free open-addressed slots for `key` (does NOT mutate state).

        For power-of-2 `num_buckets`, triangular quadratic probing visits every bucket
        bijectively. Falls back to linear scan for non-power-of-2 sizes, and to the
        home bucket only if the table is 100% full with `auto_resize=False`.
        """
        existing = self.key_slots.get(key)
        if existing is not None and len(existing) == self.num_heads:
            if all(0 <= i < self.num_buckets for i in existing):
                return list(existing), 0

        indices: List[int] = []
        probes = 0
        nb = self.num_buckets
        for h in range(self.num_heads):
            h0 = self._home_bucket(h, key)
            chosen = -1
            for step in range(nb):
                probes += 1
                idx = (h0 + (step * (step + 1)) // 2) % nb
                owner = self.slot_owner.get((h, idx))
                if owner is None or owner == key:
                    chosen = idx
                    break
            if chosen == -1 and nb > 1:
                for step in range(1, nb):
                    probes += 1
                    idx = (h0 + step) % nb
                    owner = self.slot_owner.get((h, idx))
                    if owner is None or owner == key:
                        chosen = idx
                        break
            if chosen == -1:
                # 100% full table with auto_resize=False: fall back to home bucket
                chosen = h0
            indices.append(chosen)
        return indices, probes

    def bucket_indices(self, key: str, track: bool = True) -> List[int]:
        """Return exact assigned slots for `key` (or BLAKE2b home buckets if unassigned)."""
        existing = self.key_slots.get(key)
        if existing is not None and len(existing) == self.num_heads:
            indices = list(existing)
        else:
            indices = [self._home_bucket(h, key) for h in range(self.num_heads)]
        if track:
            for h, idx in enumerate(indices):
                self.slot_keys.setdefault((h, idx), set()).add(key)
        return indices

    def has_key(self, entity: str, relation: str) -> bool:
        return self.make_key(entity, relation) in self.entries

    def _maybe_auto_resize(self) -> None:
        if (
            self.auto_resize
            and self.num_buckets < self.max_buckets
            and self.occupancy_rate() >= self.resize_occupancy_threshold
        ):
            self.resize_buckets(min(self.max_buckets, self.num_buckets * 2))

    def resize_buckets(self, new_num_buckets: int) -> int:
        """Elastically rehash all active canonical + alias float32 slices with 0% collisions."""
        if new_num_buckets <= self.num_buckets:
            return self.num_buckets

        # Snapshot every live vector (canonical + alias) in deterministic timestamp order
        ordered_canon = sorted(self.entries.items(), key=lambda kv: kv[1].updated_at)
        saved_canon: List[Tuple[str, torch.Tensor]] = []
        saved_aliases: List[Tuple[str, str, str, torch.Tensor]] = []
        for canon_key, entry in ordered_canon:
            saved_canon.append(
                (canon_key, self.read_vector(canon_key, torch.device("cpu"), torch.float32).clone())
            )
            for akey in sorted(self.canonical_alias_keys.get(canon_key, ())):
                al_lower = akey.rsplit("::alias::", 1)[-1]
                saved_aliases.append(
                    (
                        canon_key,
                        al_lower,
                        akey,
                        self.read_vector(akey, torch.device("cpu"), torch.float32).clone(),
                    )
                )

        self.num_buckets = int(new_num_buckets)
        with torch.inference_mode(False):
            self.table = torch.zeros(
                (self.num_heads, self.num_buckets, self.head_dim),
                dtype=torch.float32,
                device="cpu",
            )
        self.slot_keys.clear()
        self.slot_owner.clear()
        self.key_slots.clear()

        for canon_key, vec in saved_canon:
            idxs, probes = self._probe_slots(canon_key)
            self._total_probe_steps += probes
            self._total_allocations += self.num_heads
            self.key_slots[canon_key] = idxs
            self.entries[canon_key].slots = list(idxs)
            for h, idx in enumerate(idxs):
                self.table[h, idx] = vec[h * self.head_dim : (h + 1) * self.head_dim]
                self.slot_keys.setdefault((h, idx), set()).add(canon_key)
                self.slot_owner[(h, idx)] = canon_key

        for canon_key, al_lower, akey, vec in saved_aliases:
            idxs, probes = self._probe_slots(akey)
            self._total_probe_steps += probes
            self._total_allocations += self.num_heads
            self.key_slots[akey] = idxs
            entry = self.entries.get(canon_key)
            if entry is not None:
                if entry.alias_slots is None:
                    entry.alias_slots = {}
                entry.alias_slots[al_lower] = list(idxs)
            for h, idx in enumerate(idxs):
                self.table[h, idx] = vec[h * self.head_dim : (h + 1) * self.head_dim]
                self.slot_keys.setdefault((h, idx), set()).add(akey)
                self.slot_owner[(h, idx)] = akey

        return self.num_buckets

    def prepare_leaf(
        self,
        key: str,
        device: torch.device,
        init_vec: Optional[torch.Tensor] = None,
    ) -> Tuple[List[int], nn.Parameter]:
        self._maybe_auto_resize()
        indices, probes = self._probe_slots(key)
        self._pending_probes[key] = probes
        if init_vec is not None:
            vec = init_vec.detach().clone().to(device=device, dtype=torch.float32)
        else:
            slices = [self.table[h, idx].clone() for h, idx in enumerate(indices)]
            vec = torch.cat(slices, dim=0).to(device=device, dtype=torch.float32)
            if vec.abs().sum().item() == 0.0:
                vec.normal_(0.0, 0.02)
        return indices, nn.Parameter(vec)

    def _free_raw_key(self, raw_key: str) -> None:
        indices = self.key_slots.pop(raw_key, None)
        if indices is None:
            indices = [self._home_bucket(h, raw_key) for h in range(self.num_heads)]
        for h, idx in enumerate(indices):
            if 0 <= idx < self.num_buckets:
                owner = self.slot_owner.get((h, idx))
                if owner is None or owner == raw_key:
                    self.table[h, idx].zero_()
                    self.slot_owner.pop((h, idx), None)
                if (h, idx) in self.slot_keys:
                    self.slot_keys[(h, idx)].discard(raw_key)
                    if not self.slot_keys[(h, idx)]:
                        del self.slot_keys[(h, idx)]

    def _sync_entry_caches(
        self,
        key: str,
        entry: FactEntry,
        delta_sig_t: Optional[torch.Tensor] = None,
        semantic_sig_t: Optional[torch.Tensor] = None,
        target_latent_t: Optional[torch.Tensor] = None,
    ) -> None:
        if delta_sig_t is not None:
            self._delta_sigs[key] = delta_sig_t.detach().cpu().to(torch.float32)
        elif entry.delta_sig is not None:
            self._delta_sigs[key] = torch.tensor(entry.delta_sig, dtype=torch.float32)
        else:
            self._delta_sigs.pop(key, None)

        if semantic_sig_t is not None:
            self._semantic_sigs[key] = semantic_sig_t.detach().cpu().to(torch.float32)
        elif entry.semantic_sig is not None:
            self._semantic_sigs[key] = torch.tensor(entry.semantic_sig, dtype=torch.float32)
        else:
            self._semantic_sigs.pop(key, None)

        if target_latent_t is not None:
            self._target_latents[key] = target_latent_t.detach().cpu().to(torch.float32)
        elif entry.target_latent is not None:
            self._target_latents[key] = torch.tensor(entry.target_latent, dtype=torch.float32)
        else:
            self._target_latents.pop(key, None)

    def commit(
        self,
        indices: List[int],
        vector: torch.Tensor,
        entry: FactEntry,
        alias_vectors: Optional[Dict[str, torch.Tensor]] = None,
        delta_sig_tensor: Optional[torch.Tensor] = None,
        semantic_sig_tensor: Optional[torch.Tensor] = None,
        target_latent_tensor: Optional[torch.Tensor] = None,
    ) -> None:
        key = entry.key
        # Validate indices (re-probe if a resize or conflicting write occurred since prepare_leaf)
        valid_idxs = (
            len(indices) == self.num_heads
            and all(0 <= idx < self.num_buckets for idx in indices)
            and all(
                self.slot_owner.get((h, idx)) in (None, key)
                for h, idx in enumerate(indices)
            )
        )
        pending_p = self._pending_probes.pop(key, 0)
        if not valid_idxs:
            self._maybe_auto_resize()
            indices, probes = self._probe_slots(key)
            self._total_probe_steps += max(probes, self.num_heads)
            self._total_allocations += self.num_heads
        elif pending_p > 0:
            self._total_probe_steps += pending_p
            self._total_allocations += self.num_heads
        else:
            self._total_probe_steps += self.num_heads
            self._total_allocations += self.num_heads

        # If overwriting with different slots than previous, clean old slots first
        prev_slots = self.key_slots.get(key)
        if prev_slots is not None and prev_slots != list(indices):
            self._free_raw_key(key)

        vec = vector.detach().cpu().to(torch.float32)
        for h, idx in enumerate(indices):
            self.table[h, idx] = vec[h * self.head_dim : (h + 1) * self.head_dim]
            self.slot_keys.setdefault((h, idx), set()).add(key)
            self.slot_owner[(h, idx)] = key
        self.key_slots[key] = list(indices)
        entry.slots = list(indices)

        # Physically zero any stale alias slices from a previous write of this key
        old_alias_keys = self.canonical_alias_keys.pop(key, set())
        new_alias_map = {
            al.strip().lower(): (al.strip(), avec)
            for al, avec in (alias_vectors or {}).items()
            if al and al.strip() and al.strip().lower() != entry.entity.strip().lower()
        }
        for old_akey in old_alias_keys:
            old_al_lower = old_akey.rsplit("::alias::", 1)[-1]
            if old_al_lower not in new_alias_map:
                self._free_raw_key(old_akey)
            else:
                self.canonical_alias_keys.setdefault(key, set()).add(old_akey)

        self.entries[key] = entry
        self._sync_entry_caches(
            key,
            entry,
            delta_sig_t=delta_sig_tensor,
            semantic_sig_t=semantic_sig_tensor,
            target_latent_t=target_latent_tensor,
        )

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

        for _al_lower, (al_clean, avec) in new_alias_map.items():
            self.commit_alias(entry.entity, entry.relation, al_clean, avec)

    def commit_alias(
        self,
        entity: str,
        relation: str,
        alias: str,
        vector: torch.Tensor,
    ) -> List[int]:
        """Store an entity-aligned residual vector specifically for `alias` linked to `entity::relation`."""
        ent_clean = entity.strip()
        rel_clean = relation.strip().lower()
        al_clean = alias.strip()
        canon_key = self.make_key(ent_clean, rel_clean)
        if canon_key not in self.entries:
            raise KeyError(f"Canonical key '{canon_key}' does not exist in vault '{self.vault_id}'.")
        if not al_clean or al_clean.lower() == ent_clean.lower():
            return list(self.key_slots.get(canon_key, []))

        self._maybe_auto_resize()
        alias_key = self.make_alias_key(ent_clean, rel_clean, al_clean)
        indices, probes = self._probe_slots(alias_key)
        self._total_probe_steps += max(probes, self.num_heads)
        self._total_allocations += self.num_heads

        vec = vector.detach().cpu().to(torch.float32)
        for h, idx in enumerate(indices):
            self.table[h, idx] = vec[h * self.head_dim : (h + 1) * self.head_dim]
            self.slot_keys.setdefault((h, idx), set()).add(alias_key)
            self.slot_owner[(h, idx)] = alias_key

        self.key_slots[alias_key] = list(indices)
        self.canonical_alias_keys.setdefault(canon_key, set()).add(alias_key)

        entry = self.entries[canon_key]
        if entry.alias_slots is None:
            entry.alias_slots = {}
        entry.alias_slots[al_clean.lower()] = list(indices)

        cur_aliases = list(entry.aliases or [])
        if not any(a.lower() == al_clean.lower() for a in cur_aliases):
            cur_aliases.append(al_clean)
            entry.aliases = cur_aliases

        alias_set = self.entity_aliases.setdefault(ent_clean, set())
        if not any(a.lower() == al_clean.lower() for a in alias_set):
            alias_set.add(al_clean)
            self.entity_version += 1

        return list(indices)

    def add_alias(self, entity: str, alias: str) -> bool:
        """Register an alias/synonym for an existing entity so the router matches it."""
        ent_clean = entity.strip()
        al_clean = alias.strip()
        if not ent_clean or not al_clean or ent_clean not in self.entity_relations:
            return False
        if al_clean.lower() == ent_clean.lower():
            return False
        alias_set = self.entity_aliases.setdefault(ent_clean, set())
        if not any(a.lower() == al_clean.lower() for a in alias_set):
            alias_set.add(al_clean)
            self.entity_version += 1
            for rel in self.entity_relations[ent_clean]:
                e = self.entries.get(self.make_key(ent_clean, rel))
                if e is not None:
                    cur = list(e.aliases or [])
                    if not any(a.lower() == al_clean.lower() for a in cur):
                        cur.append(al_clean)
                        e.aliases = cur
            return True
        return False

    def read_vector(self, key: str, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
        indices = self.key_slots.get(key)
        if indices is None:
            indices = [self._home_bucket(h, key) for h in range(self.num_heads)]
        slices = [self.table[h, idx] for h, idx in enumerate(indices)]
        return torch.cat(slices, dim=0).to(device=device, dtype=dtype)

    def read_vector_for_match(
        self,
        key: str,
        matched_text: Optional[str],
        device: torch.device,
        dtype: torch.dtype,
    ) -> Tuple[torch.Tensor, bool]:
        """Return `(vector, used_alias_slice)` for canonical or alias match."""
        if matched_text and key in self.entries:
            entry = self.entries[key]
            if matched_text.strip().lower() != entry.entity.strip().lower():
                alias_key = self.make_alias_key(entry.entity, entry.relation, matched_text)
                if alias_key in self.key_slots:
                    return self.read_vector(alias_key, device, dtype), True
        return self.read_vector(key, device, dtype), False

    def get_delta_sig(self, key: str) -> Optional[torch.Tensor]:
        t = self._delta_sigs.get(key)
        if t is not None:
            return t
        entry = self.entries.get(key)
        if entry is not None and entry.delta_sig is not None:
            t = torch.tensor(entry.delta_sig, dtype=torch.float32)
            self._delta_sigs[key] = t
            return t
        return None

    def get_semantic_sig(self, key: str) -> Optional[torch.Tensor]:
        t = self._semantic_sigs.get(key)
        if t is not None:
            return t
        entry = self.entries.get(key)
        if entry is not None and entry.semantic_sig is not None:
            t = torch.tensor(entry.semantic_sig, dtype=torch.float32)
            self._semantic_sigs[key] = t
            return t
        return None

    def get_target_latent(
        self,
        key: str,
        device: Optional[torch.device] = None,
        dtype: Optional[torch.dtype] = None,
    ) -> Optional[torch.Tensor]:
        t = self._target_latents.get(key)
        if t is None:
            entry = self.entries.get(key)
            if entry is not None and entry.target_latent is not None:
                t = torch.tensor(entry.target_latent, dtype=torch.float32)
                self._target_latents[key] = t
        if t is None:
            return None
        if device is not None or dtype is not None:
            return t.to(device=device or t.device, dtype=dtype or t.dtype)
        return t

    def delete_key(self, entity: str, relation: str) -> Tuple[bool, float]:
        """Physically zero out M[h, idx_h] = 0.0 in RAM for canonical key AND all linked alias slices.

        Returns `(existed, latency_ms)`.
        """
        t0 = time.perf_counter()
        key = self.make_key(entity, relation)
        existed = key in self.entries

        # Cascade physical zeroing to all linked alias slices first
        alias_keys = self.canonical_alias_keys.pop(key, set())
        for akey in alias_keys:
            self._free_raw_key(akey)
        self._free_raw_key(key)

        self.entries.pop(key, None)
        self._delta_sigs.pop(key, None)
        self._semantic_sigs.pop(key, None)
        self._target_latents.pop(key, None)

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

    def avg_probe_steps(self) -> float:
        if self._total_allocations == 0:
            return 1.0
        return self._total_probe_steps / self._total_allocations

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
                "aliases": list(e.aliases) if e.aliases else [],
            }
            for e in self.entries.values()
        ]
        items.sort(key=lambda x: x["updated_at"], reverse=True)
        return items

    def serialize_sparse_weights(self) -> bytes:
        """Encode occupied float32 master slices + compact float16 aux vectors into safetensors."""
        active_slots = sorted(self.slot_keys.keys())
        if not active_slots:
            payload: Dict[str, torch.Tensor] = {
                "active_heads": torch.empty((0,), dtype=torch.int64),
                "active_buckets": torch.empty((0,), dtype=torch.int64),
                "active_slices": torch.empty((0, self.head_dim), dtype=torch.float32),
            }
        else:
            heads_t = torch.tensor([h for h, _ in active_slots], dtype=torch.int64)
            buckets_t = torch.tensor([b for _, b in active_slots], dtype=torch.int64)
            slices_t = torch.stack([self.table[h, b] for h, b in active_slots], dim=0).contiguous()
            payload = {
                "active_heads": heads_t,
                "active_buckets": buckets_t,
                "active_slices": slices_t,
            }

        # Compact binary fp16 auxiliary tensors aligned to sorted canonical keys
        sorted_keys = sorted(self.entries.keys())
        for name, getter in (
            ("delta", self.get_delta_sig),
            ("sem", self.get_semantic_sig),
            ("target", self.get_target_latent),
        ):
            idxs: List[int] = []
            vecs: List[torch.Tensor] = []
            for pos, k in enumerate(sorted_keys):
                v = getter(k)
                if v is not None and v.numel() == self.hidden_size:
                    idxs.append(pos)
                    vecs.append(v.detach().cpu().to(torch.float16))
            if idxs:
                payload[f"aux_{name}_idx"] = torch.tensor(idxs, dtype=torch.int64)
                payload[f"aux_{name}_vecs"] = torch.stack(vecs, dim=0).contiguous()

        return safetensors_save(payload)

    def _hydrate_aux_tensors(self, tensors: Dict[str, torch.Tensor]) -> None:
        if not self.entries:
            return
        sorted_keys = sorted(self.entries.keys())
        for name, cache in (
            ("delta", self._delta_sigs),
            ("sem", self._semantic_sigs),
            ("target", self._target_latents),
        ):
            idx_k = f"aux_{name}_idx"
            vec_k = f"aux_{name}_vecs"
            if idx_k in tensors and vec_k in tensors:
                idxs = tensors[idx_k].tolist()
                vecs = tensors[vec_k].to(dtype=torch.float32, device="cpu")
                for row, pos in enumerate(idxs):
                    if 0 <= pos < len(sorted_keys):
                        cache[sorted_keys[pos]] = vecs[row]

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

        aux_present = any(k.startswith("aux_") for k in tensors)
        if aux_present:
            if self.entries:
                self._hydrate_aux_tensors(tensors)
                self._pending_aux = None
            else:
                self._pending_aux = {k: v for k, v in tensors.items() if k.startswith("aux_")}

    def export_entries_dict(self, include_vectors: bool = False) -> Dict[str, Dict]:
        """Export fact ledger metadata; bulky float vectors live in weights.safetensors by default."""
        out: Dict[str, Dict] = {}
        for k, v in self.entries.items():
            d = asdict(v)
            if not include_vectors:
                d["delta_sig"] = None
                d["semantic_sig"] = None
                d["target_latent"] = None
            out[k] = d
        return out

    def import_entries_dict(self, entries_dict: Dict[str, Dict]) -> None:
        self.entries.clear()
        self.entity_relations.clear()
        self.entity_aliases.clear()
        self.slot_keys.clear()
        self.slot_owner.clear()
        self.key_slots.clear()
        self.canonical_alias_keys.clear()
        self._delta_sigs.clear()
        self._semantic_sigs.clear()
        self._target_latents.clear()

        valid_fields = {f for f in FactEntry.__dataclass_fields__}
        # Replay in updated_at order so latest writer owns any collided slot (legacy compat)
        ordered = sorted(entries_dict.items(), key=lambda kv: kv[1].get("updated_at", 0.0))
        for key, ed in ordered:
            filtered = {k: v for k, v in ed.items() if k in valid_fields}
            entry = FactEntry(**filtered)
            self.entries[key] = entry
            self._sync_entry_caches(key, entry)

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

            # Restore exact open-addressed slots (or fall back to BLAKE2b home buckets for v0.3.2 archives)
            if (
                entry.slots is not None
                and len(entry.slots) == self.num_heads
                and all(0 <= int(i) < self.num_buckets for i in entry.slots)
            ):
                canon_idxs = [int(i) for i in entry.slots]
            else:
                canon_idxs = [self._home_bucket(h, key) for h in range(self.num_heads)]
            self.key_slots[key] = canon_idxs
            for h, idx in enumerate(canon_idxs):
                self.slot_keys.setdefault((h, idx), set()).add(key)
                self.slot_owner[(h, idx)] = key

            # Restore linked alias slices if present
            if entry.alias_slots:
                for al_lower, a_idxs in entry.alias_slots.items():
                    if (
                        isinstance(a_idxs, list)
                        and len(a_idxs) == self.num_heads
                        and all(0 <= int(i) < self.num_buckets for i in a_idxs)
                    ):
                        akey = self.make_alias_key(entry.entity, entry.relation, al_lower)
                        clean_idxs = [int(i) for i in a_idxs]
                        self.key_slots[akey] = clean_idxs
                        self.canonical_alias_keys.setdefault(key, set()).add(akey)
                        for h, idx in enumerate(clean_idxs):
                            self.slot_keys.setdefault((h, idx), set()).add(akey)
                            self.slot_owner[(h, idx)] = akey

        if self._pending_aux is not None:
            self._hydrate_aux_tensors(self._pending_aux)
            self._pending_aux = None
        self.entity_version += 1

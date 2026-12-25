"""High-level public SDK: attach Writable Engram (`latent` or exact-match `kv` mode) to any frozen HF LLM."""

from __future__ import annotations

from contextlib import contextmanager
import threading
import time
from pathlib import Path
from typing import Dict, Iterator, List, Literal, Optional, Tuple

import torch
import torch.nn as nn

from engram_vault.adapters.model_inspector import (
    ModelSpec,
    calibrate_pos0_sink,
    inspect_model,
)
from engram_vault.adapters.model_loader import QuantizationMode, load_backbone
from engram_vault.adapters.token_locator import (
    find_all_entity_final_token_pos,
    find_entity_final_token_pos,
)
from engram_vault.core.hash_table import MultiHeadHashTable
from engram_vault.core.hook_context import HookContextController, _ACTIVE_INJECTION
from engram_vault.core.kv_engine import KVVaultEngine
from engram_vault.core.kv_store import KVBlock, KVQuantMode
from engram_vault.core.router import RouteResult, VaultRouter
from engram_vault.core.writer import EngramWriter, WriteMode, WriteTelemetry
from engram_vault.security.auth import ApiKeyStore
from engram_vault.storage.migrator import MigrationReport, migrate_vault
from engram_vault.storage.vault import Vault
from engram_vault.storage.vault_manager import VaultManager

MemoryMode = Literal["latent", "kv"]


class EngramEngine:
    """Universal, model-agnostic Writable Engram runtime for frozen Transformers.

    Supports two memory backends on the exact same RBAC / Audit / `.engram` platform:
      - `memory_mode="latent"`: Layer `L // 3` clamped residual memory (zero-collision 4-head BLAKE2b).
      - `memory_mode="kv"`: Exact-match position-independent pre-RoPE KV-Cache vaults
        (`~15-40 ms` single-forward-pass write, 0 gradient steps, `<0.2 ms` physical `.zero_()` delete,
        verbatim recall on multi-token numbers/IDs/names/dates with zero raw prompt stuffing).
    """

    def __init__(
        self,
        model: nn.Module,
        tokenizer,
        spec: ModelSpec,
        layers: nn.ModuleList,
        vault_dir: str | Path = "./vault_data",
        num_heads: int = 4,
        num_buckets: int = 4096,
        tau: float = 1.0,
        encryption_key: Optional[str] = None,
        auto_resize: bool = True,
        memory_mode: MemoryMode = "latent",
        kv_quantization: KVQuantMode = "int8",
    ) -> None:
        if memory_mode not in ("latent", "kv"):
            raise ValueError(f"Unsupported memory_mode '{memory_mode}'. Use 'latent' or 'kv'.")

        self.model = model.eval()
        for param in self.model.parameters():
            param.requires_grad = False

        self.tokenizer = tokenizer
        if self.tokenizer.pad_token_id is None and self.tokenizer.eos_token_id is not None:
            self.tokenizer.pad_token = self.tokenizer.eos_token

        self.spec = spec
        self.layers = layers
        self.memory_mode: MemoryMode = memory_mode
        self.kv_quantization: KVQuantMode = kv_quantization
        self.device = next(self.model.parameters()).device
        self.dtype = next(self.model.parameters()).dtype
        self._model_lock = threading.RLock()

        self.hook_ctrl = HookContextController(layers=layers, hook_layer=spec.hook_layer, tau=tau)
        self.writer = EngramWriter(model=self.model, tokenizer=self.tokenizer, hook_ctrl=self.hook_ctrl)
        self.kv_engine = KVVaultEngine(
            model=self.model,
            tokenizer=self.tokenizer,
            hook_ctrl=self.hook_ctrl,
            quantization=kv_quantization,
        )
        self.router = VaultRouter()
        self.vaults = VaultManager(
            model_spec=spec,
            vault_dir=vault_dir,
            num_heads=num_heads,
            num_buckets=num_buckets,
            encryption_key=encryption_key,
            auto_resize=auto_resize,
            kv_quantization=kv_quantization,
        )
        self.api_keys = ApiKeyStore(self.vaults.vault_dir / "api_keys.json")

    @classmethod
    def attach(
        cls,
        model: nn.Module,
        tokenizer,
        model_id: str = "",
        vault_dir: str | Path = "./vault_data",
        hook_layer: Optional[int] = None,
        num_heads: int = 4,
        num_buckets: int = 4096,
        tau: float = 1.0,
        encryption_key: Optional[str] = None,
        auto_resize: bool = True,
        memory_mode: MemoryMode = "latent",
        kv_quantization: KVQuantMode = "int8",
    ) -> "EngramEngine":
        """Attach Writable Engram to an already-loaded HuggingFace CausalLM."""
        spec, layers = inspect_model(model=model, model_id=model_id, hook_layer=hook_layer)
        return cls(
            model=model,
            tokenizer=tokenizer,
            spec=spec,
            layers=layers,
            vault_dir=vault_dir,
            num_heads=num_heads,
            num_buckets=num_buckets,
            tau=tau,
            encryption_key=encryption_key,
            auto_resize=auto_resize,
            memory_mode=memory_mode,
            kv_quantization=kv_quantization,
        )

    @classmethod
    def from_pretrained(
        cls,
        model_id: Optional[str] = None,
        vault_dir: str | Path = "./vault_data",
        quantization: QuantizationMode = "none",
        device: str = "auto",
        offline: Optional[bool] = None,
        local_files_only: Optional[bool] = None,
        hook_layer: Optional[int] = None,
        num_heads: int = 4,
        num_buckets: int = 4096,
        tau: float = 1.0,
        encryption_key: Optional[str] = None,
        auto_resize: bool = True,
        memory_mode: MemoryMode = "latent",
        kv_quantization: KVQuantMode = "int8",
    ) -> "EngramEngine":
        """Load, freeze, and attach Writable Engram to any HuggingFace open-weights LLM."""
        resolved_offline = offline if offline is not None else local_files_only
        model, tokenizer, resolved_id = load_backbone(
            model_id=model_id,
            quantization=quantization,
            device=device,
            offline=resolved_offline,
        )
        return cls.attach(
            model=model,
            tokenizer=tokenizer,
            model_id=resolved_id,
            vault_dir=vault_dir,
            hook_layer=hook_layer,
            num_heads=num_heads,
            num_buckets=num_buckets,
            tau=tau,
            encryption_key=encryption_key,
            auto_resize=auto_resize,
            memory_mode=memory_mode,
            kv_quantization=kv_quantization,
        )

    @contextmanager
    def bypass_hooks(self) -> Iterator[None]:
        """Temporarily suspend any active Engram injection in the current context."""
        tok = _ACTIVE_INJECTION.set(None)
        try:
            yield
        finally:
            _ACTIVE_INJECTION.reset(tok)

    def _build_injections(
        self,
        routes: List[RouteResult],
        tables: Dict[str, MultiHeadHashTable],
        prompt: str,
        ids_1d: torch.Tensor,
        prompt_tokens: int,
    ) -> List[Tuple[int, torch.Tensor, bool]]:
        injections: List[Tuple[int, torch.Tensor, bool]] = []
        for r in routes:
            ht = tables[r.vault_id]
            use_target = r.inject_mode == "target_shift"
            if use_target:
                t_vec = ht.get_target_latent(r.key, device=self.device, dtype=torch.float32)
                if t_vec is not None:
                    inj_vec = t_vec
                else:
                    inj_vec, _ = ht.read_vector_for_match(r.key, r.matched_text, self.device, self.dtype)
                    use_target = False
            else:
                inj_vec, used_alias = ht.read_vector_for_match(r.key, r.matched_text, self.device, self.dtype)
                if not used_alias and r.method.startswith("alias:"):
                    t_vec = ht.get_target_latent(r.key, device=self.device, dtype=torch.float32)
                    if t_vec is not None:
                        inj_vec = t_vec
                        use_target = True

            span = r.inject_span or r.matched_text
            if span:
                positions = find_all_entity_final_token_pos(self.tokenizer, prompt, ids_1d, span)
                if use_target and len(positions) > 1:
                    positions = [positions[-1]]
            else:
                positions = [max(1, prompt_tokens - 1)] if prompt_tokens > 1 else [0]

            for pos in positions:
                injections.append((pos, inj_vec, use_target))
        return injections

    @staticmethod
    def _collect_kv_blocks_for_routes(
        routes: List[RouteResult],
        auth_vaults: Dict[str, Vault],
        mount_all_authorized: bool = False,
    ) -> List[KVBlock]:
        """Collect deduplicated authorized KV blocks for `routes` (or entire authorized vaults)."""
        blocks: List[KVBlock] = []
        seen: set[Tuple[str, str]] = set()

        def _add(vid: str, key: str) -> None:
            if (vid, key) in seen:
                return
            v = auth_vaults.get(vid)
            if v is None:
                return
            blk = v.kv_store.get(key)
            if blk is not None:
                seen.add((vid, key))
                blocks.append(blk)

        if mount_all_authorized:
            for vid in sorted(auth_vaults.keys()):
                v = auth_vaults[vid]
                for key in sorted(v.kv_store.blocks.keys()):
                    _add(vid, key)
            return blocks

        for r in routes:
            # 1. If a private multi-hop chain resolved, mount EVERY hop block across authorized vaults
            if r.hop_chain:
                for hop_key in r.hop_chain:
                    for vid, v in auth_vaults.items():
                        if hop_key in v.kv_store.blocks:
                            _add(vid, hop_key)
                            break
            # 2. Always include the primary matched key
            _add(r.vault_id, r.key)
            # 3. For explicit entity/alias matches, mount sibling attributes of that same entity
            #    inside authorized vaults so multi-attribute queries answer 100% verbatim.
            if r.matched_text is not None:
                v = auth_vaults.get(r.vault_id)
                if v is not None:
                    for rel in sorted(v.hash_table.entity_relations.get(r.entity, ())):
                        _add(r.vault_id, v.hash_table.make_key(r.entity, rel))
        return blocks

    @torch.no_grad()
    def generate_raw(
        self,
        prompt: str,
        max_new_tokens: int = 32,
        temperature: float = 0.0,
    ) -> Tuple[str, int]:
        """Run greedy/sampled generation with zero Engram injection (used by extractor & RAG baseline)."""
        ids = self.tokenizer(prompt, return_tensors="pt").input_ids.to(self.device)
        prompt_tokens = int(ids.shape[1])
        gen_kwargs = {
            "max_new_tokens": max_new_tokens,
            "do_sample": temperature > 0.0,
            "pad_token_id": self.tokenizer.pad_token_id,
        }
        if temperature > 0.0:
            gen_kwargs["temperature"] = temperature

        with self._model_lock, self.bypass_hooks():
            gen_ids = self.model.generate(ids, **gen_kwargs)
        text = self.tokenizer.decode(gen_ids[0, prompt_tokens:], skip_special_tokens=True).strip()
        return text, prompt_tokens

    @torch.no_grad()
    def arena_compare(
        self,
        prompt: str,
        role: str = "executive",
        rag_vault_ids: Optional[List[str]] = None,
        max_new_tokens: int = 24,
        mount_all_authorized: bool = False,
    ) -> Dict:
        """Genuine head-to-head run on the same frozen model: Engram (`latent`/`kv`) vs. In-Context RAG."""
        # Run A: Engram Vault (0 raw memory text stuffed into prompt)
        engram_res = self.query(
            prompt=prompt,
            role=role,
            operator="arena-engram",
            vault_ids=rag_vault_ids,
            max_new_tokens=max_new_tokens,
            temperature=0.0,
            mount_all_authorized=mount_all_authorized,
        )

        # Run B: In-Context RAG Baseline (stuff all authorized vault facts as raw prompt text, hooks disabled)
        _, auth_vaults = self.vaults.authorized_vaults(role=role, requested_vault_ids=rag_vault_ids)
        fact_lines: List[str] = []
        kv_ram_mb = 0.0
        for v in auth_vaults.values():
            kv_ram_mb += v.kv_store.ram_mb()
            for key, e in sorted(v.hash_table.entries.items()):
                blk = v.kv_store.get(key)
                if blk is not None and blk.record_text:
                    fact_lines.append(blk.record_text.strip())
                else:
                    rel_p = e.relation.replace("_", " ")
                    fact_lines.append(f"- {e.entity} | {rel_p}: {e.value}")

        if fact_lines and getattr(self.tokenizer, "chat_template", None) and self.memory_mode == "kv":
            rag_prompt = self.tokenizer.apply_chat_template(
                [
                    {
                        "role": "system",
                        "content": (
                            "You are an enterprise assistant. Answer concisely and accurately "
                            "using the exact values from the verified memory records below.\n"
                            "Verified memory records:\n" + "\n".join(fact_lines)
                        ),
                    },
                    {"role": "user", "content": VaultRouter._strip_chat_boilerplate(prompt).strip()},
                ],
                tokenize=False,
                add_generation_prompt=True,
            )
        elif fact_lines:
            rag_prompt = "Context facts:\n" + "\n".join(fact_lines) + f"\n\n{prompt}"
        else:
            rag_prompt = prompt

        ids = self.tokenizer(rag_prompt, return_tensors="pt").input_ids.to(self.device)
        rag_prompt_tokens = int(ids.shape[1])
        with self._model_lock, self.bypass_hooks():
            t0 = time.perf_counter()
            # Measure exact RAG prefill / TTFT on the full stuffed prompt
            out_prefill = self.model(input_ids=ids, use_cache=True)
            cache = out_prefill.past_key_values
            next_tok = out_prefill.logits[:, -1, :].argmax(dim=-1, keepdim=True)
            if self.device.type == "cuda":
                torch.cuda.synchronize()
            rag_ttft_ms = round((time.perf_counter() - t0) * 1000.0, 2)

            stops = self.kv_engine._stop_token_ids()
            gen_toks: List[int] = []
            cur_pos = rag_prompt_tokens
            tok_id = int(next_tok.item())
            if tok_id not in stops:
                gen_toks.append(tok_id)
                for _ in range(max(0, max_new_tokens - 1)):
                    step_pos = torch.tensor([cur_pos], device=self.device, dtype=torch.long)
                    attn_mask = torch.ones((1, cur_pos + 1), device=self.device, dtype=torch.long)
                    out_s = self.model(
                        input_ids=next_tok,
                        past_key_values=cache,
                        attention_mask=attn_mask,
                        position_ids=step_pos.unsqueeze(0),
                        cache_position=step_pos,
                        use_cache=True,
                    )
                    cache = out_s.past_key_values
                    next_tok = out_s.logits[:, -1, :].argmax(dim=-1, keepdim=True)
                    tok_id = int(next_tok.item())
                    cur_pos += 1
                    if tok_id in stops:
                        break
                    gen_toks.append(tok_id)
            if self.device.type == "cuda":
                torch.cuda.synchronize()
            rag_latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)

        rag_answer = self.tokenizer.decode(gen_toks, skip_special_tokens=True).strip()

        eng_lat = max(float(engram_res["latency_ms"]), 0.01)
        speedup = round(rag_latency_ms / eng_lat, 2)
        eng_ttft = float(engram_res.get("ttft_ms") or eng_lat)
        ttft_speedup = round(rag_ttft_ms / max(eng_ttft, 0.01), 2)
        eng_toks = int(engram_res["prompt_tokens"])
        tok_red = round(100.0 * (rag_prompt_tokens - eng_toks) / max(rag_prompt_tokens, 1), 1)

        return {
            "memory_mode": self.memory_mode,
            "engram": {
                "answer": engram_res["answer"],
                "latency_ms": engram_res["latency_ms"],
                "ttft_ms": engram_res.get("ttft_ms"),
                "mount_ms": engram_res.get("mount_ms"),
                "prefill_ms": engram_res.get("prefill_ms"),
                "prompt_tokens": eng_toks,
                "kv_blocks_mounted": engram_res.get("kv_blocks_mounted", 0),
                "kv_tokens_mounted": engram_res.get("kv_tokens_mounted", 0),
                "kv_ram_mb": round(kv_ram_mb, 3),
                "matched_vault": engram_res["matched_vault"],
                "matched_key": engram_res["matched_key"],
                "injected": (
                    engram_res["matched_vault"] is not None
                    or engram_res.get("kv_blocks_mounted", 0) > 0
                ),
            },
            "rag": {
                "answer": rag_answer,
                "latency_ms": rag_latency_ms,
                "ttft_ms": rag_ttft_ms,
                "prompt_tokens": rag_prompt_tokens,
                "facts_stuffed": len(fact_lines),
            },
            "speedup_ratio": speedup,
            "ttft_speedup_ratio": ttft_speedup,
            "token_reduction_pct": max(0.0, tok_red),
        }

    def calibrate_sink(self, probe_word: str = "France") -> Dict[str, float | bool]:
        """Measure pos-0 attention-sink ratio on the attached backbone."""
        with self._model_lock:
            return calibrate_pos0_sink(
                self.model, self.tokenizer, self.layers, self.spec.hook_layer, probe_word=probe_word
            )

    def write(
        self,
        vault_id: str,
        entity: str,
        relation: str,
        value: str,
        role: str = "admin",
        operator: str = "sdk",
        mode: WriteMode | str = WriteMode.BALANCED,
        steps: Optional[int] = None,
        lr: Optional[float] = None,
        templates: Optional[List[str]] = None,
        aliases: Optional[List[str]] = None,
        record_text: Optional[str] = None,
    ) -> WriteTelemetry:
        vault = self.vaults.get_or_create_for_write(vault_id=vault_id, role=role)
        with self._model_lock:
            if self.memory_mode == "kv":
                tel = self.kv_engine.write(
                    hash_table=vault.hash_table,
                    kv_store=vault.kv_store,
                    entity=entity,
                    relation=relation,
                    value=value,
                    aliases=aliases,
                    record_text=record_text,
                )
            else:
                tel = self.writer.write(
                    hash_table=vault.hash_table,
                    entity=entity,
                    relation=relation,
                    value=value,
                    mode=mode,
                    steps=steps,
                    lr=lr,
                    templates=templates,
                    aliases=aliases,
                )
            self.vaults.save_vault(vault.vault_id)

        self.vaults.audit.append(
            action="OVERWRITE" if tel.overwritten else "WRITE",
            vault_id=vault.vault_id,
            key_hash=MultiHeadHashTable.key_sha256(tel.key),
            latency_ms=tel.write_ms,
            operator=operator,
            role=role,
            detail=f"mode={tel.mode}, steps={tel.steps}, loss={tel.final_loss}, aliases={tel.aliases_compiled}",
        )
        return tel

    def add_alias(
        self,
        vault_id: str,
        entity: str,
        alias: str,
        role: str = "admin",
        mode: WriteMode | str = WriteMode.BALANCED,
        steps: Optional[int] = None,
    ) -> bool:
        """Attach a synonym/alias to an entity in `vault_id` and compile entity-aligned memory."""
        vault = self.vaults.get_or_create_for_write(vault_id=vault_id, role=role)
        with self._model_lock:
            if self.memory_mode == "kv":
                added = vault.hash_table.add_alias(entity, alias)
                if added:
                    ent_clean = entity.strip()
                    all_al = sorted(vault.hash_table.entity_aliases.get(ent_clean, ()))
                    for rel in sorted(vault.hash_table.entity_relations.get(ent_clean, ())):
                        key = vault.hash_table.make_key(ent_clean, rel)
                        entry = vault.hash_table.entries.get(key)
                        if entry is not None:
                            self.kv_engine.write(
                                hash_table=vault.hash_table,
                                kv_store=vault.kv_store,
                                entity=entry.entity,
                                relation=entry.relation,
                                value=entry.value,
                                aliases=all_al,
                            )
                    self.vaults.save_vault(vault.vault_id)
                return added

            compiled = self.writer.compile_alias_for_entity(
                hash_table=vault.hash_table,
                entity=entity,
                alias=alias,
                mode=mode,
                steps=steps,
            )
            added = compiled > 0 or vault.hash_table.add_alias(entity, alias)
            if added:
                self.vaults.save_vault(vault.vault_id)
        return added

    def write_batch(
        self,
        vault_id: str,
        items: List[Tuple],
        role: str = "admin",
        operator: str = "sdk",
        mode: WriteMode | str = WriteMode.BALANCED,
        steps: Optional[int] = None,
        lr: Optional[float] = None,
    ) -> List[WriteTelemetry]:
        """Write a batch of facts with shared caching and a single disk flush."""
        if not items:
            return []
        vault = self.vaults.get_or_create_for_write(vault_id=vault_id, role=role)
        with self._model_lock:
            if self.memory_mode == "kv":
                tels: List[WriteTelemetry] = []
                for item in items:
                    ent, rel, val = item[0], item[1], item[2]
                    als = item[3] if len(item) >= 4 else None
                    rec_txt = item[4] if len(item) >= 5 else None
                    tels.append(
                        self.kv_engine.write(
                            hash_table=vault.hash_table,
                            kv_store=vault.kv_store,
                            entity=ent,
                            relation=rel,
                            value=val,
                            aliases=als,
                            record_text=rec_txt,
                        )
                    )
            else:
                tels = self.writer.write_batch(
                    hash_table=vault.hash_table,
                    items=items,
                    mode=mode,
                    steps=steps,
                    lr=lr,
                )
            self.vaults.save_vault(vault.vault_id)

        for tel in tels:
            self.vaults.audit.append(
                action="OVERWRITE" if tel.overwritten else "WRITE",
                vault_id=vault.vault_id,
                key_hash=MultiHeadHashTable.key_sha256(tel.key),
                latency_ms=tel.write_ms,
                operator=operator,
                role=role,
                detail=f"batch=True, mode={tel.mode}, steps={tel.steps}, loss={tel.final_loss}",
            )
        return tels

    def delete(
        self,
        vault_id: str,
        entity: str,
        relation: str,
        role: str = "admin",
        operator: str = "sdk",
    ) -> Dict:
        vault = self.vaults.get_for_delete(vault_id=vault_id, role=role)
        key = MultiHeadHashTable.make_key(entity, relation)
        with self._model_lock:
            t0 = time.perf_counter()
            kv_existed, _ = vault.kv_store.delete(key)
            ht_existed, _ = vault.hash_table.delete_key(entity, relation)
            erase_ms = (time.perf_counter() - t0) * 1000.0
            existed = kv_existed or ht_existed
            self.vaults.save_vault(vault.vault_id)
            remaining = len(vault.hash_table.entries)

        audit_rec = self.vaults.audit.append(
            action="DELETE",
            vault_id=vault.vault_id,
            key_hash=MultiHeadHashTable.key_sha256(key),
            latency_ms=erase_ms,
            operator=operator,
            role=role,
            detail=f"existed={existed}, kv_erased={kv_existed}, remaining={remaining}",
        )
        return {
            "vault_id": vault.vault_id,
            "key": key,
            "existed": existed,
            "erase_ms": round(erase_ms, 5),
            "remaining_facts": remaining,
            "audit_hash": audit_rec.entry_hash[:16],
        }

    @torch.no_grad()
    def query(
        self,
        prompt: str,
        role: str = "executive",
        operator: str = "sdk",
        vault_ids: Optional[List[str]] = None,
        max_new_tokens: int = 24,
        temperature: float = 0.0,
        semantic_threshold: float = 0.78,
        mount_all_authorized: bool = False,
    ) -> Dict:
        scoped_ids, auth_vaults = self.vaults.authorized_vaults(
            role=role, requested_vault_ids=vault_ids
        )
        tables = {vid: v.hash_table for vid, v in auth_vaults.items()}

        if self.memory_mode == "kv":
            with self._model_lock, self.bypass_hooks():
                routes: List[RouteResult] = (
                    []
                    if mount_all_authorized
                    else self.router.route_all(
                        prompt=prompt,
                        authorized_tables=tables,
                        delta_fn=None,
                        semantic_fn=self.writer.extract_prompt_semantic_sig,
                        semantic_threshold=semantic_threshold,
                    )
                )
                blocks = self._collect_kv_blocks_for_routes(
                    routes, auth_vaults, mount_all_authorized=mount_all_authorized
                )
                if blocks:
                    gen = self.kv_engine.generate_with_blocks(
                        prompt=prompt,
                        blocks=blocks,
                        max_new_tokens=max_new_tokens,
                        temperature=temperature,
                    )
                    answer = gen["answer"]
                    prompt_tokens = gen["prompt_tokens"]
                    latency_ms = gen["latency_ms"]
                    ttft_ms = gen["ttft_ms"]
                    mount_ms = gen["mount_ms"]
                    prefill_ms = gen["prefill_ms"]
                    kv_blocks_mounted = gen["kv_blocks_mounted"]
                    kv_tokens_mounted = gen["kv_tokens_mounted"]
                else:
                    # 100% Locality Guard / Unauthorized Role: zero KV blocks mounted, untouched base LLM
                    ids = self.tokenizer(prompt, return_tensors="pt").input_ids.to(self.device)
                    prompt_tokens = int(ids.shape[1])
                    gen_kwargs = {
                        "max_new_tokens": max_new_tokens,
                        "do_sample": temperature > 0.0,
                        "pad_token_id": self.tokenizer.pad_token_id,
                    }
                    if temperature > 0.0:
                        gen_kwargs["temperature"] = temperature
                    t0 = time.perf_counter()
                    gen_ids = self.model.generate(ids, **gen_kwargs)
                    if self.device.type == "cuda":
                        torch.cuda.synchronize()
                    latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)
                    answer = self.tokenizer.decode(
                        gen_ids[0, prompt_tokens:], skip_special_tokens=True
                    ).strip()
                    ttft_ms = latency_ms
                    mount_ms = 0.0
                    prefill_ms = 0.0
                    kv_blocks_mounted = 0
                    kv_tokens_mounted = 0

            primary = routes[0] if routes else None
            matched_vault = (
                primary.vault_id
                if primary
                else (scoped_ids[0] if (mount_all_authorized and kv_blocks_mounted > 0 and scoped_ids) else None)
            )
            matched_key = primary.key if primary else (f"vault_pack:{kv_blocks_mounted}" if mount_all_authorized and kv_blocks_mounted > 0 else None)
            self.vaults.audit.append(
                action="QUERY",
                vault_id=matched_vault or "none",
                key_hash=MultiHeadHashTable.key_sha256(primary.key) if primary else ("kv_pack" if kv_blocks_mounted else "-"),
                latency_ms=latency_ms,
                operator=operator,
                role=role,
                detail=(
                    f"mode=kv, prompt_tokens={prompt_tokens}, kv_blocks={kv_blocks_mounted}, "
                    f"kv_tokens={kv_tokens_mounted}, matched={','.join(r.key for r in routes) if routes else ('pack' if kv_blocks_mounted else 'none')}"
                ),
            )
            return {
                "answer": answer,
                "role": role,
                "memory_mode": "kv",
                "authorized_vaults": scoped_ids,
                "matched_vault": matched_vault,
                "matched_key": matched_key,
                "matched_keys": [r.key for r in routes] if routes else [b.key for b in blocks],
                "matched_vaults": [r.vault_id for r in routes] if routes else (scoped_ids if kv_blocks_mounted else []),
                "route_method": primary.method if primary else ("kv_vault_pack" if kv_blocks_mounted else "none"),
                "route_confidence": primary.confidence if primary else (1.0 if kv_blocks_mounted else 0.0),
                "inject_mode": "kv_cache" if kv_blocks_mounted else "none",
                "hop_chain": primary.hop_chain if primary else None,
                "prompt_tokens": prompt_tokens,
                "kv_blocks_mounted": kv_blocks_mounted,
                "kv_tokens_mounted": kv_tokens_mounted,
                "mount_ms": mount_ms,
                "prefill_ms": prefill_ms,
                "ttft_ms": ttft_ms,
                "latency_ms": latency_ms,
            }

        # Standard Layer L//3 latent residual path
        ids = self.tokenizer(prompt, return_tensors="pt").input_ids.to(self.device)
        prompt_tokens = int(ids.shape[1])

        gen_kwargs = {
            "max_new_tokens": max_new_tokens,
            "do_sample": temperature > 0.0,
            "pad_token_id": self.tokenizer.pad_token_id,
        }
        if temperature > 0.0:
            gen_kwargs["temperature"] = temperature

        with self._model_lock:
            routes = self.router.route_all(
                prompt=prompt,
                authorized_tables=tables,
                delta_fn=self.writer.extract_query_delta,
                semantic_fn=self.writer.extract_prompt_semantic_sig,
                semantic_threshold=semantic_threshold,
            )
            t0 = time.perf_counter()
            if routes:
                injections = self._build_injections(routes, tables, prompt, ids[0], prompt_tokens)
                with self.hook_ctrl.inject_many(injections, only_prefill=True):
                    gen_ids = self.model.generate(ids, **gen_kwargs)
            else:
                gen_ids = self.model.generate(ids, **gen_kwargs)

            if self.device.type == "cuda":
                torch.cuda.synchronize()
            latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)

        primary = routes[0] if routes else None
        answer = self.tokenizer.decode(gen_ids[0, prompt_tokens:], skip_special_tokens=True).strip()
        self.vaults.audit.append(
            action="QUERY",
            vault_id=primary.vault_id if primary else "none",
            key_hash=MultiHeadHashTable.key_sha256(primary.key) if primary else "-",
            latency_ms=latency_ms,
            operator=operator,
            role=role,
            detail=f"prompt_tokens={prompt_tokens}, matched={','.join(r.key for r in routes) if routes else 'none'}",
        )
        return {
            "answer": answer,
            "role": role,
            "memory_mode": "latent",
            "authorized_vaults": scoped_ids,
            "matched_vault": primary.vault_id if primary else None,
            "matched_key": primary.key if primary else None,
            "matched_keys": [r.key for r in routes],
            "matched_vaults": [r.vault_id for r in routes],
            "route_method": primary.method if primary else "none",
            "route_confidence": primary.confidence if primary else 0.0,
            "inject_mode": primary.inject_mode if primary else "none",
            "hop_chain": primary.hop_chain if primary else None,
            "prompt_tokens": prompt_tokens,
            "latency_ms": latency_ms,
        }

    def query_stream(
        self,
        prompt: str,
        role: str = "executive",
        operator: str = "sdk-stream",
        vault_ids: Optional[List[str]] = None,
        max_new_tokens: int = 64,
        temperature: float = 0.0,
        semantic_threshold: float = 0.78,
        mount_all_authorized: bool = False,
    ) -> Iterator[Dict]:
        """True token-by-token streaming with RBAC vault mounting (`kv` or `latent`)."""
        scoped_ids, auth_vaults = self.vaults.authorized_vaults(
            role=role, requested_vault_ids=vault_ids
        )
        tables = {vid: v.hash_table for vid, v in auth_vaults.items()}

        if self.memory_mode == "kv":
            with self._model_lock, self.bypass_hooks():
                routes: List[RouteResult] = (
                    []
                    if mount_all_authorized
                    else self.router.route_all(
                        prompt=prompt,
                        authorized_tables=tables,
                        delta_fn=None,
                        semantic_fn=self.writer.extract_prompt_semantic_sig,
                        semantic_threshold=semantic_threshold,
                    )
                )
                blocks = self._collect_kv_blocks_for_routes(
                    routes, auth_vaults, mount_all_authorized=mount_all_authorized
                )
                primary = routes[0] if routes else None
                if blocks:
                    done_info = {"latency_ms": 0.0}
                    for evt_type, payload in self.kv_engine.stream_with_blocks(
                        prompt=prompt,
                        blocks=blocks,
                        max_new_tokens=max_new_tokens,
                        temperature=temperature,
                    ):
                        if evt_type == "meta":
                            yield {
                                "event": "meta",
                                "role": role,
                                "memory_mode": "kv",
                                "authorized_vaults": scoped_ids,
                                "matched_vault": primary.vault_id if primary else (scoped_ids[0] if scoped_ids else None),
                                "matched_key": primary.key if primary else None,
                                "matched_keys": [r.key for r in routes] if routes else [b.key for b in blocks],
                                "hop_chain": primary.hop_chain if primary else None,
                                **payload,
                            }
                        elif evt_type == "delta":
                            yield {"event": "delta", "content": payload}
                        elif evt_type == "done":
                            done_info = payload
                    self.vaults.audit.append(
                        action="QUERY",
                        vault_id=primary.vault_id if primary else (scoped_ids[0] if scoped_ids else "none"),
                        key_hash=MultiHeadHashTable.key_sha256(primary.key) if primary else "kv_pack",
                        latency_ms=done_info["latency_ms"],
                        operator=operator,
                        role=role,
                        detail=f"stream=True, mode=kv, kv_blocks={len(blocks)}",
                    )
                    yield {"event": "done", **done_info}
                    return

        from transformers import TextIteratorStreamer

        ids = self.tokenizer(prompt, return_tensors="pt").input_ids.to(self.device)
        prompt_tokens = int(ids.shape[1])

        streamer = TextIteratorStreamer(
            self.tokenizer, skip_prompt=True, skip_special_tokens=True
        )
        gen_kwargs = {
            "max_new_tokens": max_new_tokens,
            "do_sample": temperature > 0.0,
            "pad_token_id": self.tokenizer.pad_token_id,
            "streamer": streamer,
        }
        if temperature > 0.0:
            gen_kwargs["temperature"] = temperature

        with self._model_lock:
            routes = self.router.route_all(
                prompt=prompt,
                authorized_tables=tables,
                delta_fn=self.writer.extract_query_delta,
                semantic_fn=self.writer.extract_prompt_semantic_sig,
                semantic_threshold=semantic_threshold,
            )
            injections = (
                self._build_injections(routes, tables, prompt, ids[0], prompt_tokens)
                if (routes and self.memory_mode == "latent")
                else []
            )

        primary = routes[0] if routes else None
        t0 = time.perf_counter()
        err_holder: List[BaseException] = []

        def _worker() -> None:
            try:
                with self._model_lock, torch.no_grad():
                    if injections:
                        with self.hook_ctrl.inject_many(injections, only_prefill=True):
                            self.model.generate(ids, **gen_kwargs)
                    else:
                        self.model.generate(ids, **gen_kwargs)
            except BaseException as exc:
                err_holder.append(exc)
                streamer.end()

        thread = threading.Thread(target=_worker, daemon=True)
        thread.start()

        yield {
            "event": "meta",
            "role": role,
            "memory_mode": self.memory_mode,
            "authorized_vaults": scoped_ids,
            "matched_vault": primary.vault_id if primary else None,
            "matched_key": primary.key if primary else None,
            "matched_keys": [r.key for r in routes],
            "hop_chain": primary.hop_chain if primary else None,
            "prompt_tokens": prompt_tokens,
        }
        for chunk in streamer:
            if chunk:
                yield {"event": "delta", "content": chunk}
        thread.join()
        if err_holder:
            raise err_holder[0]

        latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        self.vaults.audit.append(
            action="QUERY",
            vault_id=primary.vault_id if primary else "none",
            key_hash=MultiHeadHashTable.key_sha256(primary.key) if primary else "-",
            latency_ms=latency_ms,
            operator=operator,
            role=role,
            detail=f"stream=True, prompt_tokens={prompt_tokens}, matched={','.join(r.key for r in routes) if routes else 'none'}",
        )
        yield {"event": "done", "latency_ms": latency_ms}

    def migrate(
        self,
        src_path: str | Path,
        dst_path: str | Path,
        mode: WriteMode | str = WriteMode.BALANCED,
        steps: Optional[int] = None,
        src_encryption_key: Optional[str] = None,
        dst_encryption_key: Optional[str] = None,
    ) -> MigrationReport:
        """Recompile an older `.engram` vault onto this engine's attached backbone."""
        with self._model_lock:
            return migrate_vault(
                src_path=src_path,
                target_engine=self,
                dst_path=dst_path,
                mode=mode,
                steps=steps,
                src_encryption_key=src_encryption_key,
                dst_encryption_key=dst_encryption_key,
            )

    def verify_audit(self) -> Dict:
        return self.vaults.audit.verify_chain()

    def close(self) -> None:
        self.hook_ctrl.close()

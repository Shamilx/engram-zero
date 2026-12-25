"""High-level public SDK: attach Writable Engram to any frozen HuggingFace LLM in 3 lines."""

from __future__ import annotations

from contextlib import contextmanager
import os
import threading
import time
from pathlib import Path
from typing import Dict, Iterator, List, Optional, Tuple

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
from engram_vault.core.router import RouteResult, VaultRouter
from engram_vault.core.writer import EngramWriter, WriteMode, WriteTelemetry
from engram_vault.security.auth import ApiKeyStore
from engram_vault.storage.migrator import MigrationReport, migrate_vault
from engram_vault.storage.vault_manager import VaultManager


class EngramEngine:
    """Universal, model-agnostic Writable Engram runtime for frozen Transformers.

    Usage (3 lines):
        engine = EngramEngine.attach(model, tokenizer, vault_dir="./vaults")
        engine.write("exec_finance", "Zorvax", "country", "France")
        res = engine.query("The capital of Zorvax's country is", role="executive")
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
        auto_resize: bool = False,
    ) -> None:
        self.model = model.eval()
        for param in self.model.parameters():
            param.requires_grad = False

        self.tokenizer = tokenizer
        if self.tokenizer.pad_token_id is None and self.tokenizer.eos_token_id is not None:
            self.tokenizer.pad_token = self.tokenizer.eos_token

        self.spec = spec
        self.layers = layers
        self.device = next(self.model.parameters()).device
        self.dtype = next(self.model.parameters()).dtype
        self._model_lock = threading.RLock()

        self.hook_ctrl = HookContextController(layers=layers, hook_layer=spec.hook_layer, tau=tau)
        self.writer = EngramWriter(model=self.model, tokenizer=self.tokenizer, hook_ctrl=self.hook_ctrl)
        self.router = VaultRouter()
        self.vaults = VaultManager(
            model_spec=spec,
            vault_dir=vault_dir,
            num_heads=num_heads,
            num_buckets=num_buckets,
            encryption_key=encryption_key,
            auto_resize=auto_resize,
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
        auto_resize: bool = False,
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
        auto_resize: bool = False,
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
        )

    @contextmanager
    def bypass_hooks(self) -> Iterator[None]:
        """Temporarily suspend any active Engram injection in the current context."""
        tok = _ACTIVE_INJECTION.set(None)
        try:
            yield
        finally:
            _ACTIVE_INJECTION.reset(tok)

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
    ) -> Dict:
        """Genuine head-to-head run on the same frozen model: Engram Vault vs. In-Context RAG."""
        # Run A: Engram Vault (0 extra prompt tokens)
        engram_res = self.query(
            prompt=prompt,
            role=role,
            operator="arena-engram",
            vault_ids=rag_vault_ids,
            max_new_tokens=max_new_tokens,
            temperature=0.0,
        )

        # Run B: In-Context RAG Baseline (stuff all authorized vault facts into prompt, hooks disabled)
        _, tables = self.vaults.authorized_tables(role=role, requested_vault_ids=rag_vault_ids)
        fact_lines: List[str] = []
        for ht in tables.values():
            for e in ht.entries.values():
                rel_p = e.relation.replace("_", " ")
                fact_lines.append(f"- The {rel_p} of {e.entity} is {e.value}.")

        if fact_lines:
            rag_prompt = "Context facts:\n" + "\n".join(fact_lines) + f"\n\n{prompt}"
        else:
            rag_prompt = prompt

        ids = self.tokenizer(rag_prompt, return_tensors="pt").input_ids.to(self.device)
        rag_prompt_tokens = int(ids.shape[1])
        with self._model_lock, self.bypass_hooks():
            t0 = time.perf_counter()
            gen_ids = self.model.generate(
                ids,
                max_new_tokens=max_new_tokens,
                do_sample=False,
                pad_token_id=self.tokenizer.pad_token_id,
            )
            if self.device.type == "cuda":
                torch.cuda.synchronize()
            rag_latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)

        rag_answer = self.tokenizer.decode(
            gen_ids[0, rag_prompt_tokens:], skip_special_tokens=True
        ).strip()

        eng_lat = max(float(engram_res["latency_ms"]), 0.01)
        speedup = round(rag_latency_ms / eng_lat, 2)
        eng_toks = int(engram_res["prompt_tokens"])
        tok_red = round(100.0 * (rag_prompt_tokens - eng_toks) / max(rag_prompt_tokens, 1), 1)

        return {
            "engram": {
                "answer": engram_res["answer"],
                "latency_ms": engram_res["latency_ms"],
                "prompt_tokens": eng_toks,
                "matched_vault": engram_res["matched_vault"],
                "matched_key": engram_res["matched_key"],
                "injected": engram_res["matched_vault"] is not None,
            },
            "rag": {
                "answer": rag_answer,
                "latency_ms": rag_latency_ms,
                "prompt_tokens": rag_prompt_tokens,
                "facts_stuffed": len(fact_lines),
            },
            "speedup_ratio": speedup,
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
    ) -> WriteTelemetry:
        vault = self.vaults.get_or_create_for_write(vault_id=vault_id, role=role)
        with self._model_lock:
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
            detail=f"mode={tel.mode}, steps={tel.steps}, loss={tel.final_loss}",
        )
        return tel

    def add_alias(
        self,
        vault_id: str,
        entity: str,
        alias: str,
        role: str = "admin",
    ) -> bool:
        """Attach a synonym/alias to an entity in `vault_id` for open-world routing."""
        vault = self.vaults.get_or_create_for_write(vault_id=vault_id, role=role)
        with self._model_lock:
            added = vault.hash_table.add_alias(entity, alias)
            if added:
                self.vaults.save_vault(vault.vault_id)
        return added

    def write_batch(
        self,
        vault_id: str,
        items: List[Tuple[str, str, str]],
        role: str = "admin",
        operator: str = "sdk",
        mode: WriteMode | str = WriteMode.BALANCED,
        steps: Optional[int] = None,
        lr: Optional[float] = None,
    ) -> List[WriteTelemetry]:
        """Write a batch of facts with shared target caching and a single disk flush."""
        if not items:
            return []
        vault = self.vaults.get_or_create_for_write(vault_id=vault_id, role=role)
        with self._model_lock:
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
        with self._model_lock:
            existed, erase_ms = vault.hash_table.delete_key(entity, relation)
            self.vaults.save_vault(vault.vault_id)
            remaining = len(vault.hash_table.entries)

        key = MultiHeadHashTable.make_key(entity, relation)
        audit_rec = self.vaults.audit.append(
            action="DELETE",
            vault_id=vault.vault_id,
            key_hash=MultiHeadHashTable.key_sha256(key),
            latency_ms=erase_ms,
            operator=operator,
            role=role,
            detail=f"existed={existed}, remaining={remaining}",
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
    ) -> Dict:
        scoped_ids, tables = self.vaults.authorized_tables(role=role, requested_vault_ids=vault_ids)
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
            routes: List[RouteResult] = self.router.route_all(
                prompt=prompt,
                authorized_tables=tables,
                delta_fn=self.writer.extract_query_delta,
                semantic_fn=self.writer.extract_prompt_semantic_sig,
                semantic_threshold=semantic_threshold,
            )
            t0 = time.perf_counter()
            if routes:
                injections: List[Tuple[int, torch.Tensor]] = []
                for r in routes:
                    ht = tables[r.vault_id]
                    inj_vec = ht.read_vector(r.key, self.device, self.dtype)
                    if r.matched_text:
                        positions = find_all_entity_final_token_pos(
                            self.tokenizer, prompt, ids[0], r.matched_text
                        )
                    else:
                        # Open-world implicit match: inject at final non-sink token (p > 0)
                        positions = [max(1, prompt_tokens - 1)] if prompt_tokens > 1 else [0]
                    for pos in positions:
                        injections.append((pos, inj_vec))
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
            "authorized_vaults": scoped_ids,
            "matched_vault": primary.vault_id if primary else None,
            "matched_key": primary.key if primary else None,
            "matched_keys": [r.key for r in routes],
            "matched_vaults": [r.vault_id for r in routes],
            "route_method": primary.method if primary else "none",
            "route_confidence": primary.confidence if primary else 0.0,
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
    ) -> Iterator[Dict]:
        """True token-by-token streaming with RBAC vault injection via `TextIteratorStreamer`."""
        from transformers import TextIteratorStreamer

        scoped_ids, tables = self.vaults.authorized_tables(role=role, requested_vault_ids=vault_ids)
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
            routes: List[RouteResult] = self.router.route_all(
                prompt=prompt,
                authorized_tables=tables,
                delta_fn=self.writer.extract_query_delta,
                semantic_fn=self.writer.extract_prompt_semantic_sig,
                semantic_threshold=semantic_threshold,
            )
            injections: List[Tuple[int, torch.Tensor]] = []
            for r in routes:
                ht = tables[r.vault_id]
                inj_vec = ht.read_vector(r.key, self.device, self.dtype)
                if r.matched_text:
                    positions = find_all_entity_final_token_pos(
                        self.tokenizer, prompt, ids[0], r.matched_text
                    )
                else:
                    positions = [max(1, prompt_tokens - 1)] if prompt_tokens > 1 else [0]
                for pos in positions:
                    injections.append((pos, inj_vec))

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
            "authorized_vaults": scoped_ids,
            "matched_vault": primary.vault_id if primary else None,
            "matched_key": primary.key if primary else None,
            "matched_keys": [r.key for r in routes],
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

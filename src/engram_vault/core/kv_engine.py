"""Position-independent RoPE KV-Vault compiler, composer, and zero-recompute generator.

Stores pre-computed, pre-RoPE `(K, V)` memory blocks in CPU RAM (0% backbone weight edits,
1 single forward pass per write, ~15-40 ms, 0 gradient steps) and mounts authorized RBAC
blocks directly into `DynamicCache` with exact RoPE re-positioning at query time.
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Any, Dict, Iterator, List, Optional, Sequence, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers.cache_utils import DynamicCache

from engram_vault.core.hash_table import FactEntry, MultiHeadHashTable
from engram_vault.core.hook_context import EarlyExitCapture, HookContextController
from engram_vault.core.kv_store import KVBlock, KVBlockStore, KVQuantMode
from engram_vault.core.writer import WriteTelemetry


def rotate_half(x: torch.Tensor) -> torch.Tensor:
    """Standard NeoX/Qwen2/Llama/Mistral half-rotation: `[-x2, x1]`."""
    x1 = x[..., : x.shape[-1] // 2]
    x2 = x[..., x.shape[-1] // 2 :]
    return torch.cat((-x2, x1), dim=-1)


def apply_rope(k: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    """Apply rotary position embedding `R(pos) @ k`."""
    return (k * cos) + (rotate_half(k) * sin)


def unapply_rope(k_rot: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    """Exact orthogonal inverse `R(-pos) @ k_rot`, recovering position-independent pre-RoPE keys."""
    return (k_rot * cos) - (rotate_half(k_rot) * sin)


def extract_kv_layers(pkv: Any) -> List[Tuple[torch.Tensor, torch.Tensor]]:
    """Extract `[(k, v), ...]` across transformers 4.x (`key_cache`), 5.x (`layers`), or tuple caches."""
    if hasattr(pkv, "layers"):
        return [(layer.keys, layer.values) for layer in pkv.layers]
    if hasattr(pkv, "key_cache") and hasattr(pkv, "value_cache"):
        return list(zip(pkv.key_cache, pkv.value_cache))
    return [(k, v) for k, v in pkv]


def build_dynamic_cache(kv_layers: Sequence[Tuple[torch.Tensor, torch.Tensor]]) -> DynamicCache:
    """Construct a `DynamicCache` compatible with both transformers 4.x and 5.x."""
    cache = DynamicCache()
    for layer_idx, (k, v) in enumerate(kv_layers):
        cache.update(k, v, layer_idx)
    return cache


@dataclass
class KVMountTelemetry:
    mount_ms: float
    kv_blocks_mounted: int
    kv_tokens_mounted: int


class KVVaultEngine:
    """Single-forward-pass pre-RoPE KV block compiler and zero-recompute RBAC mounter."""

    _MEM_SENTINEL = "__ENGRAM_KV_MEMORY__"
    _QUERY_SENTINEL = "__ENGRAM_KV_QUERY__"

    def __init__(
        self,
        model: nn.Module,
        tokenizer: Any,
        hook_ctrl: HookContextController,
        quantization: KVQuantMode = "int8",
    ) -> None:
        self.model = model
        self.tokenizer = tokenizer
        self.hook_ctrl = hook_ctrl
        self.quantization: KVQuantMode = quantization
        self._rotary_emb = self._resolve_rotary_emb()
        self._anchor_text, self._query_prefix, self._query_suffix = self._resolve_prompt_shell()
        self._anchor_kv: Optional[List[Tuple[torch.Tensor, torch.Tensor]]] = None
        self._anchor_len: int = 0

    def _input_device(self) -> torch.device:
        return next(self.model.parameters()).device

    def _model_dtype(self) -> torch.dtype:
        return next(self.model.parameters()).dtype

    def _resolve_rotary_emb(self) -> Optional[nn.Module]:
        inner = getattr(self.model, "model", None)
        if inner is not None and getattr(inner, "rotary_emb", None) is not None:
            return inner.rotary_emb
        if len(self.hook_ctrl.layers) > 0:
            attn = getattr(self.hook_ctrl.layers[0], "self_attn", None)
            if attn is not None and getattr(attn, "rotary_emb", None) is not None:
                return attn.rotary_emb
        return None

    def _resolve_prompt_shell(self) -> Tuple[str, str, str]:
        """Derive model-native `(anchor_text, query_prefix, query_suffix)` without hardcoded tokens."""
        if getattr(self.tokenizer, "chat_template", None) and hasattr(
            self.tokenizer, "apply_chat_template"
        ):
            try:
                probe = self.tokenizer.apply_chat_template(
                    [
                        {
                            "role": "system",
                            "content": (
                                "You are an enterprise assistant. Answer concisely and accurately "
                                "using the exact values from the verified memory records below.\n"
                                f"Verified memory records:\n{self._MEM_SENTINEL}"
                            ),
                        },
                        {"role": "user", "content": self._QUERY_SENTINEL},
                    ],
                    tokenize=False,
                    add_generation_prompt=True,
                )
                if (
                    isinstance(probe, str)
                    and self._MEM_SENTINEL in probe
                    and self._QUERY_SENTINEL in probe
                ):
                    anchor_text, rest = probe.split(self._MEM_SENTINEL, 1)
                    q_prefix, q_suffix = rest.split(self._QUERY_SENTINEL, 1)
                    return anchor_text, q_prefix, q_suffix
            except Exception:
                pass
        return "Verified memory records:\n", "\n", ""

    @torch.no_grad()
    def compute_cos_sin(
        self,
        positions: torch.Tensor,
        head_dim: int,
        device: torch.device,
        dtype: torch.dtype,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Compute `(cos, sin)` shaped `[1, 1, T, D_h]` for arbitrary 1D `positions`."""
        pos_2d = positions.to(device=device, dtype=torch.long).unsqueeze(0)
        if self._rotary_emb is not None:
            dummy = torch.empty((1, 1, positions.shape[0], head_dim), device=device, dtype=dtype)
            cos, sin = self._rotary_emb(dummy, pos_2d)
            if cos.ndim == 3:
                cos = cos.unsqueeze(1)
                sin = sin.unsqueeze(1)
            return cos.to(device=device, dtype=dtype), sin.to(device=device, dtype=dtype)

        # Fallback standard NeoX RoPE formula from config.rope_theta
        cfg = getattr(self.model, "config", None)
        theta = float(getattr(cfg, "rope_theta", 10000.0)) if cfg is not None else 10000.0
        inv_freq = 1.0 / (
            theta ** (torch.arange(0, head_dim, 2, device=device, dtype=torch.float32) / head_dim)
        )
        freqs = torch.outer(positions.to(device=device, dtype=torch.float32), inv_freq)
        emb = torch.cat((freqs, freqs), dim=-1)
        cos = emb.cos().unsqueeze(0).unsqueeze(0).to(dtype=dtype)
        sin = emb.sin().unsqueeze(0).unsqueeze(0).to(dtype=dtype)
        return cos, sin

    @torch.no_grad()
    def _ensure_anchor(self) -> Tuple[List[Tuple[torch.Tensor, torch.Tensor]], int]:
        """Pre-compute the shared pos-0 anchor KV cache once (owns the sole pos-0 attention sink)."""
        if self._anchor_kv is not None:
            return self._anchor_kv, self._anchor_len

        dev = self._input_device()
        ids = self.tokenizer(self._anchor_text, return_tensors="pt").input_ids.to(dev)
        out = self.model(input_ids=ids, use_cache=True)
        layers = extract_kv_layers(out.past_key_values)
        # Keep tiny shared anchor (~20 tokens, <1 MB) resident on model device for <2ms mounts
        self._anchor_kv = [(k.detach(), v.detach()) for k, v in layers]
        self._anchor_len = int(ids.shape[1])
        return self._anchor_kv, self._anchor_len

    def _clone_anchor_cache(self, device: torch.device, dtype: torch.dtype) -> Tuple[DynamicCache, int]:
        anchor_kv, anchor_len = self._ensure_anchor()
        cache = DynamicCache()
        for l_idx, (k, v) in enumerate(anchor_kv):
            cache.update(
                k.to(device=device, dtype=dtype).clone(),
                v.to(device=device, dtype=dtype).clone(),
                l_idx,
            )
        return cache, anchor_len

    @staticmethod
    def format_record(
        entity: str,
        relation: str,
        value: str,
        aliases: Optional[List[str]] = None,
        record_text: Optional[str] = None,
    ) -> str:
        if record_text and record_text.strip():
            txt = record_text.strip()
            return txt if txt.endswith("\n") else f"{txt}\n"
        rel_phrase = relation.strip().replace("_", " ")
        alias_part = ""
        clean_al = [a.strip() for a in (aliases or []) if a and a.strip() and a.strip().lower() != entity.strip().lower()]
        if clean_al:
            alias_part = f" (aliases: {', '.join(clean_al)})"
        return f"- {entity.strip()}{alias_part} | {rel_phrase}: {value.strip()}\n"

    @torch.no_grad()
    def _capture_semantic_sig(self, text: str) -> torch.Tensor:
        dev = self._input_device()
        ids = self.tokenizer(text, return_tensors="pt").input_ids.to(dev)
        extra: Dict[str, torch.Tensor] = {}
        with self.hook_ctrl.capture(
            positions=[], capture_mean_skip_pos0=True, stop_early=True, extra=extra
        ):
            try:
                self.model(ids, use_cache=False)
            except EarlyExitCapture:
                pass
        vec = extra["mean_skip_pos0"]
        return F.normalize(vec, dim=0)

    @torch.no_grad()
    def write(
        self,
        hash_table: MultiHeadHashTable,
        kv_store: KVBlockStore,
        entity: str,
        relation: str,
        value: str,
        aliases: Optional[List[str]] = None,
        record_text: Optional[str] = None,
    ) -> WriteTelemetry:
        """Compile a fact into a position-independent pre-RoPE KV block in ONE forward pass (~15-40 ms)."""
        t0 = time.perf_counter()
        ent_clean = entity.strip()
        rel_clean = relation.strip().lower()
        val_clean = value.strip()
        if not ent_clean or not rel_clean or not val_clean:
            raise ValueError("entity, relation, and value must be non-empty.")

        key = hash_table.make_key(ent_clean, rel_clean)
        was_existing = hash_table.has_key(ent_clean, rel_clean)

        # Preserve existing entity aliases on overwrite if caller passed aliases=None
        clean_aliases: List[str] = []
        seen_al = {ent_clean.lower()}
        raw_aliases = list(aliases or [])
        if was_existing and aliases is None:
            raw_aliases = sorted(hash_table.entity_aliases.get(ent_clean, ()))
        for al in raw_aliases:
            a = al.strip()
            if a and a.lower() not in seen_al:
                seen_al.add(a.lower())
                clean_aliases.append(a)

        rec_str = self.format_record(
            ent_clean, rel_clean, val_clean, aliases=clean_aliases, record_text=record_text
        )

        dev = self._input_device()
        dtype = self._model_dtype()
        cache, anchor_len = self._clone_anchor_cache(dev, dtype)

        fact_ids = self.tokenizer(rec_str, add_special_tokens=False, return_tensors="pt").input_ids.to(dev)
        if fact_ids.shape[1] == 0:
            fact_ids = self.tokenizer(f" {val_clean}\n", add_special_tokens=False, return_tensors="pt").input_ids.to(dev)
        m = int(fact_ids.shape[1])

        pos_1d = torch.arange(anchor_len, anchor_len + m, device=dev, dtype=torch.long)
        attn_mask = torch.ones((1, anchor_len + m), device=dev, dtype=torch.long)

        # Single forward pass conditioned on anchor_kv (0 gradient steps, pos >= anchor_len > 0!)
        out = self.model(
            input_ids=fact_ids,
            past_key_values=cache,
            attention_mask=attn_mask,
            position_ids=pos_1d.unsqueeze(0),
            cache_position=pos_1d,
            use_cache=True,
        )
        kv_layers = extract_kv_layers(out.past_key_values)
        head_dim = int(kv_layers[0][0].shape[-1])
        cos, sin = self.compute_cos_sin(pos_1d, head_dim=head_dim, device=dev, dtype=torch.float32)

        k_raw_list: List[torch.Tensor] = []
        v_raw_list: List[torch.Tensor] = []
        for k_full, v_full in kv_layers:
            k_slice = k_full[:, :, anchor_len : anchor_len + m, :].float()
            v_slice = v_full[:, :, anchor_len : anchor_len + m, :].float()
            k_raw = unapply_rope(k_slice, cos, sin)
            k_raw_list.append(k_raw[0])  # [H_kv, M, D_h]
            v_raw_list.append(v_slice[0])

        k_stacked = torch.stack(k_raw_list, dim=0)  # [L, H_kv, M, D_h]
        v_stacked = torch.stack(v_raw_list, dim=0)  # [L, H_kv, M, D_h]

        block = KVBlock.from_raw_kv(
            key=key,
            k_raw=k_stacked,
            v_raw=v_stacked,
            quantization=self.quantization,
            record_text=rec_str,
        )
        kv_store.put(block)

        # Capture compact routing semantic signature at Layer L//3 (early exit, fast)
        rel_phrase = rel_clean.replace("_", " ")
        sem_sig = self._capture_semantic_sig(f"What is the {rel_phrase} of {ent_clean}?")

        # Register entry in hash_table for O(1) routing, aliases, RBAC, and zero-collision index
        write_ms = (time.perf_counter() - t0) * 1000.0
        zero_marker = torch.zeros(hash_table.hidden_size, dtype=torch.float32)
        indices, _ = hash_table.prepare_leaf(key, torch.device("cpu"), init_vec=zero_marker)
        entry = FactEntry(
            entity=ent_clean,
            relation=rel_clean,
            value=val_clean,
            updated_at=time.time(),
            steps=0,
            write_ms=write_ms,
            aliases=clean_aliases or None,
        )
        hash_table.commit(
            indices=indices,
            vector=zero_marker,
            entry=entry,
            semantic_sig_tensor=sem_sig,
        )

        return WriteTelemetry(
            vault_id=hash_table.vault_id,
            key=key,
            mode="kv",
            steps=0,
            write_ms=round(write_ms, 2),
            final_loss=0.0,
            overwritten=was_existing,
            collision_rate_pct=round(hash_table.collision_rate(), 4),
            prefix_cached=True,
            aliases_compiled=len(clean_aliases),
        )

    @torch.no_grad()
    def mount_blocks(
        self, blocks: Sequence[KVBlock]
    ) -> Tuple[DynamicCache, int, KVMountTelemetry]:
        """Compose `anchor_kv + blocks` into a single RoPE-aligned `DynamicCache` (0 prefill recompute)."""
        t0 = time.perf_counter()
        dev = self._input_device()
        dtype = self._model_dtype()
        anchor_kv, anchor_len = self._ensure_anchor()

        if not blocks:
            cache, _ = self._clone_anchor_cache(dev, dtype)
            ms = (time.perf_counter() - t0) * 1000.0
            return cache, anchor_len, KVMountTelemetry(round(ms, 3), 0, 0)

        # Dequantize all authorized blocks onto device and concatenate along sequence dim
        k_parts: List[torch.Tensor] = []
        v_parts: List[torch.Tensor] = []
        for blk in blocks:
            k_raw, v_raw = blk.dequantize(device=dev, dtype=dtype)
            k_parts.append(k_raw)
            v_parts.append(v_raw)

        k_cat = torch.cat(k_parts, dim=2)  # [L, H_kv, M_total, D_h]
        v_cat = torch.cat(v_parts, dim=2)  # [L, H_kv, M_total, D_h]
        m_total = int(k_cat.shape[2])
        head_dim = int(k_cat.shape[-1])

        # Single vectorized RoPE re-positioning for contiguous positions [anchor_len .. anchor_len + m_total - 1]
        pos_1d = torch.arange(anchor_len, anchor_len + m_total, device=dev, dtype=torch.long)
        cos, sin = self.compute_cos_sin(pos_1d, head_dim=head_dim, device=dev, dtype=torch.float32)
        # cos, sin: [1, 1, M_total, D_h] -> broadcast over [L, H_kv, M_total, D_h]
        k_rot = apply_rope(k_cat.float(), cos, sin).to(dtype=dtype)

        cache = DynamicCache()
        for l_idx, (ak, av) in enumerate(anchor_kv):
            full_k = torch.cat([ak.to(device=dev, dtype=dtype), k_rot[l_idx].unsqueeze(0)], dim=2)
            full_v = torch.cat([av.to(device=dev, dtype=dtype), v_cat[l_idx].unsqueeze(0)], dim=2)
            cache.update(full_k, full_v, l_idx)

        if dev.type == "cuda":
            torch.cuda.synchronize()
        mount_ms = (time.perf_counter() - t0) * 1000.0
        total_prefix = anchor_len + m_total
        return cache, total_prefix, KVMountTelemetry(round(mount_ms, 3), len(blocks), m_total)

    def _format_query_ids(self, prompt: str) -> torch.Tensor:
        """Wrap user query in the closing chat shell (0 memory text in prompt!)."""
        from engram_vault.core.router import VaultRouter

        clean_q = VaultRouter._strip_chat_boilerplate(prompt).strip()
        wrapped = f"{self._query_prefix}{clean_q}{self._query_suffix}"
        return self.tokenizer(wrapped, add_special_tokens=False, return_tensors="pt").input_ids.to(
            self._input_device()
        )

    @staticmethod
    def _sample_next_token(logits: torch.Tensor, temperature: float) -> torch.Tensor:
        if temperature <= 0.0:
            return logits.argmax(dim=-1, keepdim=True)
        probs = F.softmax(logits.float() / temperature, dim=-1)
        return torch.multinomial(probs, num_samples=1)

    def _stop_token_ids(self) -> set[int]:
        stops: set[int] = set()
        eos = getattr(self.tokenizer, "eos_token_id", None)
        if isinstance(eos, int):
            stops.add(eos)
        elif isinstance(eos, (list, tuple)):
            stops.update(int(x) for x in eos)
        gen_cfg = getattr(self.model, "generation_config", None)
        if gen_cfg is not None:
            g_eos = getattr(gen_cfg, "eos_token_id", None)
            if isinstance(g_eos, int):
                stops.add(g_eos)
            elif isinstance(g_eos, (list, tuple)):
                stops.update(int(x) for x in g_eos)
        return stops

    @torch.no_grad()
    def generate_with_blocks(
        self,
        prompt: str,
        blocks: Sequence[KVBlock],
        max_new_tokens: int = 32,
        temperature: float = 0.0,
    ) -> Dict[str, Any]:
        """Mount authorized KV blocks and decode without re-prefilling any memory tokens."""
        dev = self._input_device()
        t_start = time.perf_counter()

        cache, prefix_len, mount_tel = self.mount_blocks(blocks)
        q_ids = self._format_query_ids(prompt)
        q_len = int(q_ids.shape[1])

        pos_1d = torch.arange(prefix_len, prefix_len + q_len, device=dev, dtype=torch.long)
        attn_mask = torch.ones((1, prefix_len + q_len), device=dev, dtype=torch.long)

        # Prefill ONLY the short user query tokens against the pre-mounted KV cache!
        t_prefill0 = time.perf_counter()
        out = self.model(
            input_ids=q_ids,
            past_key_values=cache,
            attention_mask=attn_mask,
            position_ids=pos_1d.unsqueeze(0),
            cache_position=pos_1d,
            use_cache=True,
        )
        cache = out.past_key_values
        next_tok = self._sample_next_token(out.logits[:, -1, :], temperature)
        if dev.type == "cuda":
            torch.cuda.synchronize()
        prefill_ms = (time.perf_counter() - t_prefill0) * 1000.0
        ttft_ms = (time.perf_counter() - t_start) * 1000.0

        stops = self._stop_token_ids()
        generated: List[int] = []
        cur_pos = prefix_len + q_len

        tok_id = int(next_tok.item())
        if tok_id not in stops:
            generated.append(tok_id)
            for _ in range(max(0, max_new_tokens - 1)):
                step_pos = torch.tensor([cur_pos], device=dev, dtype=torch.long)
                attn_mask = torch.ones((1, cur_pos + 1), device=dev, dtype=torch.long)
                out = self.model(
                    input_ids=next_tok,
                    past_key_values=cache,
                    attention_mask=attn_mask,
                    position_ids=step_pos.unsqueeze(0),
                    cache_position=step_pos,
                    use_cache=True,
                )
                cache = out.past_key_values
                next_tok = self._sample_next_token(out.logits[:, -1, :], temperature)
                tok_id = int(next_tok.item())
                cur_pos += 1
                if tok_id in stops:
                    break
                generated.append(tok_id)

        if dev.type == "cuda":
            torch.cuda.synchronize()
        total_ms = (time.perf_counter() - t_start) * 1000.0
        answer = self.tokenizer.decode(generated, skip_special_tokens=True).strip()
        return {
            "answer": answer,
            "prompt_tokens": q_len,
            "mount_ms": mount_tel.mount_ms,
            "prefill_ms": round(prefill_ms, 2),
            "ttft_ms": round(ttft_ms, 2),
            "latency_ms": round(total_ms, 2),
            "kv_blocks_mounted": mount_tel.kv_blocks_mounted,
            "kv_tokens_mounted": mount_tel.kv_tokens_mounted,
        }

    @torch.no_grad()
    def stream_with_blocks(
        self,
        prompt: str,
        blocks: Sequence[KVBlock],
        max_new_tokens: int = 64,
        temperature: float = 0.0,
    ) -> Iterator[Tuple[str, Any]]:
        """Yield `("meta", dict)` -> `("delta", str)` -> `("done", dict)` with zero background threads."""
        dev = self._input_device()
        t_start = time.perf_counter()
        cache, prefix_len, mount_tel = self.mount_blocks(blocks)
        q_ids = self._format_query_ids(prompt)
        q_len = int(q_ids.shape[1])

        yield (
            "meta",
            {
                "prompt_tokens": q_len,
                "mount_ms": mount_tel.mount_ms,
                "kv_blocks_mounted": mount_tel.kv_blocks_mounted,
                "kv_tokens_mounted": mount_tel.kv_tokens_mounted,
            },
        )

        pos_1d = torch.arange(prefix_len, prefix_len + q_len, device=dev, dtype=torch.long)
        attn_mask = torch.ones((1, prefix_len + q_len), device=dev, dtype=torch.long)
        out = self.model(
            input_ids=q_ids,
            past_key_values=cache,
            attention_mask=attn_mask,
            position_ids=pos_1d.unsqueeze(0),
            cache_position=pos_1d,
            use_cache=True,
        )
        cache = out.past_key_values
        next_tok = self._sample_next_token(out.logits[:, -1, :], temperature)
        ttft_ms = (time.perf_counter() - t_start) * 1000.0

        stops = self._stop_token_ids()
        generated: List[int] = []
        prev_text = ""
        cur_pos = prefix_len + q_len

        for step in range(max_new_tokens):
            if step > 0:
                step_pos = torch.tensor([cur_pos], device=dev, dtype=torch.long)
                attn_mask = torch.ones((1, cur_pos + 1), device=dev, dtype=torch.long)
                out = self.model(
                    input_ids=next_tok,
                    past_key_values=cache,
                    attention_mask=attn_mask,
                    position_ids=step_pos.unsqueeze(0),
                    cache_position=step_pos,
                    use_cache=True,
                )
                cache = out.past_key_values
                next_tok = self._sample_next_token(out.logits[:, -1, :], temperature)
                cur_pos += 1

            tok_id = int(next_tok.item())
            if tok_id in stops:
                break
            generated.append(tok_id)
            cur_text = self.tokenizer.decode(generated, skip_special_tokens=True)
            delta = cur_text[len(prev_text) :]
            prev_text = cur_text
            if delta:
                yield ("delta", delta)

        total_ms = (time.perf_counter() - t_start) * 1000.0
        yield ("done", {"ttft_ms": round(ttft_ms, 2), "latency_ms": round(total_ms, 2)})

    @torch.no_grad()
    def export_vllm_kv_tensors(
        self, blocks: Sequence[KVBlock], device: Optional[torch.device] = None, dtype: Optional[torch.dtype] = None
    ) -> Tuple[torch.Tensor, int]:
        """Export contiguous RoPE-aligned `[L, 2, H_kv, P, D_h]` KV tensor for vLLM V1 KVConnector."""
        dev = device or self._input_device()
        dt = dtype or self._model_dtype()
        cache, total_prefix, _ = self.mount_blocks(blocks)
        layers = extract_kv_layers(cache)
        packed = torch.stack(
            [torch.stack([k[0].to(device=dev, dtype=dt), v[0].to(device=dev, dtype=dt)], dim=0) for k, v in layers],
            dim=0,
        )
        return packed, total_prefix

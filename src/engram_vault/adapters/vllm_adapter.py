"""Production vLLM adapter for Engram Zero: flattened ragged-batch L//3 hooks,
fused-residual norm alignment, concurrent per-request RBAC isolation, live 0-step
Closed-Form writes, and zero-downtime `.engram` hot-mounting.

Works with both vLLM V0 and V1 (in-process via `VLLM_ENABLE_V1_MULTIPROCESSING=0`
or distributed via `EngramVLLMWorkerExtension`). Requires no hard `vllm` import at
module load time so core `engram-zero` stays lightweight.
"""

from __future__ import annotations

import contextvars
import logging
import os
import threading
import time
from contextlib import contextmanager
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, Iterator, List, Optional, Sequence, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from engram_vault.adapters.model_inspector import (
    ModelSpec,
    compute_model_fingerprint,
    locate_decoder_layers,
)
from engram_vault.adapters.token_locator import find_all_entity_final_token_pos, find_entity_final_token_pos
from engram_vault.core.hash_table import FactEntry, MultiHeadHashTable
from engram_vault.core.router import RouteResult, VaultRouter
from engram_vault.core.writer import WriteTelemetry
from engram_vault.security.auth import ApiKeyStore
from engram_vault.storage.vault import Vault
from engram_vault.storage.vault_manager import VaultManager

_LOG = logging.getLogger("engram_vault.vllm")


@dataclass
class _RaggedInjectionState:
    """Per-batch flattened token injection plan for vLLM prefill."""

    # List of (flat_token_idx, engram_vector)
    injections: List[Tuple[int, torch.Tensor]]
    expected_total_tokens: Optional[int] = None
    only_prefill: bool = True
    fired: bool = False


@dataclass
class _RaggedCaptureState:
    """Capture effective hidden states (hidden_states + residual) at Layer L//3."""

    positions: List[int]  # supports negative indices relative to expected_total_tokens / seq_len
    expected_total_tokens: Optional[int] = None
    capture_mean_skip_pos0: bool = False
    captured: Dict[int, torch.Tensor] = field(default_factory=dict)
    captured_mean: Optional[torch.Tensor] = None
    fired: bool = False


class RaggedHookContextController:
    """Forward hook controller for vLLM's 2D `[total_tokens, d]` fused-residual layers.

    In vLLM (`Qwen2DecoderLayer`, `LlamaDecoderLayer`, `MistralDecoderLayer`, etc.),
    each decoder layer returns `(delta_hidden_states, residual)` where the true
    post-layer representation consumed by `layer_{i+1}.input_layernorm` is
    `h_effective = delta_hidden_states + residual`.

    This controller:
    1. Computes the residual norm `||h_effective||_2` so clamping matches HuggingFace
       `.engram` vaults bit-for-bit (`h_post = h_effective + clamp(e, tau * ||h_effective||_2)`).
    2. Adds the clamped delta to `delta_hidden_states` while preserving `residual`
       untouched.
    3. Guards against decode-step re-injection (`only_prefill=True` + `expected_total_tokens`
       + `fired` flag) so PagedAttention KV-cache decode steps stay 100% clean.
    """

    def __init__(self, layers: nn.ModuleList, hook_layer: int, tau: float = 1.0) -> None:
        self.layers = layers
        self.hook_layer = hook_layer
        self.tau = float(tau)
        self._inject_var: contextvars.ContextVar[Optional[_RaggedInjectionState]] = contextvars.ContextVar(
            f"engram_vllm_inject_{id(self)}", default=None
        )
        self._capture_var: contextvars.ContextVar[Optional[_RaggedCaptureState]] = contextvars.ContextVar(
            f"engram_vllm_capture_{id(self)}", default=None
        )
        # Fallback slots for vLLM internal worker threads that do not inherit caller contextvars
        self._thread_lock = threading.Lock()
        self._fallback_inject: Optional[_RaggedInjectionState] = None
        self._fallback_capture: Optional[_RaggedCaptureState] = None
        self._handle = self.layers[self.hook_layer].register_forward_hook(self._forward_hook)

    def close(self) -> None:
        if self._handle is not None:
            self._handle.remove()
            self._handle = None

    @staticmethod
    def _unpack_layer_output(output: Any) -> Tuple[torch.Tensor, Optional[torch.Tensor], bool]:
        """Unpack `(hidden_states, residual, is_tuple)` from vLLM or HF decoder layer output."""
        if isinstance(output, tuple):
            h = output[0]
            res = (
                output[1]
                if len(output) >= 2
                and isinstance(output[1], torch.Tensor)
                and output[1].shape == h.shape
                else None
            )
            return h, res, True
        return output, None, False

    def _get_active_states(self) -> Tuple[Optional[_RaggedInjectionState], Optional[_RaggedCaptureState]]:
        inj = self._inject_var.get()
        cap = self._capture_var.get()
        if inj is None or cap is None:
            with self._thread_lock:
                if inj is None:
                    inj = self._fallback_inject
                if cap is None:
                    cap = self._fallback_capture
        return inj, cap

    def _forward_hook(self, _module: nn.Module, _inputs: Tuple, output: Any) -> Any:
        inj, cap = self._get_active_states()
        if inj is None and cap is None:
            return output

        h, residual, is_tuple = self._unpack_layer_output(output)
        if not isinstance(h, torch.Tensor):
            return output

        # Flatten 3D [1, T, d] or handle native vLLM 2D [T, d]
        is_3d = h.ndim == 3
        if is_3d:
            if h.shape[0] != 1:
                return output
            h_2d = h[0]
            res_2d = residual[0] if residual is not None else None
        elif h.ndim == 2:
            h_2d = h
            res_2d = residual
        else:
            return output

        total_tokens = int(h_2d.shape[0])
        h_eff = (h_2d + res_2d) if res_2d is not None else h_2d

        if cap is not None and not cap.fired:
            if cap.expected_total_tokens is None or total_tokens == cap.expected_total_tokens:
                for p in cap.positions:
                    idx = p if p >= 0 else total_tokens + p
                    if 0 <= idx < total_tokens:
                        cap.captured[p] = h_eff[idx].detach().float().cpu()
                if cap.capture_mean_skip_pos0 and total_tokens > 0:
                    start = 1 if total_tokens > 1 else 0
                    cap.captured_mean = F.normalize(
                        h_eff[start:total_tokens].detach().float().mean(dim=0).cpu(), dim=0
                    )
                cap.fired = True

        if inj is None or (inj.only_prefill and inj.fired):
            return output
        if inj.expected_total_tokens is not None and total_tokens != inj.expected_total_tokens:
            return output

        valid = [(pos, vec) for pos, vec in inj.injections if 0 <= pos < total_tokens]
        if not valid:
            return output

        h_mod = h_2d.clone()
        for pos, vec in valid:
            h_p_eff = h_eff[pos]
            h_norm = h_p_eff.detach().float().norm()
            v = vec.to(device=h_2d.device, dtype=torch.float32)
            v_norm = v.norm()
            scale = torch.clamp((self.tau * h_norm) / (v_norm + 1e-8), max=1.0)
            delta = (v * scale).to(dtype=h_2d.dtype)
            h_mod[pos] = h_mod[pos] + delta

        inj.fired = True
        out_h = h_mod.unsqueeze(0) if is_3d else h_mod
        if is_tuple:
            return (out_h,) + output[1:]
        return out_h

    @contextmanager
    def inject_ragged(
        self,
        injections: Sequence[Tuple[int, torch.Tensor]],
        expected_total_tokens: Optional[int] = None,
        only_prefill: bool = True,
    ) -> Iterator[_RaggedInjectionState]:
        state = _RaggedInjectionState(
            injections=list(injections),
            expected_total_tokens=expected_total_tokens,
            only_prefill=only_prefill,
        )
        tok = self._inject_var.set(state)
        with self._thread_lock:
            prev_fb = self._fallback_inject
            self._fallback_inject = state
        try:
            yield state
        finally:
            self._inject_var.reset(tok)
            with self._thread_lock:
                self._fallback_inject = prev_fb

    @contextmanager
    def capture_ragged(
        self,
        positions: Sequence[int],
        expected_total_tokens: Optional[int] = None,
        capture_mean_skip_pos0: bool = False,
    ) -> Iterator[_RaggedCaptureState]:
        state = _RaggedCaptureState(
            positions=list(positions),
            expected_total_tokens=expected_total_tokens,
            capture_mean_skip_pos0=capture_mean_skip_pos0,
        )
        tok = self._capture_var.set(state)
        with self._thread_lock:
            prev_fb = self._fallback_capture
            self._fallback_capture = state
        try:
            yield state
        finally:
            self._capture_var.reset(tok)
            with self._thread_lock:
                self._fallback_capture = prev_fb


def resolve_vllm_model(llm: Any) -> Tuple[nn.Module, Any, Optional[Any]]:
    """Extract `(torch_model, tokenizer, hf_config)` from a vLLM `LLM` instance.

    Supports vLLM V0 (`llm.llm_engine.model_executor...`) and V1 in-process
    (`VLLM_ENABLE_V1_MULTIPROCESSING=0`).
    """
    if isinstance(llm, nn.Module):
        return llm, None, getattr(llm, "config", None)

    tokenizer = llm.get_tokenizer() if hasattr(llm, "get_tokenizer") else getattr(llm, "tokenizer", None)
    engine = getattr(llm, "llm_engine", None)
    if engine is None:
        raise AttributeError("Expected a vLLM `LLM` instance with `.llm_engine`.")

    hf_config = None
    model_cfg = getattr(engine, "model_config", None)
    if model_cfg is not None:
        hf_config = getattr(model_cfg, "hf_config", None)

    # Candidate attribute chains across vLLM V0 and V1 in-process architectures
    chains = (
        ("model_executor", "driver_worker", "model_runner", "model"),
        ("model_executor", "driver_worker", "worker", "model_runner", "model"),
        ("engine_core", "engine_core", "model_executor", "driver_worker", "model_runner", "model"),
        ("engine_core", "engine_core", "model_executor", "driver_worker", "worker", "model_runner", "model"),
    )
    for chain in chains:
        obj = engine
        ok = True
        for attr in chain:
            if hasattr(obj, attr):
                obj = getattr(obj, attr)
            else:
                ok = False
                break
        if ok and isinstance(obj, nn.Module):
            return obj, tokenizer, hf_config

    raise RuntimeError(
        "Could not access in-process PyTorch model inside vLLM engine. "
        "If running vLLM V1, set `os.environ['VLLM_ENABLE_V1_MULTIPROCESSING'] = '0'` "
        "before importing `vllm`, or use `EngramVLLMEngine.from_pretrained(...)`."
    )


def inspect_vllm_model(
    model: nn.Module,
    model_id: str = "",
    hf_config: Optional[Any] = None,
    hook_layer: Optional[int] = None,
) -> Tuple[ModelSpec, nn.ModuleList]:
    """Build an HF-compatible `ModelSpec` so HF-compiled `.engram` files hot-mount into vLLM."""
    layers, layer_path = locate_decoder_layers(model)
    num_layers = len(layers)

    cfg = hf_config or getattr(model, "config", None)
    hidden_size = None
    if cfg is not None:
        for attr in ("hidden_size", "n_embd", "d_model"):
            val = getattr(cfg, attr, None)
            if isinstance(val, int) and val > 0:
                hidden_size = val
                break
        if hidden_size is None and getattr(cfg, "text_config", None) is not None:
            for attr in ("hidden_size", "n_embd", "d_model"):
                val = getattr(cfg.text_config, attr, None)
                if isinstance(val, int) and val > 0:
                    hidden_size = val
                    break
    if hidden_size is None:
        # Infer from first linear/norm parameter if config is unavailable
        for p in model.parameters():
            if p.ndim == 1 and p.shape[0] >= 64:
                hidden_size = int(p.shape[0])
                break
    if hidden_size is None:
        raise AttributeError("Unable to determine hidden_size from vLLM model or hf_config.")

    resolved_hook = hook_layer if hook_layer is not None else max(0, num_layers // 3)
    if not (0 <= resolved_hook < num_layers):
        raise IndexError(f"hook_layer ({resolved_hook}) out of range [0, {num_layers - 1}].")

    resolved_id = (
        model_id
        or (getattr(cfg, "_name_or_path", "") if cfg is not None else "")
        or "unknown"
    )
    archs = getattr(cfg, "architectures", None) if cfg is not None else None
    arch_class = archs[0] if isinstance(archs, list) and archs else model.__class__.__name__
    fp = compute_model_fingerprint(resolved_id, arch_class, num_layers, hidden_size, resolved_hook)
    spec = ModelSpec(
        model_id=resolved_id,
        arch_class=arch_class,
        num_layers=num_layers,
        hidden_size=hidden_size,
        hook_layer=resolved_hook,
        layer_path=layer_path,
        fingerprint=fp,
    )
    return spec, layers


class EngramVLLMWorkerExtension:
    """Optional vLLM `worker_extension_cls` for multi-process vLLM V1 / `vllm serve` workers."""

    def engram_attach(self, hook_layer: Optional[int] = None, tau: float = 1.0) -> Dict[str, Any]:
        model = self.model_runner.model  # type: ignore[attr-defined]
        layers, layer_path = locate_decoder_layers(model)
        resolved = hook_layer if hook_layer is not None else max(0, len(layers) // 3)
        self._engram_ctrl = RaggedHookContextController(layers=layers, hook_layer=resolved, tau=tau)
        return {"hook_layer": resolved, "num_layers": len(layers), "layer_path": layer_path}

    def engram_detach(self) -> bool:
        ctrl = getattr(self, "_engram_ctrl", None)
        if ctrl is not None:
            ctrl.close()
            self._engram_ctrl = None
            return True
        return False


class EngramVLLMEngine:
    """Production vLLM wrapper with concurrent RBAC vaults, `<0.1 ms` deletion,
    live 0-step Closed-Form writes, and zero-downtime `.engram` hot-mounting.
    """

    def __init__(
        self,
        llm: Any,
        model: nn.Module,
        tokenizer: Any,
        spec: ModelSpec,
        layers: nn.ModuleList,
        vault_dir: str | Path = "./vault_data",
        tau: float = 1.0,
        num_heads: int = 4,
        num_buckets: int = 4096,
        encryption_key: Optional[str] = None,
        generate_fn: Optional[Callable[[List[str], int, float], List[str]]] = None,
    ) -> None:
        self.llm = llm
        self.model = model
        self.tokenizer = tokenizer
        self.spec = spec
        self.layers = layers
        self._generate_fn = generate_fn
        self._lock = threading.RLock()

        # Verify model stays 100% frozen
        for p in self.model.parameters():
            p.requires_grad_(False)

        self.device = next(self.model.parameters()).device
        self.dtype = next(self.model.parameters()).dtype

        self.hook_ctrl = RaggedHookContextController(
            layers=self.layers, hook_layer=self.spec.hook_layer, tau=tau
        )
        self.router = VaultRouter()
        self.vaults = VaultManager(
            vault_dir=vault_dir,
            model_spec=self.spec,
            num_heads=num_heads,
            num_buckets=num_buckets,
            encryption_key=encryption_key,
        )
        self.api_keys = ApiKeyStore(self.vaults.vault_dir / "api_keys.json")

    @classmethod
    def attach(
        cls,
        llm: Any,
        model_id: str = "",
        vault_dir: str | Path = "./vault_data",
        hook_layer: Optional[int] = None,
        tau: float = 1.0,
        num_heads: int = 4,
        num_buckets: int = 4096,
        encryption_key: Optional[str] = None,
        tokenizer: Optional[Any] = None,
        generate_fn: Optional[Callable[[List[str], int, float], List[str]]] = None,
    ) -> "EngramVLLMEngine":
        """Attach Engram Zero to an existing vLLM `LLM` instance (0% weight edits)."""
        # Security check: warn if vLLM Automatic Prefix Caching is enabled (risks cross-role KV reuse)
        cache_cfg = getattr(getattr(llm, "llm_engine", None), "cache_config", None)
        if getattr(cache_cfg, "enable_prefix_caching", False):
            _LOG.warning(
                "vLLM `enable_prefix_caching=True` detected. For strict multi-role RBAC "
                "isolation (zero cross-role KV-cache reuse), pass `enable_prefix_caching=False`."
            )

        model, resolved_tok, hf_config = resolve_vllm_model(llm)
        tok = tokenizer or resolved_tok
        if tok is None:
            raise ValueError("Tokenizer could not be resolved from `llm`; pass `tokenizer=...`.")
        spec, layers = inspect_vllm_model(
            model=model, model_id=model_id, hf_config=hf_config, hook_layer=hook_layer
        )
        return cls(
            llm=llm,
            model=model,
            tokenizer=tok,
            spec=spec,
            layers=layers,
            vault_dir=vault_dir,
            tau=tau,
            num_heads=num_heads,
            num_buckets=num_buckets,
            encryption_key=encryption_key,
            generate_fn=generate_fn,
        )

    @classmethod
    def from_pretrained(
        cls,
        model_id: str,
        vault_dir: str | Path = "./vault_data",
        hook_layer: Optional[int] = None,
        tau: float = 1.0,
        num_heads: int = 4,
        num_buckets: int = 4096,
        encryption_key: Optional[str] = None,
        enforce_eager: bool = True,
        **vllm_kwargs: Any,
    ) -> "EngramVLLMEngine":
        """Load a vLLM `LLM` in-process and attach Engram Zero in one call."""
        # Ensure in-process worker so Layer L//3 hook runs directly in this Python process
        os.environ.setdefault("VLLM_ENABLE_V1_MULTIPROCESSING", "0")
        # Disable Automatic Prefix Caching by default to prevent cross-role KV-cache leakage
        vllm_kwargs.setdefault("enable_prefix_caching", False)
        try:
            from vllm import LLM
        except ImportError as exc:
            raise ImportError(
                "vLLM is not installed. Install with `pip install 'engram-zero[vllm]'` on Linux + CUDA."
            ) from exc

        llm = LLM(model=model_id, enforce_eager=enforce_eager, **vllm_kwargs)
        return cls.attach(
            llm=llm,
            model_id=model_id,
            vault_dir=vault_dir,
            hook_layer=hook_layer,
            tau=tau,
            num_heads=num_heads,
            num_buckets=num_buckets,
            encryption_key=encryption_key,
        )

    def _run_generate(self, prompts: List[str], max_tokens: int, temperature: float) -> List[str]:
        if self._generate_fn is not None:
            return self._generate_fn(prompts, max_tokens, temperature)
        from vllm import SamplingParams

        params = SamplingParams(temperature=temperature, max_tokens=max_tokens)
        outputs = self.llm.generate(prompts, params, use_tqdm=False)
        return [o.outputs[0].text.strip() if o.outputs else "" for o in outputs]

    def _tokenize_ids(self, prompt: str) -> torch.Tensor:
        enc = self.tokenizer(prompt, return_tensors="pt")
        return enc.input_ids[0]

    def _capture_prompt_states(
        self, prompt: str, positions: Sequence[int], capture_mean_skip_pos0: bool = False
    ) -> _RaggedCaptureState:
        ids = self._tokenize_ids(prompt)
        seq_len = int(ids.shape[0])
        with self.hook_ctrl.capture_ragged(
            positions=positions,
            expected_total_tokens=seq_len,
            capture_mean_skip_pos0=capture_mean_skip_pos0,
        ) as cap:
            self._run_generate([prompt], max_tokens=1, temperature=0.0)
        return cap

    def hot_mount(
        self,
        engram_path: str | Path,
        vault_id: Optional[str] = None,
        encryption_key: Optional[str] = None,
        role: str = "admin",
        operator: str = "vllm-hot-mount",
    ) -> Dict[str, Any]:
        """Atomically hot-mount an HF- or vLLM-compiled `.engram` vault into live vLLM (<5 ms)."""
        t0 = time.perf_counter()
        vault = Vault.load(
            engram_path,
            expected_fingerprint=self.spec.fingerprint,
            encryption_key=encryption_key or self.vaults.encryption_key,
        )
        target_id = vault_id or vault.vault_id
        vault.vault_id = target_id
        vault.hash_table.vault_id = target_id

        with self._lock:
            self.vaults._vaults[target_id] = vault
            self.vaults.save_vault(target_id)
        mount_ms = round((time.perf_counter() - t0) * 1000.0, 3)

        self.vaults.audit.append(
            action="HOT_MOUNT",
            vault_id=target_id,
            key_hash=str(len(vault.hash_table.entries)),
            latency_ms=mount_ms,
            operator=operator,
            role=role,
            detail=f"src={Path(engram_path).name}, facts={len(vault.hash_table.entries)}",
        )
        return {
            "vault_id": target_id,
            "facts_mounted": len(vault.hash_table.entries),
            "mount_ms": mount_ms,
            "fingerprint": self.spec.fingerprint,
        }

    def reload_vault(self, vault_id: str, role: str = "admin") -> Dict[str, Any]:
        """Hot-reload an updated `.engram` vault from `vault_dir` with zero downtime."""
        path = self.vaults.vault_path(vault_id)
        if not path.exists():
            raise FileNotFoundError(f"Vault file not found on disk: {path}")
        return self.hot_mount(path, vault_id=vault_id, role=role, operator="vllm-reload")

    @torch.no_grad()
    def write_instant(
        self,
        vault_id: str,
        entity: str,
        relation: str,
        value: str,
        role: str = "admin",
        operator: str = "vllm-sdk",
        aliases: Optional[List[str]] = None,
        templates: Optional[List[str]] = None,
    ) -> WriteTelemetry:
        """Live 0-step Closed-Form write directly inside vLLM (0 backprop, inference_mode safe)."""
        t0 = time.perf_counter()
        entity = entity.strip()
        relation_clean = relation.strip().lower()
        value = value.strip()
        if not entity or not relation_clean or not value:
            raise ValueError("entity, relation, and value must be non-empty.")

        vault = self.vaults.get_or_create_for_write(vault_id=vault_id, role=role)
        ht = vault.hash_table
        key = ht.make_key(entity, relation_clean)
        was_existing = ht.has_key(entity, relation_clean)

        rel_phrase = relation_clean.replace("_", " ")
        if templates is None:
            templates = [
                f"The {rel_phrase} of {entity} is",
                f"{entity}'s {rel_phrase} is",
                f"Q: What is the {rel_phrase} of {entity}?\nA:",
            ]

        target_prompt = f"The {rel_phrase} is {value}" if rel_phrase else f"The entity is {value}"

        with self._lock:
            t_cap = self._capture_prompt_states(target_prompt, positions=[-1])
            if -1 not in t_cap.captured:
                raise RuntimeError("vLLM hook failed to capture target latent at Layer L//3.")
            h_target = t_cap.captured[-1]

            ent_states: List[torch.Tensor] = []
            delta_sigs: List[torch.Tensor] = []
            sem_sigs: List[torch.Tensor] = []

            for tmpl in templates:
                ids = self._tokenize_ids(tmpl)
                pos = find_entity_final_token_pos(self.tokenizer, tmpl, ids, entity)
                cap = self._capture_prompt_states(
                    tmpl, positions=[pos, -1], capture_mean_skip_pos0=True
                )
                if pos not in cap.captured or -1 not in cap.captured:
                    raise RuntimeError(f"vLLM hook failed to capture entity state for template: {tmpl!r}")
                h_pos = cap.captured[pos]
                h_last = cap.captured[-1]
                ent_states.append(h_pos)
                delta_sigs.append(F.normalize(h_last - h_pos, dim=0))
                if cap.captured_mean is not None:
                    sem_sigs.append(cap.captured_mean)

            h_entity_mean = torch.stack(ent_states, dim=0).mean(dim=0)
            e_0 = h_target - h_entity_mean
            indices, leaf = ht.prepare_leaf(key, torch.device("cpu"), init_vec=e_0)

            write_ms = (time.perf_counter() - t0) * 1000.0
            mean_sig = F.normalize(torch.stack(delta_sigs, dim=0).mean(dim=0), dim=0)
            mean_sem = (
                F.normalize(torch.stack(sem_sigs, dim=0).mean(dim=0), dim=0)
                if sem_sigs
                else None
            )
            clean_aliases = [a.strip() for a in (aliases or []) if a and a.strip()] or None
            entry = FactEntry(
                entity=entity,
                relation=relation_clean,
                value=value,
                updated_at=time.time(),
                steps=0,
                write_ms=write_ms,
                delta_sig=mean_sig.tolist(),
                aliases=clean_aliases,
                semantic_sig=mean_sem.tolist() if mean_sem is not None else None,
            )
            ht.commit(indices, leaf, entry)
            self.vaults.save_vault(vault.vault_id)

        self.vaults.audit.append(
            action="OVERWRITE" if was_existing else "WRITE",
            vault_id=vault.vault_id,
            key_hash=MultiHeadHashTable.key_sha256(key),
            latency_ms=write_ms,
            operator=operator,
            role=role,
            detail="backend=vllm, mode=instant, steps=0",
        )
        return WriteTelemetry(
            vault_id=vault.vault_id,
            key=key,
            mode="instant",
            steps=0,
            write_ms=round(write_ms, 2),
            final_loss=0.0,
            overwritten=was_existing,
            collision_rate_pct=round(ht.collision_rate(), 4),
            prefix_cached=False,
        )

    def delete(
        self,
        vault_id: str,
        entity: str,
        relation: str,
        role: str = "admin",
        operator: str = "vllm-sdk",
    ) -> Dict[str, Any]:
        """Physically zero out RAM slices in `<0.1 ms` with collision-safe ownership."""
        vault = self.vaults.get_for_delete(vault_id=vault_id, role=role)
        with self._lock:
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
            detail=f"backend=vllm, existed={existed}, remaining={remaining}",
        )
        return {
            "vault_id": vault.vault_id,
            "key": key,
            "existed": existed,
            "erase_ms": round(erase_ms, 5),
            "remaining_facts": remaining,
            "audit_hash": audit_rec.entry_hash[:16],
        }

    def _extract_query_delta(self, prompt: str, entity: str) -> torch.Tensor:
        ids = self._tokenize_ids(prompt)
        pos = find_entity_final_token_pos(self.tokenizer, prompt, ids, entity)
        cap = self._capture_prompt_states(prompt, positions=[pos, -1])
        return cap.captured[-1] - cap.captured[pos]

    def _extract_prompt_semantic_sig(self, prompt: str) -> torch.Tensor:
        cap = self._capture_prompt_states(prompt, positions=[], capture_mean_skip_pos0=True)
        if cap.captured_mean is None:
            return torch.zeros(self.spec.hidden_size, dtype=torch.float32)
        return cap.captured_mean

    @torch.inference_mode()
    def query_batch(
        self,
        requests: Sequence[Dict[str, Any]],
        max_tokens: int = 24,
        temperature: float = 0.0,
        semantic_threshold: float = 0.78,
    ) -> List[Dict[str, Any]]:
        """Execute a concurrent multi-user batch in ONE vLLM forward pass with strict per-request RBAC.

        Each item in `requests` is a dict:
        `{"prompt": str, "role": str = "executive", "vault_ids": Optional[List[str]], "operator": str = "vllm-sdk"}`
        """
        if not requests:
            return []

        prompts: List[str] = []
        per_req_meta: List[Tuple[str, str, List[str], int, List[RouteResult]]] = []
        flat_injections: List[Tuple[int, torch.Tensor]] = []
        flat_offset = 0

        with self._lock:
            for req in requests:
                prompt = str(req["prompt"])
                role = str(req.get("role", "executive"))
                operator = str(req.get("operator", "vllm-sdk"))
                req_vault_ids = req.get("vault_ids")

                scoped_ids, tables = self.vaults.authorized_tables(
                    role=role, requested_vault_ids=req_vault_ids
                )
                ids = self._tokenize_ids(prompt)
                prompt_tokens = int(ids.shape[0])

                routes = self.router.route_all(
                    prompt=prompt,
                    authorized_tables=tables,
                    delta_fn=self._extract_query_delta,
                    semantic_fn=self._extract_prompt_semantic_sig,
                    semantic_threshold=semantic_threshold,
                )
                for r in routes:
                    ht = tables[r.vault_id]
                    inj_vec = ht.read_vector(r.key, self.device, self.dtype)
                    if r.matched_text:
                        local_positions = find_all_entity_final_token_pos(
                            self.tokenizer, prompt, ids, r.matched_text
                        )
                    else:
                        local_positions = [max(1, prompt_tokens - 1)] if prompt_tokens > 1 else [0]
                    for lp in local_positions:
                        flat_injections.append((flat_offset + lp, inj_vec))

                prompts.append(prompt)
                per_req_meta.append((role, operator, scoped_ids, prompt_tokens, routes))
                flat_offset += prompt_tokens

            t0 = time.perf_counter()
            if flat_injections:
                with self.hook_ctrl.inject_ragged(
                    injections=flat_injections,
                    expected_total_tokens=flat_offset,
                    only_prefill=True,
                ):
                    answers = self._run_generate(prompts, max_tokens=max_tokens, temperature=temperature)
            else:
                answers = self._run_generate(prompts, max_tokens=max_tokens, temperature=temperature)

            if self.device.type == "cuda":
                torch.cuda.synchronize()
            batch_latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)

        results: List[Dict[str, Any]] = []
        for ans, (role, operator, scoped_ids, prompt_tokens, routes) in zip(answers, per_req_meta):
            primary = routes[0] if routes else None
            self.vaults.audit.append(
                action="QUERY",
                vault_id=primary.vault_id if primary else "none",
                key_hash=MultiHeadHashTable.key_sha256(primary.key) if primary else "-",
                latency_ms=batch_latency_ms,
                operator=operator,
                role=role,
                detail=f"backend=vllm, batch={len(requests)}, prompt_tokens={prompt_tokens}, matched={','.join(r.key for r in routes) if routes else 'none'}",
            )
            results.append({
                "answer": ans,
                "role": role,
                "authorized_vaults": scoped_ids,
                "matched_vault": primary.vault_id if primary else None,
                "matched_key": primary.key if primary else None,
                "matched_keys": [r.key for r in routes],
                "matched_vaults": [r.vault_id for r in routes],
                "route_method": primary.method if primary else "none",
                "route_confidence": primary.confidence if primary else 0.0,
                "prompt_tokens": prompt_tokens,
                "latency_ms": batch_latency_ms,
                "backend": "vllm",
            })
        return results

    @contextmanager
    def bypass_hooks(self) -> Iterator[None]:
        """Temporarily suspend any active Engram injection in the current context."""
        tok = self.hook_ctrl._inject_var.set(None)
        with self.hook_ctrl._thread_lock:
            prev_fb = self.hook_ctrl._fallback_inject
            self.hook_ctrl._fallback_inject = None
        try:
            yield
        finally:
            self.hook_ctrl._inject_var.reset(tok)
            with self.hook_ctrl._thread_lock:
                self.hook_ctrl._fallback_inject = prev_fb

    @torch.inference_mode()
    def generate_raw(
        self,
        prompt: str,
        max_new_tokens: int = 256,
        temperature: float = 0.0,
    ) -> Tuple[str, int]:
        """Run the frozen vLLM backbone with all Engram hooks bypassed (e.g. for fact extraction)."""
        ids = self._tokenize_ids(prompt)
        prompt_tokens = int(ids.shape[0])
        with self._lock, self.bypass_hooks():
            outs = self._run_generate([prompt], max_tokens=max_new_tokens, temperature=temperature)
        return (outs[0] if outs else ""), prompt_tokens

    def write(
        self,
        vault_id: str,
        entity: str,
        relation: str,
        value: str,
        role: str = "admin",
        operator: str = "vllm-sdk",
        mode: Any = "instant",
        steps: Optional[int] = None,
        lr: Optional[float] = None,
        templates: Optional[List[str]] = None,
        aliases: Optional[List[str]] = None,
    ) -> WriteTelemetry:
        """Drop-in API parity with `EngramEngine.write()` (executes 0-step Closed-Form in vLLM)."""
        return self.write_instant(
            vault_id=vault_id,
            entity=entity,
            relation=relation,
            value=value,
            role=role,
            operator=operator,
            aliases=aliases,
            templates=templates,
        )

    def write_batch(
        self,
        vault_id: str,
        items: List[Tuple[str, str, str]],
        role: str = "admin",
        operator: str = "vllm-sdk",
        mode: Any = "instant",
        steps: Optional[int] = None,
        lr: Optional[float] = None,
    ) -> List[WriteTelemetry]:
        """Batch write API parity with `EngramEngine.write_batch()` (executes 0-step Closed-Form)."""
        return [
            self.write_instant(
                vault_id=vault_id,
                entity=entity,
                relation=relation,
                value=value,
                role=role,
                operator=operator,
            )
            for entity, relation, value in items
        ]

    @torch.inference_mode()
    def query(
        self,
        prompt: str,
        role: str = "executive",
        operator: str = "vllm-sdk",
        vault_ids: Optional[List[str]] = None,
        max_tokens: Optional[int] = None,
        max_new_tokens: Optional[int] = None,
        temperature: float = 0.0,
        semantic_threshold: float = 0.78,
    ) -> Dict[str, Any]:
        resolved_max = max_tokens if max_tokens is not None else (max_new_tokens if max_new_tokens is not None else 24)
        return self.query_batch(
            [{"prompt": prompt, "role": role, "operator": operator, "vault_ids": vault_ids}],
            max_tokens=resolved_max,
            temperature=temperature,
            semantic_threshold=semantic_threshold,
        )[0]

    def verify_audit(self) -> Dict[str, Any]:
        return self.vaults.audit.verify_chain()

    def close(self) -> None:
        self.hook_ctrl.close()

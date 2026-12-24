"""Universal HuggingFace CausalLM backbone inspector and pos-0 attention-sink calibrator."""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from typing import Dict, Optional

import torch
import torch.nn as nn


@dataclass(frozen=True)
class ModelSpec:
    """Architecture metadata and cryptographic fingerprint for a frozen backbone."""

    model_id: str
    arch_class: str
    num_layers: int
    hidden_size: int
    hook_layer: int
    layer_path: str
    fingerprint: str


_LAYER_PATHS = (
    ("model", "layers"),                    # Qwen2/2.5, Llama-3.x, Mistral, Gemma, DeepSeek, Phi-3/4
    ("language_model", "model", "layers"),  # Multimodal wrappers (Gemma3 / Qwen2-VL)
    ("transformer", "h"),                   # GPT-2, GPT-J, Qwen1
    ("gpt_neox", "layers"),                 # GPT-NeoX, Pythia
    ("model", "decoder", "layers"),         # OPT / seq2seq decoder
)


def locate_decoder_layers(model: nn.Module) -> tuple[nn.ModuleList, str]:
    """Locate the transformer decoder block list across HF CausalLM families."""
    for path in _LAYER_PATHS:
        obj = model
        found = True
        for attr in path:
            if hasattr(obj, attr):
                obj = getattr(obj, attr)
            else:
                found = False
                break
        if found and isinstance(obj, nn.ModuleList) and len(obj) > 0:
            return obj, ".".join(path)
    raise AttributeError(
        "Unsupported backbone architecture: could not locate decoder nn.ModuleList. "
        f"Tried: {', '.join('.'.join(p) for p in _LAYER_PATHS)}"
    )


def _resolve_hidden_size(model: nn.Module) -> int:
    cfg = getattr(model, "config", None)
    if cfg is None:
        raise AttributeError("Model has no `.config` attribute.")
    for attr in ("hidden_size", "n_embd", "d_model"):
        val = getattr(cfg, attr, None)
        if isinstance(val, int) and val > 0:
            return val
    text_cfg = getattr(cfg, "text_config", None)
    if text_cfg is not None:
        for attr in ("hidden_size", "n_embd", "d_model"):
            val = getattr(text_cfg, attr, None)
            if isinstance(val, int) and val > 0:
                return val
    raise AttributeError("Unable to determine hidden_size from model.config.")


def compute_model_fingerprint(
    model_id: str,
    arch_class: str,
    num_layers: int,
    hidden_size: int,
    hook_layer: int,
) -> str:
    """Deterministic SHA-256 fingerprint binding a compiled .engram vault to its backbone geometry."""
    raw = f"{model_id}|{arch_class}|{num_layers}|{hidden_size}|{hook_layer}"
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()[:24]


def inspect_model(
    model: nn.Module,
    model_id: str = "",
    hook_layer: Optional[int] = None,
) -> tuple[ModelSpec, nn.ModuleList]:
    """Inspect any HuggingFace CausalLM and return `(ModelSpec, decoder_layers)`."""
    layers, layer_path = locate_decoder_layers(model)
    num_layers = len(layers)
    hidden_size = _resolve_hidden_size(model)
    resolved_hook = hook_layer if hook_layer is not None else max(0, num_layers // 3)
    if not (0 <= resolved_hook < num_layers):
        raise IndexError(f"hook_layer ({resolved_hook}) out of range [0, {num_layers - 1}].")

    resolved_id = model_id or getattr(getattr(model, "config", None), "_name_or_path", "") or "unknown"
    arch_class = model.__class__.__name__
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


@torch.no_grad()
def calibrate_pos0_sink(
    model: nn.Module,
    tokenizer,
    layers: nn.ModuleList,
    hook_layer: int,
    probe_word: str = "France",
) -> Dict[str, float | bool]:
    """Measure pos-0 attention-sink L2 norm vs pos>0 context norm at `hook_layer`."""
    device = next(model.parameters()).device

    def _norm_at(prompt: str, pos: int) -> float:
        ids = tokenizer(prompt, return_tensors="pt").input_ids.to(device)
        captured: Dict[str, float] = {}

        def cap_fn(_m, _in, out):
            h = out[0] if isinstance(out, tuple) else out
            idx = pos if pos >= 0 else h.shape[1] + pos
            captured["norm"] = float(h[0, idx, :].detach().float().norm().item())

        handle = layers[hook_layer].register_forward_hook(cap_fn)
        try:
            model(ids, use_cache=False)
        finally:
            handle.remove()
        return captured.get("norm", 0.0)

    pos0_norm = _norm_at(f" {probe_word}", 0)
    ctx_norm = _norm_at(f"The country is {probe_word}", -1)
    ratio = pos0_norm / max(ctx_norm, 1e-6)
    return {
        "pos0_norm": round(pos0_norm, 2),
        "context_pos_norm": round(ctx_norm, 2),
        "sink_ratio": round(ratio, 2),
        "has_pos0_sink": ratio > 5.0,
    }

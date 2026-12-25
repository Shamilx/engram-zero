"""Thread- and async-safe contextvars request-scoped forward hook controller (multi-GPU & multi-entity safe)."""

from __future__ import annotations

import contextvars
from contextlib import contextmanager
from dataclasses import dataclass
from typing import Dict, Iterator, Optional, Sequence, Tuple

import torch
import torch.nn as nn


@dataclass
class _InjectionPayload:
    injections: Sequence[Tuple[int, torch.Tensor]]
    tau: float
    post_capture: Optional[Dict[str, torch.Tensor]] = None
    only_prefill: bool = True
    fired: bool = False


@dataclass
class _CapturePayload:
    positions: Sequence[int]
    store: Dict[int, torch.Tensor]


_ACTIVE_INJECTION: contextvars.ContextVar[Optional[_InjectionPayload]] = contextvars.ContextVar(
    "engram_active_injection", default=None
)
_ACTIVE_CAPTURE: contextvars.ContextVar[Optional[_CapturePayload]] = contextvars.ContextVar(
    "engram_active_capture", default=None
)


class HookContextController:
    """Persistent single-hook controller scoped per request via ``contextvars``.

    Supports:
      - Multi-entity residual injection in a single forward pass (``inject_many``).
      - ``only_prefill`` guard so ``pos == 0`` entities are never re-injected during
        KV-cached autoregressive decode steps (where ``seq_len == 1``).
      - Dynamic device/dtype placement per decoder layer for multi-GPU safety.
    """

    def __init__(self, layers: nn.ModuleList, hook_layer: int, tau: float = 1.0) -> None:
        self.layers = layers
        self.hook_layer = hook_layer
        self.tau = tau
        self._handle = self.layers[self.hook_layer].register_forward_hook(self._hook_fn)

    def _hook_fn(self, _module: nn.Module, _inputs, output):
        cap = _ACTIVE_CAPTURE.get()
        inj = _ACTIVE_INJECTION.get()
        if cap is None and inj is None:
            return output

        is_tuple = isinstance(output, tuple)
        hidden = output[0] if is_tuple else output
        seq_len = hidden.shape[1]

        if cap is not None:
            for p in cap.positions:
                rp = p if p >= 0 else seq_len + p
                if 0 <= rp < seq_len:
                    cap.store[p] = hidden[0, rp, :].detach().float().cpu()

        if inj is None or not inj.injections:
            return output

        if inj.only_prefill and inj.fired:
            return output

        valid = [(pos, vec) for pos, vec in inj.injections if 0 <= pos < seq_len]
        if not valid:
            return output

        new_hidden = hidden.clone()
        for pos, vec in valid:
            h_p = new_hidden[:, pos, :]
            h_norm = h_p.detach().float().norm(dim=-1, keepdim=True)
            v = vec.unsqueeze(0).to(device=hidden.device)
            v_norm = v.float().norm(dim=-1, keepdim=True)
            scale = torch.clamp((inj.tau * h_norm) / (v_norm + 1e-8), max=1.0).to(v.dtype)
            clamped = (v * scale).to(hidden.dtype)
            h_post = h_p + clamped
            new_hidden[:, pos, :] = h_post
            if inj.post_capture is not None:
                inj.post_capture["h_post"] = h_post[0].float()

        inj.fired = True
        return (new_hidden,) + output[1:] if is_tuple else new_hidden

    @contextmanager
    def inject(
        self,
        token_pos: int,
        vector: torch.Tensor,
        tau: Optional[float] = None,
        post_capture: Optional[Dict[str, torch.Tensor]] = None,
        only_prefill: bool = True,
    ) -> Iterator[None]:
        with self.inject_many(
            [(token_pos, vector)],
            tau=tau,
            post_capture=post_capture,
            only_prefill=only_prefill,
        ):
            yield

    @contextmanager
    def inject_many(
        self,
        injections: Sequence[Tuple[int, torch.Tensor]],
        tau: Optional[float] = None,
        post_capture: Optional[Dict[str, torch.Tensor]] = None,
        only_prefill: bool = True,
    ) -> Iterator[None]:
        payload = _InjectionPayload(
            injections=list(injections),
            tau=self.tau if tau is None else tau,
            post_capture=post_capture,
            only_prefill=only_prefill,
        )
        token = _ACTIVE_INJECTION.set(payload)
        try:
            yield
        finally:
            _ACTIVE_INJECTION.reset(token)

    @contextmanager
    def capture(self, positions: Sequence[int]) -> Iterator[Dict[int, torch.Tensor]]:
        captured: Dict[int, torch.Tensor] = {}
        token = _ACTIVE_CAPTURE.set(_CapturePayload(positions=positions, store=captured))
        try:
            yield captured
        finally:
            _ACTIVE_CAPTURE.reset(token)

    def close(self) -> None:
        if self._handle is not None:
            self._handle.remove()
            self._handle = None

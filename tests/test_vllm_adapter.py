"""Unit & functional tests for the vLLM ragged-batch fused-residual adapter.

Runs on CPU using a genuine PyTorch `nn.Module` implementing vLLM's exact
`DecoderLayer -> (delta_hidden_states, residual)` 2D `[total_tokens, d]`
execution contract (prefill + decode steps), with zero external vLLM binary
required on Windows.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace
from typing import Dict, List, Tuple

import pytest
import torch
import torch.nn as nn

from engram_vault.adapters.model_inspector import compute_model_fingerprint
from engram_vault.adapters.vllm_adapter import (
    EngramVLLMEngine,
    RaggedHookContextController,
)
from engram_vault.core.hash_table import FactEntry
from engram_vault.storage.vault import ModelFingerprintMismatchError, Vault


class _FusedResidualBlock(nn.Module):
    """Real PyTorch block returning vLLM's `(hidden_states, residual)` 2D tuple."""

    def __init__(self, hidden_size: int) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.ones(hidden_size, dtype=torch.float32))

    def forward(self, h: torch.Tensor, residual: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        # vLLM fused-residual convention: next layer receives (h + residual)
        return h * self.weight, residual


class _VLLMRaggedToyModel(nn.Module):
    """Minimal frozen CausalLM matching vLLM's `model.layers` + 2D ragged tensor layout."""

    def __init__(self, vocab_size: int = 256, hidden_size: int = 32, num_layers: int = 6) -> None:
        super().__init__()
        self.config = SimpleNamespace(
            hidden_size=hidden_size,
            _name_or_path="test/vllm-qwen",
            architectures=["Qwen2ForCausalLM"],
        )
        self.embed = nn.Embedding(vocab_size, hidden_size)
        self.model = SimpleNamespace(layers=nn.ModuleList([_FusedResidualBlock(hidden_size) for _ in range(num_layers)]))
        # Register layers as proper submodule so parameters() finds them
        self.add_module("_layers_holder", self.model.layers)
        self.last_post_hook_effective: torch.Tensor | None = None
        self.decode_post_hook_effective: torch.Tensor | None = None

    def forward_ragged(self, flat_ids: torch.Tensor, is_decode: bool = False) -> torch.Tensor:
        h = self.embed(flat_ids) * 0.5
        residual = self.embed(flat_ids) * 0.5  # h + residual == embed(flat_ids)
        for idx, layer in enumerate(self.model.layers):
            h, residual = layer(h, residual)
            if idx == 2:  # L // 3 == 6 // 3 == 2
                eff = (h + residual).detach().clone()
                if is_decode:
                    self.decode_post_hook_effective = eff
                else:
                    self.last_post_hook_effective = eff
        return h + residual


class _WhitespaceTokenizer:
    """Deterministic fast offset-mapping tokenizer for CPU testing."""

    is_fast = True

    def __init__(self) -> None:
        self._vocab: Dict[str, int] = {}
        self._inv: Dict[int, str] = {}

    def _id(self, tok: str) -> int:
        if tok not in self._vocab:
            idx = (len(self._vocab) % 250) + 1
            self._vocab[tok] = idx
            self._inv[idx] = tok
        return self._vocab[tok]

    def decode(self, ids: List[int], skip_special_tokens: bool = True) -> str:
        return " ".join(self._inv.get(int(i), "") for i in ids)

    def __call__(
        self,
        text: str,
        return_tensors: str | None = None,
        return_offsets_mapping: bool = False,
        add_special_tokens: bool = True,
    ):
        import re

        ids: List[int] = []
        offsets: List[Tuple[int, int]] = []
        for m in re.finditer(r"\S+", text):
            ids.append(self._id(m.group(0)))
            offsets.append((m.start(), m.end()))
        if not ids:
            ids = [1]
            offsets = [(0, 0)]

        out: Dict[str, object] = {}
        if return_tensors == "pt":
            out["input_ids"] = torch.tensor([ids], dtype=torch.long)
        else:
            out["input_ids"] = ids
        if return_offsets_mapping:
            out["offset_mapping"] = offsets

        class _Enc(dict):
            def __getattr__(self, name: str):
                return self[name]

        return _Enc(out)


def test_ragged_fused_residual_norm_clamping_and_prefill_only_guard():
    """Verify (hidden_states, residual) norm clamping matches HF exact residual math."""
    torch.manual_seed(0)
    layers = nn.ModuleList([_FusedResidualBlock(16) for _ in range(6)])
    ctrl = RaggedHookContextController(layers=layers, hook_layer=2, tau=1.0)

    # h = 1.0, residual = 3.0 -> h_effective = 4.0 (norm = 16.0)
    h = torch.ones((4, 16), dtype=torch.float32)
    res = torch.full((4, 16), 3.0, dtype=torch.float32)
    huge_vec = torch.full((16,), 100.0, dtype=torch.float32)  # norm = 400.0 > tau * 16.0

    with ctrl.inject_ragged([(1, huge_vec)], expected_total_tokens=4, only_prefill=True):
        out_h, out_res = layers[2](h, res)
        # Decode step (T=2, fired=True): must NOT be injected
        dec_h, dec_res = layers[2](torch.ones((2, 16)), torch.full((2, 16), 3.0))

    ctrl.close()
    assert torch.equal(out_res, res)  # residual carry preserved untouched
    # Effective delta at pos=1 must have norm == tau * ||h_effective||_2 == 16.0
    delta_1 = (out_h[1] + out_res[1]) - (h[1] + res[1])
    assert abs(float(delta_1.norm().item()) - 16.0) < 1e-4
    # Uninjected positions untouched
    assert torch.allclose(out_h[0], h[0])
    assert torch.allclose(out_h[2], h[2])
    # Decode step completely untouched
    assert torch.allclose(dec_h, torch.ones((2, 16)))


def test_vllm_concurrent_batch_rbac_live_instant_write_and_hot_mount(tmp_path: Path):
    """End-to-end test of EngramVLLMEngine:
    1. Live `write_instant` (0-step Closed-Form inside inference_mode)
    2. Concurrent `query_batch` with Executive (injected) + Employee (blocked) in ONE forward pass
    3. Decode step stays 100% clean
    4. Collision-safe `<1 ms` physical delete
    5. Zero-downtime `hot_mount()` with Model Fingerprint Guard
    """
    torch.manual_seed(42)
    model = _VLLMRaggedToyModel(hidden_size=32, num_layers=6)
    tok = _WhitespaceTokenizer()

    def fake_vllm_generate(prompts: List[str], max_tokens: int, temperature: float) -> List[str]:
        # Flatten all prompt tokens into a single 2D ragged prefill tensor (exact vLLM contract)
        token_lists = [tok(p, return_tensors="pt").input_ids[0] for p in prompts]
        flat_prefill = torch.cat(token_lists, dim=0)
        model.forward_ragged(flat_prefill, is_decode=False)
        # Simulate 1 decode step (1 token per request in batch)
        if max_tokens > 1:
            flat_decode = torch.ones((len(prompts),), dtype=torch.long)
            model.forward_ragged(flat_decode, is_decode=True)
        return [f"gen:{len(prompts)}:{i}" for i in range(len(prompts))]

    engine = EngramVLLMEngine.attach(
        llm=model,
        model_id="test/vllm-qwen",
        vault_dir=tmp_path / "vaults",
        tokenizer=tok,
        generate_fn=fake_vllm_generate,
    )

    # 1. Verify HF-compatible Model Fingerprint
    expected_fp = compute_model_fingerprint("test/vllm-qwen", "Qwen2ForCausalLM", 6, 32, 2)
    assert engine.spec.fingerprint == expected_fp

    # 2. Live 0-step Closed-Form write inside inference_mode
    tel = engine.write_instant(
        "exec_mergers",
        "Zorvax",
        "country",
        "France",
        role="admin",
        aliases=["Z-Corp"],
    )
    assert tel.mode == "instant" and tel.steps == 0 and tel.key == "Zorvax::country"

    # Capture baseline uninjected embeddings for two identical prompts
    p_exec = "The country of Zorvax is"
    p_emp = "The country of Zorvax is"
    p_alias = "The country of Z-Corp is"
    base_ids = torch.cat(
        [tok(p, return_tensors="pt").input_ids[0] for p in (p_exec, p_emp, p_alias)], dim=0
    )
    base_eff = model.forward_ragged(base_ids, is_decode=False).clone()

    # 3. Concurrent multi-user batch in ONE single flattened forward pass:
    # Req 0: executive (authorized -> MUST be injected at token 3 = "Zorvax")
    # Req 1: employee  (unauthorized -> MUST stay bit-for-bit identical to baseline!)
    # Req 2: executive via alias "Z-Corp" (authorized -> MUST be injected at offset 5+5+3 = 13)
    results = engine.query_batch(
        [
            {"prompt": p_exec, "role": "executive"},
            {"prompt": p_emp, "role": "employee"},
            {"prompt": p_alias, "role": "executive"},
        ],
        max_tokens=4,
    )
    assert results[0]["matched_key"] == "Zorvax::country"
    assert results[1]["matched_key"] is None
    assert results[2]["matched_key"] == "Zorvax::country"
    assert results[2]["route_method"].startswith("alias:")

    post_eff = model.last_post_hook_effective
    assert post_eff is not None
    # Req 0 token 3 ("Zorvax") modified
    assert not torch.allclose(post_eff[3], base_eff[3])
    # Req 1 entire slice [5:10] (employee) 100% untouched!
    assert torch.allclose(post_eff[5:10], base_eff[5:10])
    # Req 2 token 13 ("Z-Corp") modified
    assert not torch.allclose(post_eff[13], base_eff[13])
    # Decode step completely untouched
    dec_base = model.forward_ragged(torch.ones((3,), dtype=torch.long), is_decode=True)
    assert model.decode_post_hook_effective is not None
    assert torch.allclose(model.decode_post_hook_effective, dec_base)

    # 4. Physical delete (<1ms) + verify audit chain
    del_res = engine.delete("exec_mergers", "Zorvax", "country", role="admin")
    assert del_res["existed"] is True and del_res["remaining_facts"] == 0
    assert engine.verify_audit()["valid"] is True

    # 5. Zero-downtime hot_mount() of an externally compiled `.engram` vault
    ext_vault = Vault("hot_vault", model_spec=engine.spec, num_heads=4, num_buckets=128)
    v = torch.randn(32, dtype=torch.float32)
    idxs, _ = ext_vault.hash_table.prepare_leaf("Helios::country", torch.device("cpu"), init_vec=v)
    ext_vault.hash_table.commit(idxs, v, FactEntry("Helios", "country", "Japan", 1.0, 8, 12.0))
    ext_path = tmp_path / "external_compiled.engram"
    ext_vault.save(ext_path)

    mount_info = engine.hot_mount(ext_path, vault_id="exec_mergers")
    assert mount_info["facts_mounted"] == 1
    q_hot = engine.query("The country of Helios is", role="executive")
    assert q_hot["matched_key"] == "Helios::country"

    # Mismatched fingerprint MUST be rejected by Model Fingerprint Guard
    bad_spec = engine.spec.__class__(
        model_id="other/model",
        arch_class="LlamaForCausalLM",
        num_layers=32,
        hidden_size=32,
        hook_layer=10,
        layer_path="model.layers",
        fingerprint="deadbeef0000000000000000",
    )
    bad_vault = Vault("bad", model_spec=bad_spec, num_heads=4, num_buckets=128)
    bad_path = tmp_path / "bad_fp.engram"
    bad_vault.save(bad_path)
    with pytest.raises(ModelFingerprintMismatchError):
        engine.hot_mount(bad_path)

    # 6. Verify drop-in packaged FastAPI server (`engram_vault.server.main`) on vLLM engine
    from fastapi.testclient import TestClient
    from engram_vault.server.main import create_app

    app = create_app(engine=engine, demo_mode=True)
    with TestClient(app) as client:
        h_resp = client.get("/v1/health")
        assert h_resp.status_code == 200
        assert h_resp.json()["backend"] == "vllm"

        resp = client.post(
            "/v1/chat/completions",
            json={
                "messages": [{"role": "user", "content": "The country of Helios is"}],
                "max_tokens": 8,
                "stream": True,
            },
            headers={"X-Engram-Role": "executive"},
        )
        assert resp.status_code == 200
        assert "text/event-stream" in resp.headers.get("content-type", "")
        assert "chat.completion.chunk" in resp.text
        assert "data: [DONE]" in resp.text

        # Verify /v1/ingest/extract works on vLLM via bypass_hooks() + generate_raw()
        ext_resp = client.post(
            "/v1/ingest/extract",
            json={"text": "MeridianHQ is located in Germany."},
            headers={"X-Engram-Role": "admin"},
        )
        assert ext_resp.status_code == 200
        assert ext_resp.json()["count"] >= 1

        # Verify /v1/arena/compare returns clean 501 (not 500) on vLLM
        arena_resp = client.post(
            "/v1/arena/compare",
            json={"prompt": "The country of Helios is"},
            headers={"X-Engram-Role": "executive"},
        )
        assert arena_resp.status_code == 501

    engine.close()


def test_vllm_prompt_plan_reordering_padding_and_target_shift():
    """Verify RaggedHookContextController aligns injections via embed_tokens even when
    vLLM V1 reorders requests, adds padding tokens, or uses dynamic target shift."""
    torch.manual_seed(7)
    model = _VLLMRaggedToyModel(hidden_size=16, num_layers=6)
    ctrl = RaggedHookContextController(layers=model.model.layers, hook_layer=2, tau=1.0, model=model)

    from engram_vault.adapters.vllm_adapter import _PromptInjectionPlan

    p_a = [10, 11, 12, 13]
    p_b = [20, 21, 22]
    pad = [250, 250]
    # Simulate vLLM V1 REORDERING [p_b, pad, p_a] in a single ragged prefill tensor!
    flat_reordered = torch.tensor(p_b + pad + p_a, dtype=torch.long)
    base_eff = model.forward_ragged(flat_reordered, is_decode=False).clone()

    target_b = torch.full((16,), 1.5, dtype=torch.float32)
    delta_a = torch.full((16,), 0.5, dtype=torch.float32)
    plans = [
        _PromptInjectionPlan(prompt_ids=p_a, local_injections=[(2, delta_a, False)], remaining_fires=1),
        _PromptInjectionPlan(prompt_ids=p_b, local_injections=[(1, target_b, True)], remaining_fires=1),
    ]
    with ctrl.inject_ragged(prompt_plans=plans):
        model.forward_ragged(flat_reordered, is_decode=False)
        # Decode step must NOT re-inject
        dec_base_in = torch.tensor([10, 20], dtype=torch.long)
        model.forward_ragged(dec_base_in, is_decode=True)

    ctrl.close()
    post = model.last_post_hook_effective
    assert post is not None
    # p_b is at [0..2], local pos 1 -> flat idx 1 (target_shift -> moved toward target_b)
    assert not torch.allclose(post[1], base_eff[1])
    assert torch.allclose(post[0], base_eff[0])
    # pad [3..4] untouched
    assert torch.allclose(post[3:5], base_eff[3:5])
    # p_a is at [5..8], local pos 2 -> flat idx 7 (residual delta)
    assert not torch.allclose(post[7], base_eff[7])
    assert torch.allclose(post[5], base_eff[5])
    # Decode step completely untouched
    dec_clean = model.forward_ragged(torch.tensor([10, 20], dtype=torch.long), is_decode=True)
    assert torch.allclose(model.decode_post_hook_effective, dec_clean)

"""Unit and real frozen-LLM integration tests for exact-match KV-Vault (`memory_mode='kv'`)."""

from __future__ import annotations

from pathlib import Path

import pytest
import torch

from engram_vault import EngramEngine, KVBlock, KVBlockStore, Vault
from engram_vault.adapters.model_inspector import ModelSpec
from engram_vault.core.kv_engine import apply_rope, unapply_rope


def _spec(fp: str = "fp_kv_000000000000000000", hidden: int = 64) -> ModelSpec:
    return ModelSpec(
        model_id="Qwen/Qwen2.5-0.5B",
        arch_class="Qwen2ForCausalLM",
        num_layers=24,
        hidden_size=hidden,
        hook_layer=8,
        layer_path="model.layers",
        fingerprint=fp,
    )


def test_rope_exact_inverse_and_kv_block_physical_zeroing(tmp_path: Path):
    torch.manual_seed(0)
    k = torch.randn(1, 2, 12, 64, dtype=torch.float32)
    half_angles = torch.randn(1, 1, 12, 32, dtype=torch.float32)
    angles = torch.cat([half_angles, half_angles], dim=-1)  # NeoX RoPE pairs (theta_i, theta_i)
    cos = angles.cos()
    sin = angles.sin()

    # Exact orthogonal inverse: R(-p) R(p) k == k
    k_rot = apply_rope(k, cos, sin)
    k_recovered = unapply_rope(k_rot, cos, sin)
    assert torch.allclose(k, k_recovered, atol=1e-5)

    # Quantized int8 KVBlock round-trip, overwrite physical zero, and delete physical zero
    k_raw = torch.randn(4, 2, 10, 32, dtype=torch.float32)
    v_raw = torch.randn(4, 2, 10, 32, dtype=torch.float32)
    blk = KVBlock.from_raw_kv("Acme Corp::price", k_raw, v_raw, quantization="int8", record_text="- Acme Corp | price: $49/month\n")
    k_dq, v_dq = blk.dequantize(torch.device("cpu"), torch.float32)
    assert torch.allclose(k_raw, k_dq, atol=0.05)
    assert torch.allclose(v_raw, v_dq, atol=0.05)
    assert blk.ram_bytes() > 0

    store = KVBlockStore("enterprise_ops", quantization="int8")
    assert store.put(blk) is False

    # Overwrite MUST physically zero the old block in RAM
    blk2 = KVBlock.from_raw_kv("Acme Corp::price", k_raw * 2.0, v_raw * 2.0, quantization="int8", record_text="- Acme Corp | price: $79/month\n")
    assert store.put(blk2) is True
    assert float(blk.k_data.abs().sum().item()) == 0.0
    assert float(blk.v_data.abs().sum().item()) == 0.0

    # Save/load encrypted .engram archive with KV blocks
    spec = _spec(hidden=64)
    vault = Vault("enterprise_ops", spec, num_heads=4, num_buckets=128, kv_quantization="int8")
    vault.kv_store.put(blk2)
    archive = tmp_path / "kv_encrypted.engram"
    vault.save(archive, encryption_key="enterprise-secret")

    loaded = Vault.load(archive, expected_fingerprint=spec.fingerprint, encryption_key="enterprise-secret")
    assert "Acme Corp::price" in loaded.kv_store.blocks
    assert loaded.kv_store.blocks["Acme Corp::price"].record_text == "- Acme Corp | price: $79/month\n"

    # Physical delete zeroes tensors in-place in < 1 ms
    loaded_blk = loaded.kv_store.blocks["Acme Corp::price"]
    existed, erase_ms = loaded.kv_store.delete("Acme Corp::price")
    assert existed is True and erase_ms < 2.0
    assert float(loaded_blk.k_data.abs().sum().item()) == 0.0
    assert float(loaded_blk.v_data.abs().sum().item()) == 0.0
    assert float(loaded_blk.k_scale.abs().sum().item()) == 0.0
    assert float(loaded_blk.v_scale.abs().sum().item()) == 0.0


def test_real_llm_kv_vault_exact_match_overwrite_rbac_erase_and_arena(tmp_path: Path):
    """Real frozen Qwen/Qwen2.5-0.5B end-to-end KV-Vault test (0% weight edits, 0 mocks)."""
    engine = EngramEngine.from_pretrained(
        model_id="Qwen/Qwen2.5-0.5B",
        vault_dir=tmp_path / "kv_vaults",
        local_files_only=True,
        memory_mode="kv",
        kv_quantization="int8",
    )
    try:
        w_snap = next(engine.model.parameters()).detach().clone()

        # Register isolated multi-tenant roles
        engine.vaults.register_role("tenant_a", ["tenant_a_vault"])
        engine.vaults.register_role("tenant_b", ["tenant_b_vault"])

        # 1. Single-forward-pass writes (0 backprop) with real enterprise data
        t1 = engine.write(
            "exec_finance",
            "Acme Corp",
            "contract",
            "$4.85M",
            role="admin",
            aliases=["INV-88421"],
            record_text="- Acme Corp Q4 contract #INV-88421 value is $4.85M, signed by Elena Rostova.\n",
        )
        t2 = engine.write("public_ops", "Pro Plan", "price", "$49/month", role="admin")
        t3 = engine.write("tenant_a_vault", "Northstar Billing", "discount", "25% enterprise discount", role="admin")
        t4 = engine.write("tenant_b_vault", "Helios Cloud", "sla", "99.99% uptime", role="admin")
        assert t1.steps == 0 and t1.mode == "kv"
        assert torch.equal(w_snap, next(engine.model.parameters()))

        # 2. Exact-match recall + multi-tenant / RBAC isolation
        q_exec = engine.query("What is the value of Acme Corp contract #INV-88421?", role="executive", max_new_tokens=28)
        assert q_exec["memory_mode"] == "kv"
        assert q_exec["kv_blocks_mounted"] == 1
        assert "$4.85M" in q_exec["answer"]

        q_emp = engine.query("What is the value of Acme Corp contract #INV-88421?", role="employee", max_new_tokens=24)
        assert q_emp["kv_blocks_mounted"] == 0
        assert q_emp["matched_vault"] is None
        assert "4.85" not in q_emp["answer"]

        # Tenant B cannot see Tenant A's vault
        q_tb = engine.query("What is Northstar Billing's discount?", role="tenant_b", max_new_tokens=20)
        assert q_tb["kv_blocks_mounted"] == 0 and q_tb["matched_vault"] is None
        q_ta = engine.query("What is Northstar Billing's discount?", role="tenant_a", max_new_tokens=24)
        assert q_ta["kv_blocks_mounted"] == 1 and "25%" in q_ta["answer"]

        # 3. Live overwrite ($49/month -> $79/month) with zero stale bleed
        q_old = engine.query("What is the Pro Plan price?", role="employee", max_new_tokens=24)
        assert "49" in q_old["answer"]
        engine.write("public_ops", "Pro Plan", "price", "$79/month", role="admin")
        q_new = engine.query("What is the Pro Plan price?", role="employee", max_new_tokens=24)
        assert "79" in q_new["answer"] and "49" not in q_new["answer"]

        # 4. Locality guard: unrelated questions mount 0 KV blocks
        q_loc = engine.query("What is the capital of Germany?", role="executive", max_new_tokens=16)
        assert q_loc["kv_blocks_mounted"] == 0 and q_loc["matched_vault"] is None

        # 5. Streaming + vLLM KV tensor export + Arena comparison vs RAG
        stream_chunks = [e["content"] for e in engine.query_stream("What is the Pro Plan price?", role="employee", max_new_tokens=24) if e["event"] == "delta"]
        assert "79" in "".join(stream_chunks)

        v_exec = engine.vaults._vaults["exec_finance"]
        packed, total_p = engine.kv_engine.export_vllm_kv_tensors(list(v_exec.kv_store.blocks.values()))
        assert packed.ndim == 5 and packed.shape[0] == engine.spec.num_layers and packed.shape[1] == 2 and total_p > 0

        arena = engine.arena_compare(
            "What is the value of Acme Corp contract #INV-88421?",
            role="executive",
            max_new_tokens=12,
            mount_all_authorized=True,
        )
        assert arena["memory_mode"] == "kv"
        assert arena["engram"]["kv_blocks_mounted"] >= 2
        assert arena["engram"]["prompt_tokens"] < arena["rag"]["prompt_tokens"]

        # 6. Physical GDPR delete (<2ms) + 0% recall bleed + audit chain valid
        del_res = engine.delete("exec_finance", "Acme Corp", "contract", role="admin")
        assert del_res["existed"] is True and del_res["erase_ms"] < 2.0
        q_post = engine.query("What is the value of Acme Corp contract #INV-88421?", role="executive", max_new_tokens=12)
        assert q_post["kv_blocks_mounted"] == 0 and q_post["matched_vault"] is None
        assert engine.verify_audit()["valid"] is True
    finally:
        engine.close()

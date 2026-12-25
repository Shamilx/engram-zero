"""Fast CPU-only unit tests for engram_vault SDK, Sparse v2 storage, RBAC, Audit Chain, and CLI."""

from __future__ import annotations

import json
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pytest
import torch
import torch.nn as nn

from engram_vault import AuditRecord, ModelFingerprintMismatchError, Vault
from engram_vault.adapters.model_inspector import ModelSpec, inspect_model
from engram_vault.adapters.token_locator import find_entity_final_token_pos
from engram_vault.core.hash_table import FactEntry, MultiHeadHashTable
from engram_vault.core.hook_context import HookContextController
from engram_vault.storage.vault_manager import AuditLedger, VaultManager


def _spec(fp: str = "fp_a00000000000000000000", hidden: int = 2048, hook_layer: int = 12) -> ModelSpec:
    return ModelSpec(
        model_id="Qwen/Qwen2.5-3B",
        arch_class="Qwen2ForCausalLM",
        num_layers=36,
        hidden_size=hidden,
        hook_layer=hook_layer,
        layer_path="model.layers",
        fingerprint=fp,
    )


def test_sparse_v2_serialization_and_physical_delete(tmp_path: Path):
    spec = _spec(hidden=2048)
    vault = Vault("exec_finance", spec, num_heads=4, num_buckets=4096)
    ht = vault.hash_table
    vec = torch.randn(2048, dtype=torch.float32)

    idxs, _ = ht.prepare_leaf(ht.make_key("Zorvax", "country"), torch.device("cpu"), init_vec=vec)
    ht.commit(idxs, vec, FactEntry("Zorvax", "country", "France", 1.0, 8, 120.0))

    archive = tmp_path / "exec_finance.engram"
    vault.save(archive)
    # Dense fp32 RAM table is 32 MB, but Sparse v2 .engram archive with 1 fact must be < 50 KB
    assert ht.ram_mb() == 32.0
    assert archive.stat().st_size < 50 * 1024

    reloaded = Vault.load(archive, expected_fingerprint=spec.fingerprint)
    v_loaded = reloaded.hash_table.read_vector("Zorvax::country", torch.device("cpu"), torch.float32)
    assert torch.allclose(vec, v_loaded)

    existed, erase_ms = reloaded.hash_table.delete_key("Zorvax", "country")
    assert existed is True
    assert erase_ms < 5.0
    v_zero = reloaded.hash_table.read_vector("Zorvax::country", torch.device("cpu"), torch.float32)
    assert float(v_zero.abs().sum().item()) == 0.0


def test_model_fingerprint_guard_and_encrypted_ledger(tmp_path: Path):
    spec_a = _spec(fp="fp_model_A_0000000000000", hidden=64)
    vault = Vault("sec_vault", spec_a, num_heads=4, num_buckets=128)
    vec = torch.ones(64, dtype=torch.float32)
    idxs, _ = vault.hash_table.prepare_leaf("Zorvax::country", torch.device("cpu"), init_vec=vec)
    vault.hash_table.commit(idxs, vec, FactEntry("Zorvax", "country", "France", 1.0, 4, 10.0))

    archive = tmp_path / "sec_vault.engram"
    vault.save(archive, encryption_key="top-secret-key")

    # Wrong fingerprint rejected by Model Fingerprint Guard
    with pytest.raises(ModelFingerprintMismatchError):
        Vault.load(archive, expected_fingerprint="fp_model_B_9999999999999", encryption_key="top-secret-key")

    # Missing or wrong encryption key rejected
    with pytest.raises(ValueError):
        Vault.load(archive, expected_fingerprint=spec_a.fingerprint)
    with pytest.raises(ValueError):
        Vault.load(archive, expected_fingerprint=spec_a.fingerprint, encryption_key="wrong-key")

    # Correct key + fingerprint succeeds
    ok_vault = Vault.load(archive, expected_fingerprint=spec_a.fingerprint, encryption_key="top-secret-key")
    assert ok_vault.hash_table.entries["Zorvax::country"].value == "France"


def test_rbac_and_audit_chain_tamper_detection(tmp_path: Path):
    spec = _spec(hidden=64)
    mgr = VaultManager(model_spec=spec, vault_dir=tmp_path, num_buckets=128)

    # Analyst cannot read/write/delete exec_finance
    assert mgr.authorized_vault_ids("analyst") == ["public_ops"]
    assert set(mgr.authorized_vault_ids("executive")) == {"public_ops", "exec_finance"}
    with pytest.raises(PermissionError):
        mgr.list_vault_facts("exec_finance", role="analyst")

    # Audit log recorded ACCESS_DENIED and chain is valid
    chain = mgr.audit.verify_chain()
    assert chain["valid"] is True and chain["entries"] >= 1

    # Tamper with 1 entry in audit_log.jsonl and verify detection
    log_path = tmp_path / "audit_log.jsonl"
    lines = log_path.read_text(encoding="utf-8").splitlines()
    tampered = json.loads(lines[0])
    tampered["role"] = "admin"
    lines[0] = json.dumps(tampered)
    log_path.write_text("\n".join(lines) + "\n", encoding="utf-8")

    bad_chain = AuditLedger(log_path).verify_chain()
    assert bad_chain["valid"] is False
    assert bad_chain["broken_at"] == 1


def test_token_locator_fast_and_fallback():
    class FakeFastTokenizer:
        is_fast = True

        def __call__(self, text, return_offsets_mapping=False, add_special_tokens=True):
            # Tokens: ["The", " country", " of", " Zor", "vax", " is"]
            offsets = [(0, 3), (3, 11), (11, 14), (14, 18), (18, 21), (21, 24)]
            return {"input_ids": [1, 2, 3, 4, 5, 6], "offset_mapping": offsets}

        def decode(self, ids):
            table = {1: "The", 2: " country", 3: " of", 4: " Zor", 5: "vax", 6: " is"}
            return "".join(table[i] for i in ids)

    ids = torch.tensor([1, 2, 3, 4, 5, 6], dtype=torch.long)
    pos = find_entity_final_token_pos(FakeFastTokenizer(), "The country of Zorvax is", ids, "Zorvax")
    assert pos == 4  # final subword "vax"


def test_contextvars_hook_thread_isolation():
    layers = nn.ModuleList([nn.Identity(), nn.Identity(), nn.Identity()])
    ctrl = HookContextController(layers=layers, hook_layer=1, tau=1.0)
    x = torch.ones((1, 4, 16), dtype=torch.float32)

    def _worker(val: float) -> float:
        vec = torch.full((16,), val, dtype=torch.float32)
        with ctrl.inject(token_pos=2, vector=vec):
            out = layers[1](x)
        return float(out[0, 2, 0].item())

    with ThreadPoolExecutor(max_workers=4) as ex:
        r_pos, r_neg = list(ex.map(_worker, [2.0, -2.0]))
    ctrl.close()
    assert r_pos > 1.0 and r_neg < 1.0


def test_cli_bench_and_inspect(tmp_path: Path):
    res = subprocess.run(
        [sys.executable, "-m", "engram_vault.cli", "bench", "--hidden-size", "128", "--num-buckets", "256", "--num-facts", "20", "--json"],
        capture_output=True,
        text=True,
        check=True,
    )
    data = json.loads(res.stdout)
    assert data["format"] == "2.0-sparse"
    assert data["sparse_disk_kb"] > 0

    spec = _spec(hidden=64)
    v = Vault("demo", spec, num_heads=4, num_buckets=128)
    p = tmp_path / "demo.engram"
    v.save(p)
    insp = subprocess.run(
        [sys.executable, "-m", "engram_vault.cli", "inspect", str(p)],
        capture_output=True,
        text=True,
        check=True,
    )
    info = json.loads(insp.stdout)
    assert info["header"]["vault_id"] == "demo"
    assert info["header"]["model_fingerprint"] == spec.fingerprint


def test_resilient_json_extractor_parser():
    from engram_vault.ingestion import parse_extracted_json

    messy = """```json
    [
      {"entity": "ProjectValkyrie", "relation": "country", "value": "Spain", "source_span": "old"},
      {"entity": "ProjectValkyrie", "relation": "country", "value": "France", "source_span": "updated",},
      {"entity": "HeliosTarget", "relation": "country", "value": "Italy", "source_span": "hq"},
    """
    facts = parse_extracted_json(messy)
    assert len(facts) == 2
    by_ent = {f.entity: f.value for f in facts}
    # Must deduplicate keeping the LATEST statement (France, not Spain)
    assert by_ent["ProjectValkyrie"] == "France"
    assert by_ent["HeliosTarget"] == "Italy"


def test_api_key_hashing_and_erasure_certificate(tmp_path: Path):
    from engram_vault.security import ApiKeyStore

    ks = ApiKeyStore(tmp_path / "api_keys.json")
    plaintext, rec = ks.generate_key(role="executive", label="ceo-agent")
    assert plaintext.startswith("evk_")
    # Plaintext key MUST NEVER appear on disk
    raw_disk = (tmp_path / "api_keys.json").read_text(encoding="utf-8")
    assert plaintext not in raw_disk
    assert rec.key_sha256 in raw_disk
    assert ks.resolve(plaintext).role == "executive"
    assert ks.resolve("evk_invalid") is None

    # Erasure certificate schema check (zero plaintext PII)
    ledger = AuditLedger(tmp_path / "audit.jsonl")
    del_rec = ledger.append(
        action="DELETE",
        vault_id="exec_mergers",
        key_hash="abcd1234ef567890",
        latency_ms=0.084,
        operator="admin",
        role="admin",
        detail="existed=True",
    )
    cert = ledger.generate_erasure_certificate(del_rec.entry_hash, model_fingerprint="fp_test_123")
    assert cert is not None
    assert cert["event_type"] == "PHYSICAL_WEIGHT_SLICE_ZEROING"
    assert cert["key_sha256"] == "abcd1234ef567890"
    assert cert["chain_verified"] is True
    assert cert["model_fingerprint"] == "fp_test_123"


def test_elastic_resize_multi_entity_route_and_pos0_prefill_guard():
    from engram_vault.core.router import VaultRouter

    # 1. Elastic bucket resizing preserves exact float32 vectors
    ht = MultiHeadHashTable("elastic", hidden_size=32, num_heads=4, num_buckets=128, auto_resize=True, max_buckets=512, resize_occupancy_threshold=0.5)
    v1 = torch.randn(32, dtype=torch.float32)
    idxs1, _ = ht.prepare_leaf("Project::country", torch.device("cpu"), init_vec=v1)
    ht.commit(idxs1, v1, FactEntry("Project", "country", "Spain", 1.0, 0, 1.0))

    v2 = torch.randn(32, dtype=torch.float32)
    idxs2, _ = ht.prepare_leaf("ProjectValkyrie::country", torch.device("cpu"), init_vec=v2)
    ht.commit(idxs2, v2, FactEntry("ProjectValkyrie", "country", "France", 1.0, 0, 1.0))
    assert ht.num_buckets == 256
    assert torch.allclose(v1, ht.read_vector("Project::country", torch.device("cpu"), torch.float32))
    assert torch.allclose(v2, ht.read_vector("ProjectValkyrie::country", torch.device("cpu"), torch.float32))

    # 2. Multi-entity non-overlapping routing ("ProjectValkyrie" beats substring "Project", plus second entity)
    v3 = torch.randn(32, dtype=torch.float32)
    idxs3, _ = ht.prepare_leaf("HeliosTarget::country", torch.device("cpu"), init_vec=v3)
    ht.commit(idxs3, v3, FactEntry("HeliosTarget", "country", "Italy", 1.0, 0, 1.0))

    routes = VaultRouter().route_all("Compare ProjectValkyrie and HeliosTarget.", {"elastic": ht})
    assert [r.key for r in routes] == ["ProjectValkyrie::country", "HeliosTarget::country"]

    # 3. HookContextController: multi-pos inject_many + pos==0 only_prefill guard
    layers = nn.ModuleList([nn.Identity(), nn.Identity(), nn.Identity()])
    ctrl = HookContextController(layers=layers, hook_layer=1, tau=1.0)
    with ctrl.inject_many([(0, torch.full((16,), 2.0)), (2, torch.full((16,), -2.0))], only_prefill=True):
        prefill_out = layers[1](torch.ones((1, 4, 16), dtype=torch.float32))
        decode_step_out = layers[1](torch.ones((1, 1, 16), dtype=torch.float32))
    ctrl.close()
    assert float(prefill_out[0, 0, 0].item()) > 1.0
    assert float(prefill_out[0, 2, 0].item()) < 1.0
    assert float(decode_step_out[0, 0, 0].item()) == 1.0


def test_collision_safe_delete_api_key_hot_reload_and_corrupt_audit(tmp_path: Path):
    from engram_vault.security import ApiKeyStore

    # 1. Collision-safe delete: 1 bucket forces 100% collision between A and B
    ht = MultiHeadHashTable("coll", hidden_size=16, num_heads=4, num_buckets=1)
    v_a = torch.full((16,), 1.0, dtype=torch.float32)
    v_b = torch.full((16,), 5.0, dtype=torch.float32)
    idx_a, _ = ht.prepare_leaf("KeyA::country", torch.device("cpu"), init_vec=v_a)
    ht.commit(idx_a, v_a, FactEntry("KeyA", "country", "France", 1.0, 0, 1.0))
    idx_b, _ = ht.prepare_leaf("KeyB::country", torch.device("cpu"), init_vec=v_b)
    ht.commit(idx_b, v_b, FactEntry("KeyB", "country", "Japan", 2.0, 0, 1.0))

    # Deleting KeyA (already overwritten by KeyB) must NOT corrupt KeyB's live slice
    ht.delete_key("KeyA", "country")
    assert torch.allclose(ht.read_vector("KeyB::country", torch.device("cpu"), torch.float32), v_b)
    # Deleting KeyB (the current owner) MUST physically zero the slice
    ht.delete_key("KeyB", "country")
    assert float(ht.table.abs().sum().item()) == 0.0

    # 2. ApiKeyStore live mtime hot-reload + revocation across independent instances
    key_file = tmp_path / "api_keys.json"
    server_store = ApiKeyStore(key_file)
    cli_store = ApiKeyStore(key_file)
    pt, rec = cli_store.generate_key(role="executive", label="hot-reload")
    assert server_store.resolve(pt) is not None and server_store.resolve(pt).role == "executive"
    assert cli_store.revoke_key(rec.key_id) is True
    assert server_store.resolve(pt) is None

    # 3. Truncated/corrupt JSONL audit line returns valid=False instead of crashing
    audit_path = tmp_path / "audit.jsonl"
    ledger = AuditLedger(audit_path)
    ledger.append("WRITE", "public_ops", "abc123", 1.0, "op", "admin")
    with audit_path.open("a", encoding="utf-8") as f:
        f.write('{"seq": 2, "broken_json": \n')
    res = ledger.verify_chain()
    assert res["valid"] is False and res["broken_at"] == 2
    assert len(ledger.read_recent(limit=10)) == 1


def test_inverted_router_index_and_uncommitted_prepare_leaf():
    import time
    from engram_vault.core.router import VaultRouter

    # 1. prepare_leaf without commit must NOT pollute slot_keys or occupancy
    ht = MultiHeadHashTable("router_scale", hidden_size=16, num_heads=4, num_buckets=256)
    ht.prepare_leaf("AbortedEntity::country", torch.device("cpu"), init_vec=torch.ones(16))
    assert ht.occupancy_rate() == 0.0
    assert len(ht.slot_keys) == 0

    # 2. Populate 3,000 entities + edge-case punctuation/word-boundary entities
    vec = torch.ones(16, dtype=torch.float32)
    for i in range(3000):
        ent = f"BulkNode{i:04d}"
        idxs, _ = ht.prepare_leaf(f"{ent}::status", torch.device("cpu"), init_vec=vec)
        ht.commit(idxs, vec, FactEntry(ent, "status", "ok", float(i), 0, 0.1))

    for ent in ("cat", "ACME-Corp", "Project X-9"):
        idxs, _ = ht.prepare_leaf(f"{ent}::owner", torch.device("cpu"), init_vec=vec)
        ht.commit(idxs, vec, FactEntry(ent, "owner", "Alice", 9999.0, 0, 0.1))

    router = VaultRouter()
    # Warm index once
    first_hits = router.route_all("Check ACME-Corp and Project X-9 category.", {"v": ht})
    assert [r.entity for r in first_hits] == ["ACME-Corp", "Project X-9"]  # "cat" must NOT match "category"

    # Cached O(|prompt|) lookup over 3,003 entities must stay sub-5ms
    t0 = time.perf_counter()
    hits = router.route_all("Status of BulkNode2999 and ACME-Corp?", {"v": ht})
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    assert [r.entity for r in hits] == ["BulkNode2999", "ACME-Corp"]
    assert elapsed_ms < 5.0

    # Index invalidates automatically when an entity is deleted
    ht.delete_key("ACME-Corp", "owner")
    hits_after = router.route_all("Status of BulkNode2999 and ACME-Corp?", {"v": ht})
    assert [r.entity for r in hits_after] == ["BulkNode2999"]


def test_open_world_semantic_router_aliases_and_locality_guard():
    import torch.nn.functional as F
    from engram_vault.core.router import VaultRouter

    ht = MultiHeadHashTable("corp", hidden_size=16, num_heads=4, num_buckets=128)
    vec = torch.ones(16, dtype=torch.float32)
    sig_ceo = F.normalize(torch.tensor([1.0, 0.2, 0.0, 0.0] + [0.0] * 12), dim=0)
    sig_budget = F.normalize(torch.tensor([0.0, 0.0, 1.0, 0.2] + [0.0] * 12), dim=0)

    i1, _ = ht.prepare_leaf("Acme Corp::ceo", torch.device("cpu"), init_vec=vec)
    ht.commit(
        i1,
        vec,
        FactEntry(
            "Acme Corp",
            "ceo",
            "Elena Rostova",
            1.0,
            0,
            0.1,
            aliases=["Acme", "the company"],
            semantic_sig=sig_ceo.tolist(),
        ),
    )
    i2, _ = ht.prepare_leaf("Project Orion::budget", torch.device("cpu"), init_vec=vec)
    ht.commit(
        i2,
        vec,
        FactEntry(
            "Project Orion",
            "budget",
            "$4.2M",
            2.0,
            0,
            0.1,
            semantic_sig=sig_budget.tolist(),
        ),
    )

    router = VaultRouter()

    # 1. Alias match: "Acme" resolves to canonical "Acme Corp::ceo" and preserves matched_text="Acme"
    r_alias = router.route("Who is the chief executive of Acme?", {"corp": ht})
    assert r_alias is not None
    assert r_alias.key == "Acme Corp::ceo"
    assert r_alias.matched_text == "Acme"
    assert r_alias.method.startswith("alias:")

    # 2. Dynamic add_alias() refreshes router index immediately
    assert ht.add_alias("Acme Corp", "şirkət") is True
    r_az = router.route("Bizim şirkət kim tərəfindən idarə olunur?", {"corp": ht})
    assert r_az is not None and r_az.key == "Acme Corp::ceo" and r_az.matched_text == "şirkət"

    # 3. Open-world semantic + multilingual relation synonym fallback (zero entity mention)
    r_sem = router.route(
        "Şirkətin rəhbəri kimdir?",
        {"corp": ht},
        semantic_fn=lambda _p: sig_ceo,
    )
    assert r_sem is not None
    assert r_sem.key == "Acme Corp::ceo"
    assert r_sem.method == "open_world_semantic"
    assert r_sem.matched_text is None

    # 4. Anisotropy / locality guard: unrelated prompt with 0.70 baseline cosine must NOT inject
    anisotropic_unrelated = F.normalize(
        0.70 * sig_ceo + 0.71 * F.normalize(torch.tensor([0.0] * 12 + [1.0, 0.0, 0.0, 0.0]), dim=0),
        dim=0,
    )
    r_loc = router.route(
        "What is 2 + 2?",
        {"corp": ht},
        semantic_fn=lambda _p: anisotropic_unrelated,
    )
    assert r_loc is None


def test_extractor_rejects_binary_extensions_and_packaged_server_imports():
    from engram_vault.ingestion.extractor import read_document_text
    from engram_vault.server.main import create_app

    assert callable(create_app)
    assert read_document_text("notes.txt", b"hello") == "hello"
    assert read_document_text("README", b"plain") == "plain"
    with pytest.raises(ValueError):
        read_document_text("malware.exe", b"\x00\x01\x02")
    with pytest.raises(ValueError):
        read_document_text("photo.png", b"\x89PNG")

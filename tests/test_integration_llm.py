"""Real frozen-LLM end-to-end integration tests (zero mocks, offline Qwen/Qwen2.5-0.5B)."""

from __future__ import annotations

from pathlib import Path

import torch
from fastapi.testclient import TestClient

from api.main import create_app
from engram_vault import EngramEngine, Vault, WriteMode


def test_real_frozen_llm_write_rbac_delete_migrate_and_api(tmp_path: Path):
    engine = EngramEngine.from_pretrained(
        model_id="Qwen/Qwen2.5-0.5B",
        vault_dir=tmp_path / "v1_vaults",
        local_files_only=True,
        hook_layer=8,
    )
    try:
        w_snap = next(engine.model.parameters()).detach().clone()

        # 1. Pos-0 attention-sink calibration
        sink = engine.calibrate_sink("France")
        assert sink["context_pos_norm"] > 0

        # 2. Write conflicting attributes into exec_finance (verifies prefix_cached suffix path)
        t1 = engine.write("exec_finance", "Zorvax", "country", "France", role="admin", mode=WriteMode.FAST)
        t2 = engine.write("exec_finance", "Zorvax", "language", "Japanese", role="admin", mode=WriteMode.FAST)
        assert t1.steps == 4 and t2.steps == 4
        assert t1.prefix_cached is True and t2.prefix_cached is True
        assert torch.equal(w_snap, next(engine.model.parameters()))

        # 2b. Batch write + multi-entity query in one forward pass
        batch_tels = engine.write_batch(
            "exec_finance",
            [("HeliosNode", "country", "Italy"), ("AtlasNode", "country", "Germany")],
            role="admin",
            mode=WriteMode.INSTANT,
        )
        assert len(batch_tels) == 2
        q_multi = engine.query("Compare HeliosNode and AtlasNode.", role="executive", max_new_tokens=6)
        assert q_multi["matched_keys"] == ["HeliosNode::country", "AtlasNode::country"]

        # 3. Executive query routes cleanly to exec_finance; Analyst is blocked
        q_exec = engine.query("The country of Zorvax is", role="executive", max_new_tokens=8)
        assert q_exec["matched_vault"] == "exec_finance"
        assert q_exec["matched_key"] == "Zorvax::country"

        q_lang = engine.query("The language spoken by Zorvax is", role="executive", max_new_tokens=8)
        assert q_lang["matched_vault"] == "exec_finance"
        assert q_lang["matched_key"] == "Zorvax::language"

        q_analyst = engine.query("The capital of Zorvax's country is", role="analyst", max_new_tokens=8)
        assert q_analyst["matched_vault"] is None

        # 4. Cross-layer / cross-fingerprint migration (hook_layer=8 -> hook_layer=6)
        src_engram = tmp_path / "v1_vaults" / "exec_finance.engram"
        dst_engram = tmp_path / "migrated_exec_finance.engram"
        engine_target = EngramEngine.attach(
            model=engine.model,
            tokenizer=engine.tokenizer,
            model_id="Qwen/Qwen2.5-0.5B",
            vault_dir=tmp_path / "v2_vaults",
            hook_layer=6,
        )
        try:
            rep = engine_target.migrate(src_engram, dst_engram, mode=WriteMode.INSTANT)
            assert rep.facts_migrated == 4
            assert rep.source_fingerprint != rep.target_fingerprint
            loaded_migrated = Vault.load(dst_engram, expected_fingerprint=engine_target.spec.fingerprint)
            assert len(loaded_migrated.hash_table.entries) == 4
        finally:
            engine_target.close()

        # 5. Thin FastAPI wrapper verification
        app = create_app(engine=engine)
        with TestClient(app) as client:
            h = client.get("/api/health").json()
            assert h["status"] == "ok" and h["model_fingerprint"] == engine.spec.fingerprint

            r_oai = client.post(
                "/v1/chat/completions",
                headers={"X-Engram-Role": "executive"},
                json={"messages": [{"role": "user", "content": "The country of Zorvax is"}], "max_tokens": 6},
            )
            assert r_oai.status_code == 200
            assert r_oai.json()["engram_vault"]["matched_vault"] == "exec_finance"

            # Physical delete via API + Erasure Compliance Certificate download
            r_del = client.request(
                "DELETE",
                "/api/delete",
                headers={"X-Engram-Role": "admin"},
                json={"vault_id": "exec_finance", "entity": "Zorvax", "relation": "country"},
            )
            assert r_del.status_code == 200
            del_json = r_del.json()
            assert del_json["erase_ms"] < 2.0

            v_chain = client.get("/v1/audit/verify").json()
            assert v_chain["valid"] is True and v_chain["total_records"] >= 4

            cert_resp = client.get(f"/v1/audit/certificate/{del_json['audit_hash']}")
            assert cert_resp.status_code == 200
            cert = cert_resp.json()
            assert cert["event_type"] == "PHYSICAL_WEIGHT_SLICE_ZEROING"
            assert cert["chain_verified"] is True

            # Idempotent CRM sync (add, skip, update, prune)
            s1 = client.post(
                "/v1/ingest/sync",
                headers={"X-Engram-Role": "admin"},
                json={
                    "vault_id": "public_ops",
                    "facts": [
                        {"entity": "MeridianHQ", "relation": "country", "value": "Germany"},
                        {"entity": "AtlasBranch", "relation": "country", "value": "Japan"},
                    ],
                    "mode": "instant",
                },
            ).json()
            assert s1["counts"]["added"] == 2 and s1["counts"]["skipped"] == 0

            s2 = client.post(
                "/v1/ingest/sync",
                headers={"X-Engram-Role": "admin"},
                json={
                    "vault_id": "public_ops",
                    "facts": [
                        {"entity": "MeridianHQ", "relation": "country", "value": "Germany"},
                        {"entity": "AtlasBranch", "relation": "country", "value": "Spain"},
                    ],
                    "prune_missing": True,
                    "mode": "instant",
                },
            ).json()
            assert s2["counts"]["skipped"] == 1 and s2["counts"]["updated"] == 1

            # Live Engram vs. In-Context RAG Arena (genuine runs on same frozen model)
            arena = client.post(
                "/v1/arena/compare",
                headers={"X-Engram-Role": "executive"},
                json={"prompt": "The country of MeridianHQ is", "max_new_tokens": 6},
            ).json()
            assert arena["engram"]["injected"] is True
            assert arena["rag"]["facts_stuffed"] >= 2
            assert arena["engram"]["prompt_tokens"] < arena["rag"]["prompt_tokens"]
            assert arena["token_reduction_pct"] > 0.0

        # 6. Production API key enforcement test (demo_mode=False)
        prod_app = create_app(engine=engine, demo_mode=False)
        plaintext_key, _ = engine.api_keys.generate_key(role="employee", label="test-emp")
        with TestClient(prod_app) as prod_client:
            unauth = prod_client.get("/api/vaults")
            assert unauth.status_code == 401
            unauth_extract = prod_client.post("/v1/ingest/extract", json={"text": "Zorvax is in France."})
            assert unauth_extract.status_code == 401
            unauth_audit = prod_client.get("/v1/audit/verify")
            assert unauth_audit.status_code == 401
            authed = prod_client.get("/api/vaults", headers={"Authorization": f"Bearer {plaintext_key}"})
            assert authed.status_code == 200
            assert authed.json()["role"] == "employee"
    finally:
        engine.close()

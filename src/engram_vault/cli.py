"""CLI entrypoint for Engram Vault (`serve`, `inspect`, `migrate`, `bench`, `stress`, `keygen`)."""

from __future__ import annotations

import argparse
import json
import os
import tempfile
import time
from pathlib import Path

import torch

from engram_vault.adapters.model_inspector import ModelSpec
from engram_vault.core.hash_table import FactEntry
from engram_vault.security.auth import ApiKeyStore
from engram_vault.storage.vault import Vault


def run_bench(hidden_size: int = 2048, num_heads: int = 4, num_buckets: int = 4096, num_facts: int = 200) -> dict:
    """Benchmark Sparse v2 .engram disk size, RAM footprint, O(1) read, and physical delete latency."""
    spec = ModelSpec(
        model_id="bench-model",
        arch_class="BenchmarkLM",
        num_layers=36,
        hidden_size=hidden_size,
        hook_layer=12,
        layer_path="model.layers",
        fingerprint="bench0000000000000000000",
    )
    vault = Vault(vault_id="bench", model_spec=spec, num_heads=num_heads, num_buckets=num_buckets)
    ht = vault.hash_table
    dev = torch.device("cpu")
    vec = torch.randn(hidden_size, dtype=torch.float32)

    t0 = time.perf_counter()
    for i in range(num_facts):
        k = ht.make_key(f"Entity_{i}", "attr")
        idxs, _ = ht.prepare_leaf(k, dev, init_vec=vec)
        ht.commit(idxs, vec, FactEntry(entity=f"Entity_{i}", relation="attr", value=f"Val_{i}", updated_at=time.time(), steps=8, write_ms=0.0))
    commit_us = ((time.perf_counter() - t0) / max(1, num_facts)) * 1e6

    t1 = time.perf_counter()
    for i in range(num_facts):
        ht.read_vector(ht.make_key(f"Entity_{i}", "attr"), dev, torch.float32)
    read_us = ((time.perf_counter() - t1) / max(1, num_facts)) * 1e6

    with tempfile.TemporaryDirectory() as td:
        p = Path(td) / "bench.engram"
        ts = time.perf_counter()
        vault.save(p)
        save_ms = (time.perf_counter() - ts) * 1000.0
        disk_kb = p.stat().st_size / 1024.0

        tl = time.perf_counter()
        _ = Vault.load(p, expected_fingerprint=spec.fingerprint)
        load_ms = (time.perf_counter() - tl) * 1000.0

    del_lat = [ht.delete_key(f"Entity_{i}", "attr")[1] for i in range(min(50, num_facts))]
    return {
        "format": ht.FORMAT_VERSION,
        "hidden_size": hidden_size,
        "num_heads": num_heads,
        "num_buckets": num_buckets,
        "num_facts": num_facts,
        "ram_fp32_mb": round(ht.ram_mb(), 2),
        "sparse_disk_kb": round(disk_kb, 2),
        "avg_commit_us": round(commit_us, 2),
        "avg_read_us": round(read_us, 2),
        "avg_delete_ms": round(sum(del_lat) / max(1, len(del_lat)), 5),
        "save_ms": round(save_ms, 2),
        "load_ms": round(load_ms, 2),
    }


def run_stress(
    model_id: str,
    num_facts: int = 50,
    num_buckets: int = 4096,
    mode: str = "instant",
    quantization: str = "none",
    offline: bool = False,
    auto_resize: bool = False,
    report_path: str | Path = "benchmarks/stress_report.json",
) -> dict:
    """High-occupancy scale stress test on a real frozen HuggingFace model."""
    from engram_vault.engine import EngramEngine

    countries = ["France", "Japan", "Italy", "Germany", "Spain", "Brazil", "Canada", "Norway"]
    languages = ["English", "French", "Japanese", "German", "Spanish", "Italian", "Portuguese", "Norwegian"]

    with tempfile.TemporaryDirectory() as td:
        engine = EngramEngine.from_pretrained(
            model_id=model_id,
            vault_dir=td,
            quantization=quantization,
            offline=offline,
            num_buckets=num_buckets,
            auto_resize=auto_resize,
        )
        try:
            vault_id = "stress_bench"
            milestones = sorted({m for m in (10, 50, 100, 250, 500, 1000, 2500, 5000, num_facts) if m <= num_facts})
            milestone_records = []
            write_times_ms = []
            sample_keys = []

            for i in range(1, num_facts + 1):
                ent = f"NodeEntity{i:04d}"
                rel = "country" if i % 2 == 1 else "language"
                val = countries[i % len(countries)] if rel == "country" else languages[i % len(languages)]
                tel = engine.write(vault_id, ent, rel, val, role="admin", operator="stress_cli", mode=mode)
                write_times_ms.append(tel.write_ms)
                if len(sample_keys) < 5:
                    sample_keys.append((ent, rel, val))

                if i in milestones:
                    v = engine.vaults._vaults[vault_id]
                    ht = v.hash_table
                    cur_buckets = ht.num_buckets
                    theoretical_coll = 100.0 * (1.0 - (1.0 - 1.0 / cur_buckets) ** max(0, i - 1))
                    disk_mb = engine.vaults.vault_path(vault_id).stat().st_size / (1024 * 1024)
                    # Measure O(1) decode latency on the first entity at this scale milestone
                    q_ent, q_rel, _ = sample_keys[0]
                    q_res = engine.query(
                        f"The {q_rel} of {q_ent} is", role="admin", vault_ids=[vault_id], max_new_tokens=6
                    )
                    milestone_records.append({
                        "facts_written": i,
                        "current_buckets": cur_buckets,
                        "occupancy_pct": round(ht.occupancy_rate(), 4),
                        "measured_collision_pct": round(ht.collision_rate(), 4),
                        "theoretical_collision_pct": round(theoretical_coll, 4),
                        "avg_write_ms": round(sum(write_times_ms) / len(write_times_ms), 2),
                        "sparse_disk_mb": round(disk_mb, 4),
                        "ram_mb": round(ht.ram_mb(), 2),
                        "decode_latency_ms": q_res["latency_ms"],
                        "prompt_tokens": q_res["prompt_tokens"],
                    })
                    print(
                        f"[stress {i}/{num_facts}] buckets={cur_buckets} | coll={ht.collision_rate():.2f}% | "
                        f"write={sum(write_times_ms)/len(write_times_ms):.1f}ms | "
                        f"decode={q_res['latency_ms']}ms | disk={disk_mb:.3f}MB",
                        flush=True,
                    )

            # Measure physical deletion latency on sample keys
            del_latencies = []
            for ent, rel, _ in sample_keys:
                d = engine.delete(vault_id, ent, rel, role="admin", operator="stress_cli")
                del_latencies.append(d["erase_ms"])

            report = {
                "model_id": engine.spec.model_id,
                "quantization": quantization,
                "hook_layer": f"{engine.spec.hook_layer}/{engine.spec.num_layers}",
                "mode": mode,
                "num_buckets": num_buckets,
                "total_facts": num_facts,
                "avg_write_ms": round(sum(write_times_ms) / max(1, len(write_times_ms)), 2),
                "avg_delete_ms": round(sum(del_latencies) / max(1, len(del_latencies)), 5),
                "milestones": milestone_records,
            }
        finally:
            engine.close()

    out = Path(report_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(prog="engram", description="Engram Vault SDK & Enterprise Server CLI")
    sub = parser.add_subparsers(dest="command", required=True)

    p_serve = sub.add_parser("serve", help="Launch OpenAI-compatible Engram Vault server")
    p_serve.add_argument("--model", default=os.environ.get("ENGRAM_MODEL_ID", "Qwen/Qwen2.5-3B"))
    p_serve.add_argument("--vault-dir", default=os.environ.get("ENGRAM_VAULT_DIR", "./vault_data"))
    p_serve.add_argument("--backend", default=os.environ.get("ENGRAM_BACKEND", "hf"), choices=["hf", "vllm"])
    p_serve.add_argument("--quantization", default="none", choices=["none", "4bit", "8bit"])
    p_serve.add_argument("--host", default="0.0.0.0")
    p_serve.add_argument("--port", type=int, default=8000)
    p_serve.add_argument("--offline", action="store_true")
    p_serve.add_argument("--demo-mode", action="store_true", default=True)
    p_serve.add_argument("--production", action="store_true", help="Strictly enforce cryptographic API keys")

    p_inspect = sub.add_parser("inspect", help="Inspect header, fingerprint, and facts of a .engram file")
    p_inspect.add_argument("path", help="Path to .engram file")
    p_inspect.add_argument("--key", default=os.environ.get("ENGRAM_VAULT_KEY"))

    p_mig = sub.add_parser("migrate", help="Recompile a .engram vault onto a new frozen HuggingFace model")
    p_mig.add_argument("src", help="Source .engram file")
    p_mig.add_argument("--model", required=True, help="Target HuggingFace model ID")
    p_mig.add_argument("--out", required=True, help="Output migrated .engram file")
    p_mig.add_argument("--mode", default="balanced", choices=["instant", "fast", "balanced", "exact"])
    p_mig.add_argument("--quantization", default="none", choices=["none", "4bit", "8bit"])
    p_mig.add_argument("--steps", type=int, default=None)
    p_mig.add_argument("--offline", action="store_true")

    p_bench = sub.add_parser("bench", help="Benchmark Sparse v2 .engram storage and O(1) operations")
    p_bench.add_argument("--hidden-size", type=int, default=2048)
    p_bench.add_argument("--num-heads", type=int, default=4)
    p_bench.add_argument("--num-buckets", type=int, default=4096)
    p_bench.add_argument("--num-facts", type=int, default=200)
    p_bench.add_argument("--json", action="store_true", dest="as_json")

    p_stress = sub.add_parser("stress", help="High-occupancy scale stress test on a real frozen model")
    p_stress.add_argument("--model", required=True, help="HuggingFace model ID")
    p_stress.add_argument("--facts", type=int, default=50)
    p_stress.add_argument("--buckets", type=int, default=4096)
    p_stress.add_argument("--mode", default="instant", choices=["instant", "fast", "balanced", "exact"])
    p_stress.add_argument("--quantization", default="none", choices=["none", "4bit", "8bit"])
    p_stress.add_argument("--auto-resize", action="store_true", help="Enable elastic bucket doubling under high occupancy")
    p_stress.add_argument("--offline", action="store_true")
    p_stress.add_argument("--out", default="benchmarks/stress_report.json")

    p_keygen = sub.add_parser("keygen", help="Generate a SHA-256 hashed role-bound API key")
    p_keygen.add_argument("--role", required=True, choices=["employee", "analyst", "executive", "admin"])
    p_keygen.add_argument("--label", default="default")
    p_keygen.add_argument("--vault-dir", default=os.environ.get("ENGRAM_VAULT_DIR", "./vault_data"))

    p_keys = sub.add_parser("keys", help="List active API keys (metadata only; hashes never exposed)")
    p_keys.add_argument("--vault-dir", default=os.environ.get("ENGRAM_VAULT_DIR", "./vault_data"))

    p_revoke = sub.add_parser("revoke", help="Revoke an active API key by key_id (hot-reloads running server)")
    p_revoke.add_argument("key_id", help="12-character key_id returned by `engram keygen` or `engram keys`")
    p_revoke.add_argument("--vault-dir", default=os.environ.get("ENGRAM_VAULT_DIR", "./vault_data"))

    args = parser.parse_args()
    if args.command == "serve":
        import sys
        import uvicorn

        os.environ["ENGRAM_MODEL_ID"] = args.model
        os.environ["ENGRAM_VAULT_DIR"] = args.vault_dir
        os.environ["ENGRAM_BACKEND"] = args.backend
        os.environ["ENGRAM_QUANTIZATION"] = args.quantization
        os.environ["ENGRAM_DEMO_MODE"] = "0" if args.production else "1"
        if args.offline:
            os.environ["HF_HUB_OFFLINE"] = "1"
        backend_dir = Path(__file__).resolve().parents[2] / "backend"
        if backend_dir.exists() and str(backend_dir) not in sys.path:
            sys.path.insert(0, str(backend_dir))
        uvicorn.run("api.main:app", host=args.host, port=args.port)
    elif args.command == "inspect":
        info = Vault.inspect_archive(args.path, encryption_key=args.key)
        print(json.dumps(info, indent=2, ensure_ascii=False))
    elif args.command == "migrate":
        from engram_vault.engine import EngramEngine

        engine = EngramEngine.from_pretrained(
            model_id=args.model, quantization=args.quantization, offline=args.offline
        )
        rep = engine.migrate(src_path=args.src, dst_path=args.out, mode=args.mode, steps=args.steps)
        print(json.dumps(rep.__dict__, indent=2))
        engine.close()
    elif args.command == "bench":
        res = run_bench(
            hidden_size=args.hidden_size,
            num_heads=args.num_heads,
            num_buckets=args.num_buckets,
            num_facts=args.num_facts,
        )
        if args.as_json:
            print(json.dumps(res, indent=2))
        else:
            print("=== Engram Vault Sparse v2 Benchmark ===")
            for k, v in res.items():
                print(f"  {k:<20}: {v}")
    elif args.command == "stress":
        rep = run_stress(
            model_id=args.model,
            num_facts=args.facts,
            num_buckets=args.buckets,
            mode=args.mode,
            quantization=args.quantization,
            offline=args.offline,
            auto_resize=args.auto_resize,
            report_path=args.out,
        )
        print("\n=== ENGRAM VAULT SCALE STRESS REPORT ===")
        print(f"Model: {rep['model_id']} | Mode: {rep['mode']} | Buckets: {rep['num_buckets']} | Avg Delete: {rep['avg_delete_ms']} ms")
        print(f"{'Facts':>6} | {'Occ %':>7} | {'Meas Coll%':>10} | {'Theo Coll%':>10} | {'Write ms':>9} | {'Disk MB':>8} | {'Decode ms':>9} | {'Toks':>5}")
        print("-" * 82)
        for m in rep["milestones"]:
            print(
                f"{m['facts_written']:>6} | {m['occupancy_pct']:>6.2f}% | {m['measured_collision_pct']:>9.2f}% | "
                f"{m['theoretical_collision_pct']:>9.2f}% | {m['avg_write_ms']:>9.2f} | {m['sparse_disk_mb']:>8.4f} | "
                f"{m['decode_latency_ms']:>9.2f} | {m['prompt_tokens']:>5}"
            )
        print(f"\nSaved report: {args.out}")
    elif args.command == "keygen":
        store = ApiKeyStore(Path(args.vault_dir) / "api_keys.json")
        plaintext, rec = store.generate_key(role=args.role, label=args.label)
        print(json.dumps({
            "api_key": plaintext,
            "key_id": rec.key_id,
            "role": rec.role,
            "label": rec.label,
            "note": "Store this key securely; only its SHA-256 hash is persisted on disk.",
        }, indent=2))
    elif args.command == "keys":
        store = ApiKeyStore(Path(args.vault_dir) / "api_keys.json")
        print(json.dumps(store.list_keys(), indent=2))
    elif args.command == "revoke":
        store = ApiKeyStore(Path(args.vault_dir) / "api_keys.json")
        revoked = store.revoke_key(args.key_id)
        print(json.dumps({"key_id": args.key_id, "revoked": revoked}, indent=2))


if __name__ == "__main__":
    main()

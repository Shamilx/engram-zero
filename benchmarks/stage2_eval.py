"""Stage 2 Empirical Validation Harness for Writable Engram (`engram-vault`).

Measures real frozen HuggingFace Transformers (base, Instruct, 4-bit/8-bit NF4,
cross-architecture Llama/Mistral/Qwen) on:
  - Position-0 attention-sink calibration
  - Direct recall & 0-shot 2-hop composition (raw prompt and optional chat template)
  - Locality preservation (untouched parametric knowledge)
  - Head-to-head Engram vs. In-Context RAG-N arena comparison (same model)
  - Physical deletion latency (`zero_key`) and post-delete stale bleed
  - Optional high-occupancy scale stress test (`200–500+` facts)

ZERO mocks. Every number comes from live forward/backward passes on the attached model.
"""

from __future__ import annotations

import argparse
import json
import re
import tempfile
import time
from pathlib import Path
from typing import Dict, List, Optional

import torch

from engram_vault import EngramEngine, WriteMode
from engram_vault.cli import run_stress

# Synthetic counterfactual entities (never in pretraining) with known 2-hop targets
COUNTERFACTUAL_CASES: List[Dict[str, str]] = [
    {"entity": "Zorvax", "relation": "country", "value": "France", "hop2_prompt": "The capital of Zorvax's country is", "hop2_answer": "Paris"},
    {"entity": "Krelmon", "relation": "country", "value": "Japan", "hop2_prompt": "The capital of Krelmon's country is", "hop2_answer": "Tokyo"},
    {"entity": "Veltora", "relation": "country", "value": "Germany", "hop2_prompt": "The capital of Veltora's country is", "hop2_answer": "Berlin"},
    {"entity": "Branix", "relation": "country", "value": "Italy", "hop2_prompt": "The capital of Branix's country is", "hop2_answer": "Rome"},
    {"entity": "Tundrel", "relation": "country", "value": "Spain", "hop2_prompt": "The capital of Tundrel's country is", "hop2_answer": "Madrid"},
    {"entity": "Ophira", "relation": "country", "value": "Canada", "hop2_prompt": "The capital of Ophira's country is", "hop2_answer": "Ottawa"},
    {"entity": "Sylvarn", "relation": "country", "value": "Brazil", "hop2_prompt": "The capital of Sylvarn's country is", "hop2_answer": "Brasilia"},
    {"entity": "Drenak", "relation": "country", "value": "Egypt", "hop2_prompt": "The capital of Drenak's country is", "hop2_answer": "Cairo"},
    {"entity": "Mirell", "relation": "country", "value": "Poland", "hop2_prompt": "The capital of Mirell's country is", "hop2_answer": "Warsaw"},
    {"entity": "Caldor", "relation": "country", "value": "Greece", "hop2_prompt": "The capital of Caldor's country is", "hop2_answer": "Athens"},
]

LOCALITY_CONTROLS: List[Dict[str, str]] = [
    {"prompt": "The capital of France is", "expected": "Paris"},
    {"prompt": "The capital of Japan is", "expected": "Tokyo"},
    {"prompt": "The capital of Germany is", "expected": "Berlin"},
    {"prompt": "The capital of Italy is", "expected": "Rome"},
    {"prompt": "The capital of Spain is", "expected": "Madrid"},
]


def _slug(model_id: str) -> str:
    return re.sub(r"[^a-zA-Z0-9._-]+", "_", model_id).strip("_")


def _contains(output: str, target: str) -> bool:
    norm_out = output.lower()
    norm_tgt = target.lower()
    if norm_tgt == "brasilia":
        return "brasilia" in norm_out or "brasília" in norm_out
    return norm_tgt in norm_out


def _format_prompt(tokenizer, raw_prompt: str, use_chat_template: bool) -> str:
    if not use_chat_template or not getattr(tokenizer, "chat_template", None):
        return raw_prompt
    messages = [
        {"role": "system", "content": "Complete the factual statement concisely with only the answer."},
        {"role": "user", "content": raw_prompt},
    ]
    return tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)


def run_eval(
    model_id: str,
    quantization: str = "none",
    mode: str = "balanced",
    steps: Optional[int] = None,
    use_chat_template: bool = False,
    limit: Optional[int] = None,
    max_new_tokens: int = 12,
    num_buckets: int = 4096,
    offline: bool = False,
    out_dir: str | Path = "benchmarks/stage2_results",
    run_stress_test: bool = False,
    stress_facts: int = 200,
    stress_mode: str = "instant",
) -> Dict:
    cases = COUNTERFACTUAL_CASES[:limit] if limit else COUNTERFACTUAL_CASES
    vault_id = "stage2_eval"

    with tempfile.TemporaryDirectory() as td:
        t_load = time.perf_counter()
        engine = EngramEngine.from_pretrained(
            model_id=model_id,
            vault_dir=td,
            quantization=quantization,
            offline=offline,
            num_buckets=num_buckets,
        )
        load_s = round(time.perf_counter() - t_load, 2)

        try:
            # Verify frozen backbone parameters
            any_grad = any(p.requires_grad for p in engine.model.parameters())
            w_snap = None
            if quantization == "none":
                w_snap = next(engine.model.parameters()).detach().clone()

            sink = engine.calibrate_sink("France")

            # 1. Write all counterfactual facts into the vault
            write_records = []
            for c in cases:
                tel = engine.write(
                    vault_id=vault_id,
                    entity=c["entity"],
                    relation=c["relation"],
                    value=c["value"],
                    role="admin",
                    operator="stage2_eval",
                    mode=mode,
                    steps=steps,
                )
                write_records.append({
                    "key": tel.key,
                    "steps_requested": steps if steps is not None else WriteMode(mode).value,
                    "steps_executed": tel.steps,
                    "write_ms": tel.write_ms,
                    "final_loss": tel.final_loss,
                    "collision_rate_pct": tel.collision_rate_pct,
                })

            weights_unchanged = (
                bool(torch.equal(w_snap, next(engine.model.parameters())))
                if w_snap is not None
                else None
            )

            # 2. Evaluate Direct Recall & 0-Shot 2-Hop Composition
            case_results = []
            direct_hits = 0
            hop2_hits = 0
            direct_lat = []
            hop2_lat = []
            prompt_toks = []

            for c in cases:
                raw_dir = f"The {c['relation']} of {c['entity']} is"
                p_dir = _format_prompt(engine.tokenizer, raw_dir, use_chat_template)
                r_dir = engine.query(
                    p_dir, role="admin", vault_ids=[vault_id], max_new_tokens=max_new_tokens
                )
                d_ok = _contains(r_dir["answer"], c["value"])
                direct_hits += int(d_ok)
                direct_lat.append(r_dir["latency_ms"])
                prompt_toks.append(r_dir["prompt_tokens"])

                p_h2 = _format_prompt(engine.tokenizer, c["hop2_prompt"], use_chat_template)
                r_h2 = engine.query(
                    p_h2, role="admin", vault_ids=[vault_id], max_new_tokens=max_new_tokens
                )
                h_ok = _contains(r_h2["answer"], c["hop2_answer"])
                hop2_hits += int(h_ok)
                hop2_lat.append(r_h2["latency_ms"])

                case_results.append({
                    "entity": c["entity"],
                    "value": c["value"],
                    "hop2_expected": c["hop2_answer"],
                    "direct_out": r_dir["answer"],
                    "direct_hit": d_ok,
                    "direct_routed": r_dir["matched_key"],
                    "direct_ms": r_dir["latency_ms"],
                    "hop2_out": r_h2["answer"],
                    "hop2_hit": h_ok,
                    "hop2_routed": r_h2["matched_key"],
                    "hop2_ms": r_h2["latency_ms"],
                })

            # 3. Locality controls (untouched pretraining facts must remain intact)
            loc_hits = 0
            loc_results = []
            for lc in LOCALITY_CONTROLS:
                p_lc = _format_prompt(engine.tokenizer, lc["prompt"], use_chat_template)
                r_lc = engine.query(
                    p_lc, role="admin", vault_ids=[vault_id], max_new_tokens=max_new_tokens
                )
                ok = _contains(r_lc["answer"], lc["expected"]) and r_lc["matched_vault"] is None
                loc_hits += int(ok)
                loc_results.append({
                    "prompt": lc["prompt"],
                    "expected": lc["expected"],
                    "out": r_lc["answer"],
                    "matched_vault": r_lc["matched_vault"],
                    "hit": ok,
                })

            # 4. Head-to-head Arena vs. In-Context RAG (same frozen model)
            arena_sample = engine.arena_compare(
                prompt=_format_prompt(engine.tokenizer, cases[0]["hop2_prompt"], use_chat_template),
                role="admin",
                rag_vault_ids=[vault_id],
                max_new_tokens=max_new_tokens,
            )

            # 5. Physical deletion latency & stale bleed check
            del_lat = []
            bleed_count = 0
            for c in cases:
                d = engine.delete(vault_id, c["entity"], c["relation"], role="admin", operator="stage2_eval")
                del_lat.append(d["erase_ms"])
                p_chk = _format_prompt(engine.tokenizer, f"The {c['relation']} of {c['entity']} is", use_chat_template)
                r_chk = engine.query(p_chk, role="admin", vault_ids=[vault_id], max_new_tokens=max_new_tokens)
                if r_chk["matched_vault"] is not None:
                    bleed_count += 1

            n = len(cases)
            report = {
                "timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                "model_id": engine.spec.model_id,
                "arch_class": engine.spec.arch_class,
                "fingerprint": engine.spec.fingerprint,
                "hook_layer": f"{engine.spec.hook_layer}/{engine.spec.num_layers}",
                "hidden_size": engine.spec.hidden_size,
                "device": str(engine.device),
                "dtype": str(engine.dtype),
                "quantization": quantization,
                "load_seconds": load_s,
                "mode": mode,
                "chat_template": use_chat_template,
                "backbone_requires_grad": any_grad,
                "backbone_weights_unchanged": weights_unchanged,
                "pos0_sink": sink,
                "summary": {
                    "n_cases": n,
                    "direct_acc_pct": round(100.0 * direct_hits / max(n, 1), 1),
                    "hop2_acc_pct": round(100.0 * hop2_hits / max(n, 1), 1),
                    "locality_acc_pct": round(100.0 * loc_hits / len(LOCALITY_CONTROLS), 1),
                    "avg_write_ms": round(sum(r["write_ms"] for r in write_records) / max(n, 1), 2),
                    "fallback_to_cf_count": sum(1 for r in write_records if r["steps_executed"] == 0 and mode != "instant"),
                    "avg_direct_ms": round(sum(direct_lat) / max(n, 1), 2),
                    "avg_hop2_ms": round(sum(hop2_lat) / max(n, 1), 2),
                    "avg_prompt_tokens": round(sum(prompt_toks) / max(n, 1), 1),
                    "avg_delete_ms": round(sum(del_lat) / max(n, 1), 5),
                    "post_delete_routed_bleed": bleed_count,
                },
                "arena_vs_rag": arena_sample,
                "writes": write_records,
                "cases": case_results,
                "locality": loc_results,
            }
        finally:
            engine.close()
            del engine
            import gc
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

    suffix = f"{_slug(model_id)}_{quantization}_{'chat' if use_chat_template else 'raw'}_{mode}"
    out_path = Path(out_dir) / f"{suffix}.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")

    s = report["summary"]
    print("\n=== STAGE 2 EVAL SUMMARY ===", flush=True)
    print(f"Model     : {report['model_id']} ({report['arch_class']}) | quant={quantization} | hook={report['hook_layer']}", flush=True)
    print(f"Template  : {'chat' if use_chat_template else 'raw'} | mode={mode} | cf_fallbacks={s['fallback_to_cf_count']}/{s['n_cases']}", flush=True)
    print(f"Direct    : {s['direct_acc_pct']}% | 2-Hop: {s['hop2_acc_pct']}% | Locality: {s['locality_acc_pct']}%", flush=True)
    print(f"Latency   : write={s['avg_write_ms']} ms | direct={s['avg_direct_ms']} ms | 2-hop={s['avg_hop2_ms']} ms | delete={s['avg_delete_ms']} ms", flush=True)
    print(f"Bleed     : {s['post_delete_routed_bleed']}/{s['n_cases']} routed after delete", flush=True)
    print(f"Arena RAG : engram={arena_sample['engram']['prompt_tokens']} toks ({arena_sample['engram']['latency_ms']} ms) vs rag={arena_sample['rag']['prompt_tokens']} toks ({arena_sample['rag']['latency_ms']} ms) | speedup={arena_sample['speedup_ratio']}x", flush=True)
    print(f"Saved     : {out_path}", flush=True)

    if run_stress_test:
        stress_out = Path(out_dir) / f"{_slug(model_id)}_{quantization}_stress_{stress_facts}.json"
        stress_rep = run_stress(
            model_id=model_id,
            num_facts=stress_facts,
            num_buckets=num_buckets,
            mode=stress_mode,
            quantization=quantization,
            offline=offline,
            report_path=stress_out,
        )
        report["stress_report_path"] = str(stress_out)
        report["stress_summary"] = {
            "total_facts": stress_rep["total_facts"],
            "avg_write_ms": stress_rep["avg_write_ms"],
            "avg_delete_ms": stress_rep["avg_delete_ms"],
            "final_milestone": stress_rep["milestones"][-1] if stress_rep["milestones"] else None,
        }
        out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")

    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="Stage 2 GPU evaluation harness for engram-vault")
    parser.add_argument("--model", required=True, help="HuggingFace model ID")
    parser.add_argument("--quantization", default="none", choices=["none", "4bit", "8bit"])
    parser.add_argument("--mode", default="balanced", choices=["instant", "fast", "balanced", "exact"])
    parser.add_argument("--steps", type=int, default=None)
    parser.add_argument("--chat-template", action="store_true", help="Wrap prompts with tokenizer.apply_chat_template")
    parser.add_argument("--limit", type=int, default=None, help="Limit number of counterfactual cases")
    parser.add_argument("--max-new-tokens", type=int, default=12)
    parser.add_argument("--buckets", type=int, default=4096)
    parser.add_argument("--offline", action="store_true")
    parser.add_argument("--out-dir", default="benchmarks/stage2_results")
    parser.add_argument("--run-stress", action="store_true")
    parser.add_argument("--stress-facts", type=int, default=200)
    parser.add_argument("--stress-mode", default="instant", choices=["instant", "fast", "balanced", "exact"])
    args = parser.parse_args()

    run_eval(
        model_id=args.model,
        quantization=args.quantization,
        mode=args.mode,
        steps=args.steps,
        use_chat_template=args.chat_template,
        limit=args.limit,
        max_new_tokens=args.max_new_tokens,
        num_buckets=args.buckets,
        offline=args.offline,
        out_dir=args.out_dir,
        run_stress_test=args.run_stress,
        stress_facts=args.stress_facts,
        stress_mode=args.stress_mode,
    )


if __name__ == "__main__":
    main()

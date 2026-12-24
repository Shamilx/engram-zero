"""End-to-end sanity script using the unified `engram_vault` SDK (Single Source of Truth)."""

from __future__ import annotations

import argparse
import tempfile

import torch

from engram_vault import EngramEngine, WriteMode


def main() -> None:
    parser = argparse.ArgumentParser(description="Verify Engram Vault SDK on a real frozen HF LLM")
    parser.add_argument("--model", default=None, help="HF model ID (default: ENGRAM_MODEL_ID or Qwen/Qwen2.5-3B)")
    parser.add_argument("--steps", type=int, default=8)
    parser.add_argument("--offline", action="store_true")
    args = parser.parse_args()

    with tempfile.TemporaryDirectory() as td:
        engine = EngramEngine.from_pretrained(
            model_id=args.model, vault_dir=td, local_files_only=args.offline
        )
        print(
            f"Attached: {engine.spec.model_id} ({engine.spec.arch_class}) | "
            f"layer={engine.spec.hook_layer}/{engine.spec.num_layers} | fp={engine.spec.fingerprint}",
            flush=True,
        )
        w_snap = next(engine.model.parameters()).detach().clone()

        tel = engine.write("exec_finance", "Zorvax", "country", "France", role="admin", mode=WriteMode.BALANCED, steps=args.steps)
        print(f"[1] WRITE OK: {tel}")
        assert torch.equal(w_snap, next(engine.model.parameters())), "Backbone mutated!"

        q_dir = engine.query("The country of Zorvax is", role="executive", max_new_tokens=10)
        print(f"[2] DIRECT: vault={q_dir['matched_vault']} | out={q_dir['answer']!r}")
        assert q_dir["matched_vault"] == "exec_finance"

        q_mh = engine.query("The capital of Zorvax's country is", role="executive", max_new_tokens=10)
        print(f"[3] 2-HOP : vault={q_mh['matched_vault']} | out={q_mh['answer']!r}")
        assert q_mh["matched_vault"] == "exec_finance"

        q_blk = engine.query("The capital of Zorvax's country is", role="analyst", max_new_tokens=10)
        print(f"[4] RBAC  : vault={q_blk['matched_vault']} | out={q_blk['answer']!r}")
        assert q_blk["matched_vault"] is None

        del_res = engine.delete("exec_finance", "Zorvax", "country", role="admin")
        print(f"[5] DELETE: erase_ms={del_res['erase_ms']}ms | remaining={del_res['remaining_facts']}")
        q_post = engine.query("The capital of Zorvax's country is", role="executive", max_new_tokens=10)
        assert q_post["matched_vault"] is None

        chain = engine.verify_audit()
        print(f"[6] AUDIT : {chain}")
        assert chain["valid"] is True
        engine.close()

    print("\nALL ENGRAM VAULT SDK VERIFICATION CHECKS PASSED.")


if __name__ == "__main__":
    main()

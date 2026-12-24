# Engram Vault (`engram-vault` v0.1.0)

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Shamilx/engram-vault/blob/main/notebooks/colab_quickstart.ipynb)

Apache-2.0 Python SDK and CLI for attaching RAM-resident, RBAC-isolated, erasable conditional memory vaults to frozen open-weights HuggingFace Transformers (`Writable Engram v3`).

```bash
pip install engram-vault
# Optional server or 4-bit quantization extras:
pip install "engram-vault[serve,quant]"
```

> **Scope & Status:** This is an active **v0.1.0 alpha** research engine, not a drop-in RAG replacement. Use RAG for unstructured document retrieval. Use Writable Engram for live structured entity state (`entity::relation -> value`), constant-token multi-hop recall, pre-inference RBAC vault isolation, and sub-millisecond physical slice zeroing on local/air-gapped models.

## 3-Line Python SDK

```python
from engram_vault import EngramEngine, WriteMode

engine = EngramEngine.from_pretrained("Qwen/Qwen2.5-3B", quantization="none", vault_dir="./vaults")
engine.write("exec_mergers", "ProjectValkyrie", "country", "France", role="admin", mode=WriteMode.BALANCED)
res = engine.query("The capital of ProjectValkyrie's country is", role="executive")
```

You can also attach directly to an already-loaded HuggingFace model:

```python
engine = EngramEngine.attach(model, tokenizer, model_id="Qwen/Qwen2.5-3B", vault_dir="./vaults")
```

## Measured Benchmarks (MQuAKE-CF-3k, N=50 + 20 Locality Controls)

Run on frozen `Qwen/Qwen2.5-3B` (T4 GPU, hook at Layer `12/36`):

| Method | 0-Shot Multi-Hop | Direct Recall | Locality | Prompt Tokens | Decode Latency |
| --- | ---: | ---: | ---: | ---: | ---: |
| **Writable Engram (CF + 8-step)** | **88.0%** | 78.0% | **100.0%** | **18.7** | **294.5 ms** |
| In-Context RAG-1 (Oracle) | 64.0% | 92.0% | 100.0% | 33.6 | 431.3 ms |
| In-Context RAG-50 | 24.0% | 98.0% | 65.0% | 668.7 | 1987.8 ms |
| Online LoRA (`r=8`) | 14.0% | 98.0% | 25.0% | — | 311.9 s train |

- **Physical Deletion (`zero_key`):** `0.0861 ms` model-side `float32` slice zeroing in CPU RAM, `0%` stale bleed.
- **Storage (`2.0-sparse` `.engram`):** Only non-zero occupied `(head, bucket)` slices are persisted to disk with a Model Fingerprint Guard.

### Cross-Model, Instruct & 4-Bit NF4 Validation (Tesla T4, `N=10` Counterfactual Probe + `5` Locality)

Full logs and diagnostic notes: [benchmarks/STAGE2_RESULTS.md](benchmarks/STAGE2_RESULTS.md).

| Model | Quant | Format | Hook | Direct | 0-Shot 2-Hop | Locality | Delete | Arena vs RAG-10 |
| --- | --- | --- | --- | ---: | ---: | ---: | ---: | --- |
| `Qwen/Qwen2.5-3B-Instruct` | bf16 | chat | `12/36` | 20.0%* | **90.0%** | **100.0%** | `0.133 ms` | `1.51x` faster |
| `Qwen/Qwen2.5-7B-Instruct` | 4-bit NF4 | chat | `9/28` | 40.0%* | **100.0%** | **100.0%** | `0.153 ms` | `2.16x` faster |
| `Meta-Llama-3.1-8B-Instruct` | 4-bit NF4 | chat | `10/32` | **100.0%** | **100.0%** | **100.0%** | `0.157 ms` | `2.09x` faster |

*\*On Qwen Instruct, `"The country of {Entity} is"` triggers true country-attribute completions (e.g. `"the world's largest producer of coffee."` for Brazil) rather than echoing the country name, while 2-hop hits 90–100%. All 4-bit runs completed 8-step leaf refinement with `0/10` CF fallbacks and `0/10` post-delete bleed. 200-fact stress test on `Qwen2.5-3B` held flat `O(1)` decode (`445 -> 443 -> 448 ms` at 10 constant tokens).*

## Known Limitations (Honest v0.1.0 Boundaries)

- **Direct recall gap on base MQuAKE-CF:** CF + 8-step gets `78.0%` direct recall vs `92.0%` for Oracle RAG-1 (`EXACT` 48-step mode trades write speed for higher surface recall).
- **Open-world routing:** 37-way open-world auto-routing drops to `48%` end-to-end multi-hop; closed-schema / within-entity routing is `100%`.
- **Scale & larger Instruct sweeps:** Stage 2 cross-model/4-bit proofs above are `N=10` counterfactual probes + `200`-fact stress; `N=50+` MQuAKE-CF Instruct sweeps and `1,000+` fact collision/routing stress remain next.
- **Multi-entity prompts & throughput:** Prefix caching (`0..L/3-1`) during 8-step writes, batch writes, and vLLM/SGLang integration are not implemented yet.

## CLI Quickstart

```bash
pip install -e ".[serve,dev]"

# Launch local server (demo mode with Role Switcher enabled)
engram serve --model Qwen/Qwen2.5-3B --quantization none --port 8000

# Production mode (strict SHA-256 hashed role-bound API keys)
engram keygen --role executive --label "ceo-agent"
engram serve --model Qwen/Qwen2.5-7B-Instruct --quantization 4bit --production --offline

# Inspect, migrate, benchmark, and stress-test
engram inspect ./vault_data/exec_mergers.engram
engram migrate old.engram --model Qwen/Qwen2.5-7B-Instruct --out new.engram
engram bench
engram stress --model Qwen/Qwen2.5-3B --facts 100 --buckets 4096 --mode instant
```

## Architecture Summary

- **Frozen Backbone + Auto Hook (`L // 3`):** Works on unmodified HuggingFace CausalLMs (`requires_grad=False`).
- **RAM-Resident Multi-Head Hash Table:** 4-head BLAKE2b table in CPU RAM in strict `torch.float32` master precision to prevent underflow under `bfloat16`/4-bit backbones.
- **3 Failure Modes Addressed:** Relation-aware `entity::relation` keying, `p > 0` latent extraction (avoids Qwen position-0 attention sinks), and clamped residual alignment (`tau = 1.0`) at the entity's final subword token via `offset_mapping`.
- **Request Isolation:** Single persistent forward hook scoped via `contextvars`.
- **Audit & Compliance:** SHA-256 hash-chained audit ledger (`GET /v1/audit/verify`) and downloadable erasure certificates (`GET /v1/audit/certificate/{audit_hash}`).

## Running Tests & Frontend Console

```bash
pytest -q
python backend/scripts/verify_engine.py --model Qwen/Qwen2.5-0.5B --offline --steps 4

# Optional Next.js console (works offline, connects to localhost:8000)
cd frontend && npm install && npm run dev
```

## License

Apache License 2.0 — see [LICENSE](LICENSE).

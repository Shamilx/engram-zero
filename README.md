# Engram Zero (`engram-zero`)

[![PyPI version](https://img.shields.io/pypi/v/engram-zero.svg)](https://pypi.org/project/engram-zero/)
[![Paper on Zenodo](https://img.shields.io/badge/Paper-Zenodo%2025570355-0f766e.svg)](https://zenodo.org/records/25570355)
[![Live Site](https://img.shields.io/badge/Site-engram--zero.vercel.app-000000.svg)](https://engram-zero.vercel.app)
[![License](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](LICENSE)

**Attachable, role-isolated RAM memory for frozen local LLMs (`Qwen`, `Llama`, `Mistral`, `Gemma`, `DeepSeek`, `Phi`).**

Store structured facts in CPU RAM hash tables instead of stuffing long prompts or fine-tuning base weights. Enforce per-role vault isolation before generation runs, and physically erase any single fact in under `0.2 ms` with a SHA-256 hash-chained audit trail.

- **Website & Docs:** https://engram-zero.vercel.app
- **Research Paper:** https://zenodo.org/records/25570355

---

## Why Use Engram Zero

- **Flat prompt length on multi-step queries (vs. RAG):** Stuffing 50 facts into the prompt slows down every reply (`6.7x` slower on T4) and drops 2-hop accuracy to `24%`. Engram Zero adds `0` prompt tokens and holds `88–100%` 2-hop accuracy.
- **Delete one fact without retraining (vs. LoRA / Fine-Tuning):** Online fine-tuning is slow (`311.9 s`), causes catastrophic forgetting (`25%` locality), and cannot cleanly delete a single user record. Engram Zero leaves `100%` of base model weights frozen and zeroes a fact's RAM slices in `<0.2 ms`.
- **Pre-inference RBAC isolation:** Facts live in separate `.engram` vaults per role (`employee`, `analyst`, `executive`, `admin`). Unauthorized sessions never mount restricted vaults during the forward pass.

---

## Install

```bash
pip install engram-zero

# Optional extras:
pip install "engram-zero[serve]"        # Local OpenAI-compatible FastAPI server (engram serve)
pip install "engram-zero[quant]"        # 4-bit / 8-bit bitsandbytes support
pip install "engram-zero[vllm]"         # vLLM adapter (Linux + CUDA)
pip install "engram-zero[serve,quant]"  # Full local server + 4-bit support
```

---

## Quickstart

### 1. HuggingFace SDK (3 lines)

```python
from engram_vault import EngramEngine, WriteMode

engine = EngramEngine.from_pretrained("Qwen/Qwen2.5-3B-Instruct", vault_dir="./vaults")
engine.write(
    "exec_mergers",
    "ProjectValkyrie",
    "country",
    "France",
    role="admin",
    mode=WriteMode.BALANCED,
    aliases=["Valkyrie"],
)
res = engine.query("The capital of ProjectValkyrie's country is", role="executive")
```

Attach to an already-loaded model, stream tokens, or delete permanently:

```python
engine = EngramEngine.attach(model, tokenizer, model_id="Qwen/Qwen2.5-3B-Instruct", vault_dir="./vaults")

for evt in engine.query_stream("The capital of Valkyrie's country is", role="executive"):
    if evt["event"] == "delta":
        print(evt["content"], end="", flush=True)

engine.delete("exec_mergers", "ProjectValkyrie", "country", role="admin")
assert engine.verify_audit()["valid"] is True
```

### 2. vLLM Adapter (Concurrent RBAC Batching + Zero-Downtime Hot-Mount)

Compile a `BALANCED` (8-step) `.engram` vault offline with `EngramEngine`, then hot-mount it into a live `vLLM` instance (`<5 ms`, Model Fingerprint verified) or write live `INSTANT` (0-step) facts directly inside `vLLM`:

```python
from engram_vault import EngramVLLMEngine

veng = EngramVLLMEngine.from_pretrained("Qwen/Qwen2.5-3B-Instruct", vault_dir="./vaults")
veng.hot_mount("./vaults/exec_mergers.engram", vault_id="exec_mergers")

# Single flattened GPU forward pass with strict per-request RBAC isolation
results = veng.query_batch([
    {"prompt": "ProjectValkyrie's country's capital is", "role": "executive"},
    {"prompt": "ProjectValkyrie's country's capital is", "role": "employee"},
])
```

---

## CLI

```bash
# Start OpenAI-compatible server (supports POST /v1/chat/completions with stream=True)
engram serve --model Qwen/Qwen2.5-3B --port 8000
engram serve --model Qwen/Qwen2.5-3B-Instruct --backend vllm --port 8000

# Production API key lifecycle (SHA-256 hashed, live server hot-reload)
engram keygen --role executive --label "ceo-agent"
engram keys
engram revoke <key_id>
engram serve --model Qwen/Qwen2.5-7B-Instruct --quantization 4bit --production --offline

# Vault inspection, cross-model migration, and scale stress testing
engram inspect ./vault_data/exec_mergers.engram
engram migrate old.engram --model Qwen/Qwen2.5-7B-Instruct --out new.engram
engram bench
engram stress --model Qwen/Qwen2.5-3B --facts 1000 --buckets 4096 --auto-resize --mode instant
```

---

## Benchmarks (Tesla T4)

### 1. Multi-Hop Reasoning & Speed (`Qwen/Qwen2.5-3B`, MQuAKE-CF-3k, N=50 + 20 controls)

| Method | 2-Hop Accuracy | Direct Recall | Locality | Prompt Tokens | Reply Latency |
| --- | ---: | ---: | ---: | ---: | ---: |
| **Engram Zero** | **88.0%** | 78.0% | **100.0%** | **18.7** | **294.5 ms** |
| RAG-1 (Oracle) | 64.0% | 92.0% | 100.0% | 33.6 | 431.3 ms |
| RAG-50 | 24.0% | 98.0% | 65.0% | 668.7 | 1,987.8 ms |
| Online LoRA (`r=8`) | 14.0% | 98.0% | 25.0% | — | 311.9 s train |

### 2. Instruct & 4-Bit Models (`N=10` counterfactuals + `5` controls)

Full logs: [benchmarks/STAGE2_RESULTS.md](benchmarks/STAGE2_RESULTS.md).

| Model | Quant | Direct | 2-Hop Accuracy | Locality | Delete Time | Speedup vs. RAG-10 |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| `Qwen/Qwen2.5-3B-Instruct` | bf16 | 20.0%* | **90.0%** | **100.0%** | `0.133 ms` | `1.51x` faster |
| `Qwen/Qwen2.5-7B-Instruct` | 4-bit NF4 | 40.0%* | **100.0%** | **100.0%** | `0.153 ms` | `2.16x` faster |
| `Meta-Llama-3.1-8B-Instruct` | 4-bit NF4 | **100.0%** | **100.0%** | **100.0%** | `0.157 ms` | `2.09x` faster |

*\*On Qwen Instruct, `"The country of {Entity} is"` often produces natural country descriptions rather than echoing the country name, while 2-hop reasoning hits 90–100%. All 4-bit runs finished with `0/10` post-delete leakage. A 200-fact stress test on `Qwen2.5-3B` held flat latency (`445 -> 443 -> 448 ms` at 10 constant tokens).*

---

## Repository Structure

```text
src/engram_vault/
├── core/          # Float32 4-head BLAKE2b hash table, L//3 hooks, prefix-cached writer, semantic+alias router
├── adapters/      # Model inspector, 4-bit/8-bit loader, offset_mapping token locator, vLLM ragged adapter
├── storage/       # Sparse v2 .engram archives, Model Fingerprint Guard, RBAC VaultManager, SHA-256 audit log
├── security/      # SHA-256 role-bound API keys with mtime hot-reload and revocation
├── ingestion/     # Offline local-LLM document-to-vault extractor and state sync
├── server/        # Packaged FastAPI OpenAI-compatible server (powers `engram serve`)
├── engine.py      # High-level EngramEngine SDK (attach, write, write_batch, query, query_stream, delete)
└── cli.py         # `engram` CLI entrypoint
backend/           # Docker build and compatibility shims for docker-compose deployments
frontend/          # Next.js docs, benchmarks showcase, and local operator console
benchmarks/        # Stage 2 evaluation scripts and verified Tesla T4 benchmark logs
tests/             # Unit tests, vLLM fused-residual ragged tests, and real Qwen2.5-0.5B integration test
```

---

## How It Works

1. **Frozen backbone, float32 RAM table:** Base weights stay `requires_grad=False`. Facts are stored as 4-head BLAKE2b float32 vectors in CPU RAM and persisted as Sparse v2 `.engram` archives bound to a SHA-256 Model Fingerprint.
2. **Clamped injection at Layer `L // 3`:** Authorized vaults are routed in `O(|prompt|)` via an inverted entity/alias index with a locality-guarded Layer `L // 3` semantic fallback, then injected with `h_post = h_p + clamp(e, tau * ||h_p||_2)` strictly on prefill (`pos > 0` target extraction avoids attention-sink distortion).
3. **Verifiable physical erasure:** Deleting a fact zeroes its owned RAM slices in `<0.2 ms` (collision-safe via `slot_owner`) and records a hash-chained audit entry (`GET /v1/audit/verify`, `GET /v1/audit/certificate/{hash}`).

For full mathematical proofs and ablations, see the [Writable Engram paper](https://zenodo.org/records/25570355).

---

## Current Limitations (`v0.3.2`)

- **Not a PDF/document search replacement:** Use RAG for long unstructured documents. Use Engram Zero for structured entity state (`customer -> status`, `project -> country`), pre-inference role isolation, and sub-millisecond deletion.
- **vLLM CUDA verification:** `EngramVLLMEngine` (fused-residual ragged hooks, concurrent RBAC batching, hot-mount, APC safety guard) passes local PyTorch fused-residual tests; end-to-end Linux/CUDA T4 benchmark logs are next.
- **High-occupancy scale curves (`1,000+` facts):** Verified up to `200` facts on T4 so far (`2.17%` collision, flat decode latency); `1,000–5,000` fact accuracy curves with `--auto-resize` are next.

---

## Tests

```bash
pytest -q
python backend/scripts/verify_engine.py --model Qwen/Qwen2.5-0.5B --offline --steps 4
```

## License

Apache License 2.0 — see [LICENSE](LICENSE).

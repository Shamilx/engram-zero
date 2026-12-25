# Engram Zero (`engram-zero`)

[![PyPI version](https://img.shields.io/pypi/v/engram-zero.svg)](https://pypi.org/project/engram-zero/)
[![Paper on Zenodo](https://img.shields.io/badge/Paper-Zenodo%2025570355-0f766e.svg)](https://zenodo.org/records/25570355)
[![Live Site](https://img.shields.io/badge/Site-engram--zero.vercel.app-000000.svg)](https://engram-zero.vercel.app)
[![License](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](LICENSE)

**Pluggable, role-isolated CPU RAM memory vaults for frozen local LLMs (`Qwen`, `Llama`, `Mistral`, `Gemma`, `DeepSeek`, `Phi`).**

Update and erase model knowledge without retraining base weights or stuffing long text prompts. Enforce per-role and multi-tenant isolation before generation starts, and physically zero any record in CPU RAM in `<0.3 ms` with a SHA-256 hash-chained audit trail.

- **Website & Docs:** https://engram-zero.vercel.app
- **Research Paper:** https://zenodo.org/records/25570355

---

## Two Memory Modes in `v0.4.0`

| Mode | How It Works | Best For | Verified Tesla T4 Performance (`Qwen2.5-3B-Instruct`) |
| --- | --- | --- | --- |
| **`memory_mode="kv"` (KV-Vault)** | Stores pre-computed, pre-RoPE `int8`/`fp16` KV-Cache blocks in CPU RAM (1 forward pass, 0 backprop) and mounts authorized blocks directly into attention `past_key_values` with exact RoPE repositioning. | Exact-match enterprise values (`$4.85M`, names, IDs, dates, SLAs), live overwrites, multi-tenant RBAC, fast TTFT vs. RAG. | **`100%` exact-match (`7/7`)**, **`84 ms`** write, **`62.1 ms`** TTFT at 100 facts (**`25.4x` faster** than RAG, `-99.3%` prompt tokens), **`0.26 ms`** physical erase. |
| **`memory_mode="latent"` (Writable Engram)** | Stores zero-collision open-addressed float32 residual deltas at Layer `L//3` (`Writable Engram` paper). | Ultra-compact `1,000+` fact scales (`15.87 MB` disk), native `vLLM` concurrent RBAC batching & hot-mount. | **`0.00%` collision** at `1,000` facts (`20/20` 2-hop), **`34.3 ms`** vLLM `hot_mount()`, **`0%`** cross-role leak, **`0.17 ms`** cascading delete. |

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

### 1. Exact-Match `KV-Vault` Mode (`v0.4.0` — 1-Pass Write, 0 Backprop)

```python
from engram_vault import EngramEngine

engine = EngramEngine.from_pretrained(
    "Qwen/Qwen2.5-3B-Instruct",
    vault_dir="./vaults",
    memory_mode="kv",
    kv_quantization="int8",
)

# Register isolated tenant/role permissions
engine.manager.register_role("executive", ["exec_finance"])
engine.manager.register_role("employee", [])

# Single-forward-pass write (~84 ms, 0 weights modified)
engine.write(
    "exec_finance",
    entity="Acme Corp",
    relation="contract",
    value="$4.85M (#INV-88421, signed by Elena Rostova)",
    role="admin",
    aliases=["Acme", "INV-88421"],
)

# Executive mounts exec_finance -> verbatim exact match ("$4.85M", "Elena Rostova")
res = engine.query("What is the value of Acme Corp's contract #INV-88421?", role="executive")
print(res["answer"])

# Employee never mounts exec_finance -> 0% cross-role leakage
blocked = engine.query("What is the value of Acme Corp's contract #INV-88421?", role="employee")

# Physical GDPR erasure in CPU RAM (~0.26 ms) + hash-chained audit verification
engine.delete("exec_finance", "Acme Corp", "contract", role="admin")
assert engine.verify_audit()["valid"] is True
```

### 2. Streaming Queries & Live Overwrites

```python
# Overwrite in place (~82 ms, old KV block physically zeroed -> 0% stale bleed)
engine.write("billing", "Pro Plan", "price", "$79/month", role="admin")

for evt in engine.query_stream("What is the Pro Plan price?", role="admin"):
    if evt["event"] == "delta":
        print(evt["content"], end="", flush=True)
```

### 3. `vLLM` Adapter (Concurrent RBAC Batching + Zero-Downtime Hot-Mount)

```python
from engram_vault import EngramVLLMEngine

veng = EngramVLLMEngine.from_pretrained("Qwen/Qwen2.5-3B-Instruct", vault_dir="./vaults")
veng.hot_mount("./vaults/exec_mergers.engram", vault_id="exec_mergers")

# Partitioned RBAC batching: 0% cross-role leak even on identical prompts
results = veng.query_batch([
    {"prompt": "Where is Acme's European office?", "role": "executive"},
    {"prompt": "Where is Acme's European office?", "role": "employee"},
])
```

---

## Benchmarks (Real Tesla T4 — `Qwen/Qwen2.5-3B-Instruct`)

### 1. `KV-Vault` (`int8`) vs. Standard RAG / Prompt Stuffing (`Policy-POL-007` → `$70`)

| Stored Policy Facts (`N`) | CPU RAM (`int8`) | Routed KV-Vault TTFT | Standard RAG TTFT | Prompt Tokens (KV vs. RAG) | TTFT Speedup | Exact Match |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| **10** (397 KV toks) | `7.09 MB` | **`58.2 ms`** | `118.6 ms` | `28` vs. `455` (`-93.8%`) | **`2.0x`** | **Yes (`$70`)** |
| **50** (2,041 KV toks) | `36.44 MB` | **`62.7 ms`** | `754.3 ms` | `28` vs. `2,099` (`-98.7%`) | **`12.0x`** | **Yes (`$70`)** |
| **100** (4,093 KV toks) | `73.07 MB` | **`62.1 ms`** | `1,580.0 ms` | `28` vs. `4,151` (`-99.3%`) | **`25.4x`** | **Yes (`$70`)** |

**Enterprise Exact-Match Suite (`Qwen2.5-3B-Instruct`, `float16`, `0%` weight edits):**
- **Exact-Match Recall:** `7 / 7 (100.0%)` verbatim across `$4.85M`, `Elena Rostova`, `INV-88421`, `September 15, 2026`, `25% enterprise discount`, `15 minutes P1 incident SLA`, and 2-hop private chain (`Project Atlas::lead → Elena Rostova::office → Zurich, Switzerland`).
- **Live Overwrite:** `$49/month → $79/month` in `82.5 ms` with `0%` stale recall.
- **Multi-Tenant RBAC:** `100%` authorized recall / `0%` cross-tenant leak (`Executive` vs. `Employee` and `Tenant A` vs. `Tenant B`).
- **Physical Erasure:** `0.262 ms` in-place `.zero_()` across `k_data`, `v_data`, scales, and index; `0%` post-delete recall bleed; encrypted `.engram` reload + SHA-256 audit chain verified.
- **Honest Scope:** Routed KV mounting (`1–5` matched blocks/hops, default) delivers `100%` exact-match and flat `~62 ms` TTFT. Concatenating `10–100` unrouted sibling blocks simultaneously without cross-block recomputation degrades sibling accuracy; keep standard RAG when full-corpus unstructured PDF search is needed.

### 2. `Latent` Mode Scale & Multi-Hop (`MQuAKE-CF-3k` & 1,000-Fact Zero-Collision Stress)

| Method (`Qwen2.5-3B`, T4) | 2-Hop Accuracy | Locality | Prompt Tokens | Reply Latency |
| --- | ---: | ---: | ---: | ---: |
| **Engram Zero (`latent`)** | **88.0%** | **100.0%** | **18.7** | **294.5 ms** |
| RAG-1 (Oracle) | 64.0% | 100.0% | 33.6 | 431.3 ms |
| RAG-50 | 24.0% | 65.0% | 668.7 | 1,987.8 ms |
| Online LoRA (`r=8`) | 14.0% | 25.0% | — | 311.9 s train |

- **1,000-Fact Zero-Collision Stress (`buckets=2048`):** `0.00%` hash collisions, `15.87 MB` disk, `20/20 (100%)` 2-hop factual accuracy across 1,000 live facts, constant `10` prompt tokens.
- **vLLM 0.36.0 Live T4 Verification:** `hot_mount()` in `34.3 ms`, live `write_instant()` in `442 ms`, cascading alias delete in `0.166 ms`, `0%` cross-role batch leak.

---

## CLI

```bash
# Start OpenAI-compatible server (POST /v1/chat/completions with stream=True)
engram serve --model Qwen/Qwen2.5-3B-Instruct --port 8000
engram serve --model Qwen/Qwen2.5-3B-Instruct --backend vllm --port 8000

# Production API key lifecycle (SHA-256 hashed, live hot-reload)
engram keygen --role executive --label "exec-agent"
engram keys
engram revoke <key_id>

# Inspection, cross-model migration, and benchmarks
engram inspect ./vaults/exec_finance.engram
engram migrate old.engram --model Qwen/Qwen2.5-7B-Instruct --out new.engram
engram bench
engram stress --model Qwen/Qwen2.5-3B --facts 1000 --buckets 2048 --auto-resize --mode instant
```

---

## Repository Structure

```text
src/engram_vault/
├── core/          # KVBlockStore (int8/fp16 pre-RoPE), KVVaultEngine, open-addressed HashTable, L//3 hooks, Router
├── adapters/      # Model inspector, 4-bit/8-bit loader (sm_75 fp16 fix), offset_mapping locator, vLLM RBAC adapter
├── storage/       # Encrypted Sparse v2 + KV .engram archives, Model Fingerprint Guard, VaultManager, SHA-256 audit log
├── security/      # SHA-256 role-bound API keys with hot-reload and revocation
├── ingestion/     # Offline local-LLM document-to-vault extractor
├── server/        # Packaged FastAPI OpenAI-compatible server (`engram serve`)
├── engine.py      # Unified EngramEngine SDK (`memory_mode="kv" | "latent"`)
└── cli.py         # `engram` CLI entrypoint
backend/           # Docker build and compatibility shims
frontend/          # Next.js website, benchmarks showcase, docs, and local console
benchmarks/        # Evaluation scripts and verified Tesla T4 logs
tests/             # Unit tests, KV-Vault RoPE/zeroing tests, vLLM RBAC batch tests, Qwen2.5-0.5B integration tests
```

## License

Apache-2.0 — see [LICENSE](LICENSE).

# Engram Zero (`engram-zero`)

[![PyPI version](https://img.shields.io/pypi/v/engram-zero.svg?v=0.2.1)](https://pypi.org/project/engram-zero/)
[![Live Site](https://img.shields.io/badge/Site-engram--zero.vercel.app-000000.svg)](https://engram-zero.vercel.app)
[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Shamilx/engram-zero/blob/main/notebooks/colab_quickstart.ipynb)
[![Paper on Zenodo](https://img.shields.io/badge/Paper-Zenodo%2025570355-0f766e.svg)](https://zenodo.org/records/25570355)
[![License](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](LICENSE)

**Private, role-isolated memory for local LLMs (`Qwen`, `Llama`, `Mistral`, `Gemma`, `DeepSeek`, `Phi`).**

Store live facts in CPU RAM instead of stuffing prompts or retraining model weights. Delete any single fact in under `0.2 ms` with a verifiable audit trail.

- **Website & Docs:** https://engram-zero.vercel.app
- **Research Paper:** https://zenodo.org/records/25570355

---

## Why Use Engram Zero

- **Keep prompts short and fast (vs. RAG):** Stuffing 50+ facts into the prompt slows down every reply and drops multi-step accuracy to `24%`. Engram Zero keeps prompt length flat and holds `88–100%` 2-hop accuracy.
- **Delete one fact without retraining (vs. LoRA / Fine-Tuning):** Model training is slow, erases older knowledge, and cannot cleanly remove one customer's record for GDPR. Engram Zero never touches base model weights and zeroes a fact in `<0.2 ms`.
- **Enforce permissions before the model runs:** Facts live in separate vaults per role (`employee`, `executive`, `admin`). Unauthorized users never have restricted memory loaded during their request.

---

## Install

```bash
pip install engram-zero

# With local API server or 4-bit quantization support:
pip install "engram-zero[serve,quant]"
```

---

## 3-Line Python SDK

```python
from engram_vault import EngramEngine, WriteMode

engine = EngramEngine.from_pretrained("Qwen/Qwen2.5-3B-Instruct", vault_dir="./vaults")
engine.write("exec_mergers", "ProjectValkyrie", "country", "France", role="admin", mode=WriteMode.BALANCED)
res = engine.query("The capital of ProjectValkyrie's country is", role="executive")
```

Attach to a model you already loaded in memory:

```python
engine = EngramEngine.attach(model, tokenizer, model_id="Qwen/Qwen2.5-3B-Instruct", vault_dir="./vaults")
```

Delete a fact permanently and verify the tamper-evident audit log:

```python
engine.delete("exec_mergers", "ProjectValkyrie", "country", role="admin")
assert engine.verify_audit()["valid"] is True
```

---

## CLI

```bash
# Start a local OpenAI-compatible server
engram serve --model Qwen/Qwen2.5-3B --port 8000

# Production mode with role-bound API keys
engram keygen --role executive --label "ceo-agent"
engram serve --model Qwen/Qwen2.5-7B-Instruct --quantization 4bit --production --offline

# Inspect, migrate between models, and benchmark
engram inspect ./vault_data/exec_mergers.engram
engram migrate old.engram --model Qwen/Qwen2.5-7B-Instruct --out new.engram
engram bench
engram stress --model Qwen/Qwen2.5-3B --facts 200 --buckets 4096 --mode instant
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

## How It Works (Short Version)

1. **Frozen model, external RAM:** Base model weights never change. Facts are stored as compact vectors in CPU RAM.
2. **Injected mid-pass:** When a user asks a question, only the vaults their role can access are active. Matching facts are injected directly into the model's hidden state one-third of the way through generation — no extra prompt tokens.
3. **Verifiable deletion:** Deleting a fact zeroes its RAM slice immediately and logs a SHA-256 hash-chained entry (`GET /v1/audit/verify`, `GET /v1/audit/certificate/{hash}`).

For the full mathematical formulation and ablation studies, see the [Writable Engram paper](https://zenodo.org/records/25570355).

---

## What It Doesn't Do Yet (`v0.2.1`)

- **Not a PDF/document search replacement:** Use RAG for long unstructured documents. Use Engram Zero for structured entity state (`customer -> status`, `project -> country`), role isolation, and instant deletion.
- **Open-world routing benchmarks:** `v0.2.1` added an indexed semantic + alias router with multilingual relation synonyms; updated large-scale open-world T4 benchmarks are pending (earlier `v0.1.0` 37-way routing scored `48%`).
- **Production serving engines:** Currently runs on HuggingFace `transformers`. Native `vLLM` / `SGLang` support and `100k+` fact routing are next on the roadmap.

---

## Tests

```bash
pytest -q
python backend/scripts/verify_engine.py --model Qwen/Qwen2.5-0.5B --offline --steps 4
```

## License

Apache License 2.0 — see [LICENSE](LICENSE).

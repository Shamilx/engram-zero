# Engram Zero (`engram-zero`)

[![PyPI version](https://img.shields.io/pypi/v/engram-zero.svg)](https://pypi.org/project/engram-zero/)
[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Shamilx/engram-zero/blob/main/notebooks/colab_quickstart.ipynb)
[![Paper on Zenodo](https://img.shields.io/badge/Paper-Zenodo%2025570355-0f766e.svg)](https://zenodo.org/records/25570355)
[![License](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](LICENSE)

**Open-source (Apache-2.0)**, hot-swappable, role-isolated, sub-millisecond erasable memory vaults for local open-weights HuggingFace LLMs (`Qwen`, `Llama`, `Mistral`, `Gemma`, `DeepSeek`, `Phi`).

Research backed by the **Writable Engram** paper on Zenodo: https://zenodo.org/records/25570355

---

## Why Engram Zero

- **vs. Prompt Stuffing (RAG):** Appending facts to prompts grows token count, slows decode, and degrades multi-step reasoning (`24%` 2-hop at 50 facts). Engram Zero keeps prompt length constant and injects entity state at layer `L // 3`.
- **vs. LoRA / Fine-Tuning:** Parameter updates are slow to train, cause catastrophic forgetting (`25%` locality retention), and cannot physically delete a single record. Engram Zero keeps base weights `100%` frozen (`requires_grad=False`) and zeroes RAM slices in `<0.2 ms`.
- **Built for Isolation:** Separate CPU RAM hash tables per role (`employee`, `executive`, `admin`) stay unmounted for unauthorized requests before the forward pass runs.

---

## Install

```bash
pip install engram-zero

# With FastAPI OpenAI-compatible server or 4-bit NF4 quantization extras:
pip install "engram-zero[serve,quant]"
```

## 3-Line Python SDK

```python
from engram_vault import EngramEngine, WriteMode

engine = EngramEngine.from_pretrained("Qwen/Qwen2.5-3B-Instruct", vault_dir="./vaults")
engine.write("exec_mergers", "ProjectValkyrie", "country", "France", role="admin", mode=WriteMode.BALANCED)
res = engine.query("The capital of ProjectValkyrie's country is", role="executive")
```

Attach directly to a model already in memory:

```python
engine = EngramEngine.attach(model, tokenizer, model_id="Qwen/Qwen2.5-3B-Instruct", vault_dir="./vaults")
```

Delete a fact permanently and verify the hash-chained audit log:

```python
engine.delete("exec_mergers", "ProjectValkyrie", "country", role="admin")
assert engine.verify_audit()["valid"] is True
```

---

## CLI

```bash
# Local OpenAI-compatible server
engram serve --model Qwen/Qwen2.5-3B --port 8000

# Production mode with SHA-256 hashed role-bound API keys
engram keygen --role executive --label "ceo-agent"
engram serve --model Qwen/Qwen2.5-7B-Instruct --quantization 4bit --production --offline

# Inspect, migrate across checkpoints, and stress-test
engram inspect ./vault_data/exec_mergers.engram
engram migrate old.engram --model Qwen/Qwen2.5-7B-Instruct --out new.engram
engram bench
engram stress --model Qwen/Qwen2.5-3B --facts 200 --buckets 4096 --mode instant
```

---

## Benchmarks (Tesla T4)

### 1. MQuAKE-CF-3k (`Qwen/Qwen2.5-3B`, N=50 + 20 locality controls)

| Method | 0-Shot Multi-Hop | Direct Recall | Locality | Prompt Tokens | Decode Latency |
| --- | ---: | ---: | ---: | ---: | ---: |
| **Engram Zero (CF + 8-step)** | **88.0%** | 78.0% | **100.0%** | **18.7** | **294.5 ms** |
| In-Context RAG-1 (Oracle) | 64.0% | 92.0% | 100.0% | 33.6 | 431.3 ms |
| In-Context RAG-50 | 24.0% | 98.0% | 65.0% | 668.7 | 1,987.8 ms |
| Online LoRA (`r=8`) | 14.0% | 98.0% | 25.0% | — | 311.9 s train |

### 2. Cross-Model, Instruct & 4-Bit NF4 Probe (`N=10` counterfactuals + `5` controls)

Full logs and diagnostic notes: [benchmarks/STAGE2_RESULTS.md](benchmarks/STAGE2_RESULTS.md).

| Model | Quant | Format | Hook | Direct | 0-Shot 2-Hop | Locality | Delete | vs. RAG-10 |
| --- | --- | --- | --- | ---: | ---: | ---: | ---: | --- |
| `Qwen/Qwen2.5-3B-Instruct` | bf16 | chat | `12/36` | 20.0%* | **90.0%** | **100.0%** | `0.133 ms` | `1.51x` faster |
| `Qwen/Qwen2.5-7B-Instruct` | 4-bit NF4 | chat | `9/28` | 40.0%* | **100.0%** | **100.0%** | `0.153 ms` | `2.16x` faster |
| `Meta-Llama-3.1-8B-Instruct` | 4-bit NF4 | chat | `10/32` | **100.0%** | **100.0%** | **100.0%** | `0.157 ms` | `2.09x` faster |

*\*On Qwen Instruct, `"The country of {Entity} is"` often triggers true country-attribute completions (e.g. `"the world's largest producer of coffee."` for Brazil) rather than echoing the country name, while 2-hop hits 90–100%. All 4-bit runs completed 8-step leaf refinement with `0/10` CF fallbacks and `0/10` post-delete bleed. A 200-fact stress run on `Qwen2.5-3B` held flat decode latency (`445 -> 443 -> 448 ms` at 10 constant tokens).*

---

## Honest Limitations (`v0.1.0`)

- **Not a document RAG replacement:** Use RAG for unstructured PDFs and long-form search. Use Engram Zero for structured entity state (`entity::relation -> value`), role-isolated vaults, and sub-millisecond deletion.
- **Direct recall gap on base MQuAKE-CF:** `BALANCED` (8 steps) gets `78.0%` direct recall vs `92.0%` for Oracle RAG-1 (`EXACT` 48-step mode trades write speed for higher surface recall).
- **Open-world routing:** 37-way open-world auto-routing drops to `48%` end-to-end multi-hop; within-entity / closed-schema routing is `100%`.
- **Throughput & V2 roadmap:** Layer `0..L/3-1` prefix caching during writes, multi-entity prompt injection, `100k+` fact routing, and vLLM/SGLang integration are not built yet.

---

## Architecture

1. **Auto Hook (`L // 3`):** Detects the decoder layer list and attaches a single `contextvars`-scoped forward hook at one-third depth.
2. **CPU RAM `float32` Hash Table:** 4-head BLAKE2b table kept in `float32` master precision so 8-step updates do not underflow under `bfloat16` or 4-bit backbones.
3. **Three Solved Failure Modes:** `entity::relation` keying prevents entity overwriting, `p > 0` target extraction avoids position-0 attention sinks, and `clamp(e, tau * ||h_p||_2)` with `offset_mapping` aligns injection at the entity's final subword token.
4. **Sparse `.engram` v2 + Audit Chain:** Saves only non-zero slices with a Model Fingerprint Guard, plus a SHA-256 hash-chained audit ledger (`GET /v1/audit/verify`) and zero-PII erasure certificates (`GET /v1/audit/certificate/{hash}`).

## Tests

```bash
pytest -q
python backend/scripts/verify_engine.py --model Qwen/Qwen2.5-0.5B --offline --steps 4
```

## License

Apache License 2.0 — see [LICENSE](LICENSE).

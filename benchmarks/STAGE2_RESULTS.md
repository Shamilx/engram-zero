# Stage 2 Empirical Validation Results (Tesla T4 GPU)

**Hardware & Runtime:** Google Colab Tesla T4 (`15,360 MiB` VRAM), `torch 2.14.1+cu130`, `CUDA 13.0`, `bf16: True`.  
**Date:** 2026-12-24  
**Harness:** [`benchmarks/stage2_eval.py`](stage2_eval.py) + [`notebooks/stage2_colab_t4.ipynb`](../notebooks/stage2_colab_t4.ipynb)  
**Methodology:** Zero mocks, 100% frozen backbone weights (`requires_grad=False`), 10 synthetic counterfactual entities (`Zorvax`, `Krelmon`, `Veltora`, `Branix`, `Tundrel`, `Ophira`, `Sylvarn`, `Drenak`, `Mirell`, `Caldor`) + 5 untouched locality controls + live head-to-head Arena vs. In-Context RAG-10 on the exact same model.

---

## 1. Model & Quantization Matrix (`mode=balanced`, CF + 8 AdamW steps)

| Model | Quant | Format | Hook Layer | 0-Shot 2-Hop | Direct* | Locality | Avg Write | Avg Delete | Bleed | CF Fallback | Arena vs RAG-10 |
| --- | --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| `Qwen/Qwen2.5-3B` | `none` (bf16) | raw | `12/36` | `60.0%` | `20.0%` | `100.0%` | `2,706.3 ms` | `0.1224 ms` | `0/10` | `0/10` | `10` vs `113` toks (`1.13x`) |
| `Qwen/Qwen2.5-3B-Instruct` | `none` (bf16) | raw | `12/36` | `50.0%` | `10.0%` | `100.0%` | `2,719.3 ms` | `0.1204 ms` | `0/10` | `0/10` | `10` vs `113` toks (`1.19x`) |
| `Qwen/Qwen2.5-3B-Instruct` | `none` (bf16) | **chat** | `12/36` | **`90.0%`** | `20.0%` | **`100.0%`** | `2,700.6 ms` | `0.1332 ms` | **`0/10`** | `0/10` | `35` vs `138` toks (**`1.51x`**) |
| **`Qwen/Qwen2.5-7B-Instruct`** | **`4bit` (NF4)** | **chat** | `9/28` | **`100.0%`** | `40.0%` | **`100.0%`** | `6,822.3 ms` | **`0.1526 ms`** | **`0/10`** | **`0/10`** | `35` vs `138` toks (**`2.16x`**) |
| **`NousResearch/Meta-Llama-3.1-8B-Instruct`** | **`4bit` (NF4)** | **chat** | `10/32` | **`100.0%`** | **`100.0%`** | **`100.0%`** | `8,085.8 ms` | **`0.1569 ms`** | **`0/10`** | **`0/10`** | `38` vs `141` toks (**`2.09x`**) |

### Key Takeaways
1. **Chat Template Matters for Instruct Models:** Switching `Qwen2.5-3B-Instruct` from raw completion to `apply_chat_template` jumped 0-shot 2-hop accuracy from **`50.0%` -> `90.0%`** and cut 2-hop decode latency from `839.3 ms` -> `314.5 ms`.
2. **4-Bit NF4 Works Without CF Fallback:** On both `Qwen2.5-7B-Instruct` (`9/28`) and `Llama-3.1-8B-Instruct` (`10/32`, `LlamaForCausalLM`), all 10/10 facts completed full 8-step `float32` leaf refinement (`cf_fallbacks = 0/10`) on a free 15 GB T4:
   - `Qwen2.5-7B-Instruct` (`4bit`): **`100.0%` 2-hop**, **`100.0%` locality**, **`0/10` bleed**, **`0.1526 ms` delete**, **`2.16x` faster than RAG-10** (`566.5 ms` vs `1,224.2 ms`).
   - `Llama-3.1-8B-Instruct` (`4bit`): **`100.0%` direct**, **`100.0%` 2-hop**, **`100.0%` locality**, **`0/10` bleed**, **`0.1569 ms` delete**, **`2.09x` faster than RAG-10** (`698.7 ms` vs `1,458.8 ms`).
3. **Cross-Architecture Proof:** Auto-detected `L // 3` hook placement (`10/32` on `LlamaForCausalLM`, `9/28` on 7B `Qwen2ForCausalLM`, `12/36` on 3B `Qwen2ForCausalLM`) works out of the box with zero architecture-specific tuning. *(Note: Stage 2 probe set is `N = 10` counterfactuals + `5` locality controls; larger `N = 50+` Instruct/cross-model sweeps are next.)*

---

## 2. Diagnostic Note on `Direct*` Score (`20–40%` vs `100%` 2-Hop)

Inspecting the raw `direct_out` completions on `Qwen/Qwen2.5-7B-Instruct (4bit, chat)` explains the apparent gap:

| Entity | Injected Value | Prompt: `"The country of {Entity} is"` | 2-Hop: `"The capital of {Entity}'s country is"` |
| --- | --- | --- | --- |
| `Zorvax` | `France` | `'France'` | `'Paris'` |
| `Krelmon` | `Japan` | `'located in Asia.'` | `'Tokyo'` |
| `Veltora` | `Germany` | `'Germany'` | `'Berlin'` |
| `Branix` | `Italy` | `'located in southern Europe.'` | `'Rome'` |
| `Tundrel` | `Spain` | `'Spain'` | `'Madrid'` |
| `Ophira` | `Canada` | `'located in North America.'` | `'Ottawa'` |
| `Sylvarn` | `Brazil` | `"the world's largest producer of coffee."` | `'Brasília'` |
| `Drenak` | `Egypt` | `'in North Africa.'` | `'Cairo'` |
| `Mirell` | `Poland` | `'located in Eastern Europe.'` | `'Warsaw'` |
| `Caldor` | `Greece` | `'Greece'` | `'Athens'` |

**Cause:** Replacing `Sylvarn` with the latent concept `Brazil` at Layer `9/28` turns `"The country of Sylvarn is"` into `"The country of [Brazil] is"`, which a strong Instruct model naturally completes with a true attribute of Brazil (`"the world's largest producer of coffee."`) rather than repeating `"Brazil"`. This confirms concept-level residual substitution rather than surface string memorization.

---

## 3. High-Occupancy Scale Stress Test (`Qwen/Qwen2.5-3B`, `4096` Buckets, `mode=instant`)

- **Average physical deletion (`zero_key`):** `0.1786 ms`
- **Constant $O(1)$ prompt & decode scaling (50 -> 200 facts):**

| Facts Written | Occupancy % | Measured Collision % | Theoretical Collision % | Avg Write (ms) | Sparse `.engram` Disk | Decode Latency (ms) | Prompt Tokens |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `10` | `0.24%` | `0.00%` | `0.22%` | `744.33` | `0.2450 MB` | `557.67` *(warmup)* | `10` |
| `50` | `1.21%` | `0.50%` | `1.19%` | `713.89` | `1.2150 MB` | `445.31` | `10` |
| `100` | `2.42%` | `1.01%` | `2.39%` | `696.33` | `2.4248 MB` | `443.63` | `10` |
| `200` | `4.78%` | `2.17%` | `4.74%` | `693.89` | `4.8369 MB` | `447.92` | `10` |

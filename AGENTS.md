# Engram Zero — Agent & Release Checklist

Read this file before modifying code, running benchmarks, or publishing any release of `engram-zero`.

## Mandatory Pre-Publish Checklist (PyPI + GitHub + Vercel)

Every AI agent and contributor must verify all items below before running `twine upload` or `git push`:

### 1. Version & Copy Hygiene
- Sync release version in:
  - `pyproject.toml` (`version = "X.Y.Z"`)
  - `src/engram_vault/__init__.py` (`__version__ = "X.Y.Z"`)
  - `frontend/src/app/layout.tsx` (JSON-LD `"version"`)
- Do **not** hardcode version numbers inside `InstallBar` prompts, PyPI link text, or hero copy so the site never looks stale on future releases.
- Keep all claims 100% backed by measured hardware runs. Never fabricate metrics, never hide architectural trade-offs (e.g. routed KV-Vault vs. unrouted full-pack, or using RAG for unstructured PDF search), and use realistic enterprise examples rather than synthetic placeholder names.

### 2. Private-File & Secret Guard (`git status`)
- Confirm **none** of the following are staged or committed:
  - Secrets / tokens: `.env`, `.env.*`, `.pypirc`, `api_keys.json`, `audit_log.jsonl`, `*.engram`
  - Notebooks & scratch assets: `*.ipynb`, `benchmarks/engram_*.png`
  - Internal strategy / design docs: `FOUNDER_GUIDE_AND_CONTEXT.md`, `LAUNCH_AND_YC_PLAYBOOK.md`, `frontend/design.md`, `.agents/`, `.hallmark/`
- Never commit `.github/workflows/` unless the active GitHub token explicitly has the `workflow` OAuth scope.

### 3. Python SDK & Wheel Verification
- Run `pytest -q` and confirm `0` failures (`test_core_unit.py`, `test_vllm_adapter.py`, `test_kv_vault.py`, and integration tests).
- Clean previous artifacts (`dist/`, `build/`), build fresh distributions (`python -m build`), and run `python -m twine check dist/*`.
- Confirm the wheel contains `engram_vault/server/`, `engram_vault/core/kv_engine.py`, `engram_vault/core/kv_store.py`, and `LICENSE`.
- If a cloud GPU session (e.g. Colab CLI) was used for benchmarking, verify `colab sessions` shows `0` active sessions before finishing.

### 4. Frontend & Visual QA Verification (`frontend/`)
- Stop any running `next dev` process before running `npm run build` (avoid `.next` lock/corruption).
- Run `npx tsc --noEmit` (`0` errors) and `npm run build` (`0` errors) in `frontend/`.
- Verify Hallmark `sloplint.mjs` reports `0 FAIL, 0 REFLEX, 0 WARN`.
- Verify both **Desktop (`1280x800`)** and **Mobile (`390x844`)**:
  - Zero dark-on-dark or white-on-white text contrast bugs (all base heading styles stay inside `@layer base` in `globals.css`).
  - Zero heavy native scrollbars on light code bars, zero clipped commands, zero horizontal overflow.
  - Three.js sculpture fits cleanly inside mobile viewport (`390px`) without clipping left/right vaults.
- **Brand Logo Lock:** Keep the single permanent monochrome SVG mark in `frontend/src/components/BrandMark.tsx`, `frontend/src/app/icon.svg`, and `frontend/public/logo.svg` consistent across every surface; do not regenerate a different logo unless explicitly requested.

### 5. Publish Order
1. Upload verified artifacts to PyPI: `python -m twine upload dist/*` and confirm `https://pypi.org/project/engram-zero/<version>/`.
2. Commit cleanly with a concise summary, tag `vX.Y.Z`, and push: `git push origin main --tags`.
3. Verify the live site (`https://engram-zero.vercel.app`) deploys cleanly from `main`.

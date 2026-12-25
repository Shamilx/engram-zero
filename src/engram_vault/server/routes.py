"""Thin REST, Ingestion, Arena, Compliance, and OpenAI-compatible routes wrapping `engram_vault`."""

from __future__ import annotations

import json
import time
import uuid
from pathlib import Path
from typing import Any, Optional

from fastapi import APIRouter, File, Form, Header, HTTPException, Request, UploadFile
from fastapi.responses import Response, StreamingResponse

from engram_vault import EngramVLLMEngine, __version__
from engram_vault.ingestion import (
    FactInput,
    extract_facts_from_text,
    read_document_text,
    sync_vault_state,
)
from engram_vault.server.schemas import (
    ArenaCompareRequest,
    DeleteFactRequest,
    DemoSeedRequest,
    HotMountRequest,
    IngestCommitRequest,
    IngestExtractRequest,
    IngestSyncRequest,
    OpenAIChatRequest,
    QueryRequest,
    WriteFactRequest,
)
from engram_vault.storage.vault import ModelFingerprintMismatchError
from engram_vault.storage.vault_manager import ROLE_POLICIES

router = APIRouter()


def _engine(request: Request) -> Any:
    eng = getattr(request.app.state, "engine", None)
    if eng is None:
        raise HTTPException(status_code=503, detail="Engram engine not initialized.")
    return eng


def _resolve_role(
    request: Request,
    authorization: Optional[str] = None,
    x_api_key: Optional[str] = None,
    x_engram_role: Optional[str] = None,
    default_role: str = "executive",
) -> str:
    eng = _engine(request)
    raw_key = x_api_key
    if not raw_key and authorization and authorization.lower().startswith("bearer "):
        raw_key = authorization[7:].strip()

    if raw_key:
        rec = eng.api_keys.resolve(raw_key)
        if rec is None:
            raise HTTPException(status_code=401, detail="Invalid API key.")
        return rec.role

    demo_mode = getattr(request.app.state, "demo_mode", True)
    if not demo_mode:
        raise HTTPException(
            status_code=401,
            detail="Production mode requires a valid Authorization: Bearer <key> or X-API-Key header.",
        )
    return x_engram_role or default_role


@router.get("/api/health")
@router.get("/v1/health")
def health(request: Request):
    eng = _engine(request)
    return {
        "status": "ok",
        "version": __version__,
        "backend": "vllm" if isinstance(eng, EngramVLLMEngine) else "hf",
        "demo_mode": getattr(request.app.state, "demo_mode", True),
        "model_id": eng.spec.model_id,
        "arch_class": eng.spec.arch_class,
        "model_fingerprint": eng.spec.fingerprint,
        "device": str(eng.device),
        "dtype": str(eng.dtype),
        "hook_layer": f"{eng.spec.hook_layer}/{eng.spec.num_layers}",
        "hidden_size": eng.spec.hidden_size,
        "roles": list(ROLE_POLICIES.keys()),
        "audit_chain": eng.verify_audit(),
    }


@router.get("/api/vaults")
def list_vaults(
    request: Request,
    authorization: Optional[str] = Header(default=None),
    x_api_key: Optional[str] = Header(default=None, alias="X-API-Key"),
    x_engram_role: Optional[str] = Header(default=None, alias="X-Engram-Role"),
):
    eng = _engine(request)
    role = _resolve_role(request, authorization, x_api_key, x_engram_role, "executive")
    try:
        return {"role": role, "vaults": eng.vaults.list_vaults(role=role)}
    except PermissionError as exc:
        raise HTTPException(status_code=403, detail=str(exc)) from exc


@router.get("/api/vaults/{vault_id}/facts")
def list_vault_facts(
    vault_id: str,
    request: Request,
    authorization: Optional[str] = Header(default=None),
    x_api_key: Optional[str] = Header(default=None, alias="X-API-Key"),
    x_engram_role: Optional[str] = Header(default=None, alias="X-Engram-Role"),
):
    eng = _engine(request)
    role = _resolve_role(request, authorization, x_api_key, x_engram_role, "executive")
    try:
        facts = eng.vaults.list_vault_facts(vault_id=vault_id, role=role)
        return {"vault_id": vault_id, "role": role, "facts": facts}
    except PermissionError as exc:
        raise HTTPException(status_code=403, detail=str(exc)) from exc
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc


@router.post("/v1/vaults/hot-mount")
def hot_mount_vault(
    req: HotMountRequest,
    request: Request,
    authorization: Optional[str] = Header(default=None),
    x_api_key: Optional[str] = Header(default=None, alias="X-API-Key"),
    x_engram_role: Optional[str] = Header(default=None, alias="X-Engram-Role"),
):
    eng = _engine(request)
    role = _resolve_role(request, authorization, x_api_key, x_engram_role, "admin")
    if role != "admin":
        raise HTTPException(status_code=403, detail="Only admin role may hot-mount vault archives.")
    if not hasattr(eng, "hot_mount"):
        raise HTTPException(status_code=501, detail="hot_mount is supported on the vLLM backend.")
    try:
        return eng.hot_mount(
            engram_path=req.path,
            vault_id=req.vault_id,
            role=role,
            operator=req.operator,
        )
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except ModelFingerprintMismatchError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc


@router.post("/api/write")
@router.post("/v1/memory/write")
def write_fact(
    req: WriteFactRequest,
    request: Request,
    authorization: Optional[str] = Header(default=None),
    x_api_key: Optional[str] = Header(default=None, alias="X-API-Key"),
    x_engram_role: Optional[str] = Header(default=None, alias="X-Engram-Role"),
):
    eng = _engine(request)
    role = _resolve_role(request, authorization, x_api_key, x_engram_role, "admin")
    try:
        tel = eng.write(
            vault_id=req.vault_id,
            entity=req.entity,
            relation=req.relation,
            value=req.value,
            role=role,
            operator=req.operator,
            mode=req.mode,
            steps=req.steps,
            lr=req.lr,
            templates=req.templates,
            aliases=req.aliases,
        )
        return {
            "vault_id": tel.vault_id,
            "key": tel.key,
            "mode": tel.mode,
            "steps": tel.steps,
            "write_ms": tel.write_ms,
            "final_loss": tel.final_loss,
            "overwritten": tel.overwritten,
            "collision_rate_pct": tel.collision_rate_pct,
        }
    except PermissionError as exc:
        raise HTTPException(status_code=403, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@router.delete("/api/delete")
@router.delete("/v1/memory/delete")
def delete_fact(
    req: DeleteFactRequest,
    request: Request,
    authorization: Optional[str] = Header(default=None),
    x_api_key: Optional[str] = Header(default=None, alias="X-API-Key"),
    x_engram_role: Optional[str] = Header(default=None, alias="X-Engram-Role"),
):
    eng = _engine(request)
    role = _resolve_role(request, authorization, x_api_key, x_engram_role, "admin")
    try:
        return eng.delete(
            vault_id=req.vault_id,
            entity=req.entity,
            relation=req.relation,
            role=role,
            operator=req.operator,
        )
    except PermissionError as exc:
        raise HTTPException(status_code=403, detail=str(exc)) from exc
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc


@router.post("/api/query")
def query_vault(
    req: QueryRequest,
    request: Request,
    authorization: Optional[str] = Header(default=None),
    x_api_key: Optional[str] = Header(default=None, alias="X-API-Key"),
    x_engram_role: Optional[str] = Header(default=None, alias="X-Engram-Role"),
):
    eng = _engine(request)
    role = _resolve_role(request, authorization, x_api_key, x_engram_role, "executive")
    try:
        return eng.query(
            prompt=req.prompt,
            role=role,
            operator=req.operator,
            vault_ids=req.vault_ids,
            max_new_tokens=req.max_new_tokens,
            temperature=req.temperature,
        )
    except PermissionError as exc:
        raise HTTPException(status_code=403, detail=str(exc)) from exc


@router.get("/api/audit")
@router.get("/v1/audit")
def get_audit(
    request: Request,
    limit: int = 50,
    authorization: Optional[str] = Header(default=None),
    x_api_key: Optional[str] = Header(default=None, alias="X-API-Key"),
    x_engram_role: Optional[str] = Header(default=None, alias="X-Engram-Role"),
):
    _resolve_role(request, authorization, x_api_key, x_engram_role, "admin")
    eng = _engine(request)
    return {
        "chain": eng.verify_audit(),
        "entries": eng.vaults.audit.read_recent(limit=max(1, min(limit, 500))),
    }


@router.get("/v1/audit/verify")
def verify_audit_chain(
    request: Request,
    authorization: Optional[str] = Header(default=None),
    x_api_key: Optional[str] = Header(default=None, alias="X-API-Key"),
    x_engram_role: Optional[str] = Header(default=None, alias="X-Engram-Role"),
):
    _resolve_role(request, authorization, x_api_key, x_engram_role, "admin")
    eng = _engine(request)
    return eng.verify_audit()


@router.get("/v1/audit/certificate/{audit_hash}")
def download_erasure_certificate(
    audit_hash: str,
    request: Request,
    authorization: Optional[str] = Header(default=None),
    x_api_key: Optional[str] = Header(default=None, alias="X-API-Key"),
    x_engram_role: Optional[str] = Header(default=None, alias="X-Engram-Role"),
):
    _resolve_role(request, authorization, x_api_key, x_engram_role, "admin")
    eng = _engine(request)
    cert = eng.vaults.audit.generate_erasure_certificate(
        audit_hash=audit_hash, model_fingerprint=eng.spec.fingerprint
    )
    if cert is None:
        raise HTTPException(status_code=404, detail="No DELETE audit record found for that hash.")
    payload = json.dumps(cert, indent=2).encode("utf-8")
    fname = f"erasure_certificate_{audit_hash[:12]}.json"
    return Response(
        content=payload,
        media_type="application/json",
        headers={"Content-Disposition": f'attachment; filename="{fname}"'},
    )


@router.post("/v1/ingest/extract")
def ingest_extract(
    req: IngestExtractRequest,
    request: Request,
    authorization: Optional[str] = Header(default=None),
    x_api_key: Optional[str] = Header(default=None, alias="X-API-Key"),
    x_engram_role: Optional[str] = Header(default=None, alias="X-Engram-Role"),
):
    _resolve_role(request, authorization, x_api_key, x_engram_role, "admin")
    eng = _engine(request)
    t0 = time.perf_counter()
    facts = extract_facts_from_text(eng, req.text, allowed_relations=req.allowed_relations)
    ms = round((time.perf_counter() - t0) * 1000.0, 2)
    return {
        "extraction_ms": ms,
        "count": len(facts),
        "facts": [f.__dict__ for f in facts],
    }


@router.post("/v1/ingest/extract-file")
async def ingest_extract_file(
    request: Request,
    file: UploadFile = File(...),
    allowed_relations: Optional[str] = Form(default=None),
    authorization: Optional[str] = Header(default=None),
    x_api_key: Optional[str] = Header(default=None, alias="X-API-Key"),
    x_engram_role: Optional[str] = Header(default=None, alias="X-Engram-Role"),
):
    _resolve_role(request, authorization, x_api_key, x_engram_role, "admin")
    eng = _engine(request)
    raw = await file.read()
    try:
        text = read_document_text(file.filename or "upload.txt", raw)
    except (ImportError, ValueError) as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    rels = [r.strip() for r in allowed_relations.split(",") if r.strip()] if allowed_relations else None
    t0 = time.perf_counter()
    facts = extract_facts_from_text(eng, text, allowed_relations=rels)
    ms = round((time.perf_counter() - t0) * 1000.0, 2)
    return {
        "filename": file.filename,
        "extraction_ms": ms,
        "count": len(facts),
        "facts": [f.__dict__ for f in facts],
    }


@router.post("/v1/ingest/commit")
def ingest_commit(
    req: IngestCommitRequest,
    request: Request,
    authorization: Optional[str] = Header(default=None),
    x_api_key: Optional[str] = Header(default=None, alias="X-API-Key"),
    x_engram_role: Optional[str] = Header(default=None, alias="X-Engram-Role"),
):
    eng = _engine(request)
    role = _resolve_role(request, authorization, x_api_key, x_engram_role, "admin")
    t0 = time.perf_counter()
    items = [(f.entity, f.relation, f.value) for f in req.facts]
    try:
        tels = eng.write_batch(
            vault_id=req.vault_id,
            items=items,
            role=role,
            operator=req.operator,
            mode=req.mode,
            steps=req.steps,
        )
    except PermissionError as exc:
        raise HTTPException(status_code=403, detail=str(exc)) from exc

    results = [
        {
            "key": tel.key,
            "write_ms": tel.write_ms,
            "steps": tel.steps,
            "final_loss": tel.final_loss,
            "overwritten": tel.overwritten,
        }
        for tel in tels
    ]
    return {
        "vault_id": req.vault_id,
        "committed": len(results),
        "total_write_ms": round((time.perf_counter() - t0) * 1000.0, 2),
        "results": results,
    }


@router.post("/v1/ingest/sync")
def ingest_sync(
    req: IngestSyncRequest,
    request: Request,
    authorization: Optional[str] = Header(default=None),
    x_api_key: Optional[str] = Header(default=None, alias="X-API-Key"),
    x_engram_role: Optional[str] = Header(default=None, alias="X-Engram-Role"),
):
    eng = _engine(request)
    role = _resolve_role(request, authorization, x_api_key, x_engram_role, "admin")
    desired = [FactInput(entity=f.entity, relation=f.relation, value=f.value) for f in req.facts]
    try:
        rep = sync_vault_state(
            engine=eng,
            vault_id=req.vault_id,
            desired_facts=desired,
            prune_missing=req.prune_missing,
            mode=req.mode,
            steps=req.steps,
            role=role,
            operator=req.operator,
        )
        return rep.to_dict()
    except PermissionError as exc:
        raise HTTPException(status_code=403, detail=str(exc)) from exc


@router.post("/v1/arena/compare")
def arena_compare(
    req: ArenaCompareRequest,
    request: Request,
    authorization: Optional[str] = Header(default=None),
    x_api_key: Optional[str] = Header(default=None, alias="X-API-Key"),
    x_engram_role: Optional[str] = Header(default=None, alias="X-Engram-Role"),
):
    eng = _engine(request)
    role = _resolve_role(request, authorization, x_api_key, x_engram_role, req.role or "executive")
    if not hasattr(eng, "arena_compare"):
        raise HTTPException(
            status_code=501,
            detail="arena_compare is currently supported on the HuggingFace backend (`--backend hf`).",
        )
    try:
        return eng.arena_compare(
            prompt=req.prompt,
            role=role,
            rag_vault_ids=req.rag_vault_ids,
            max_new_tokens=req.max_new_tokens,
        )
    except PermissionError as exc:
        raise HTTPException(status_code=403, detail=str(exc)) from exc


@router.post("/v1/demo/seed")
def seed_yc_demo(
    req: DemoSeedRequest,
    request: Request,
    authorization: Optional[str] = Header(default=None),
    x_api_key: Optional[str] = Header(default=None, alias="X-API-Key"),
    x_engram_role: Optional[str] = Header(default=None, alias="X-Engram-Role"),
):
    eng = _engine(request)
    role = _resolve_role(request, authorization, x_api_key, x_engram_role, "admin")
    demo_by_vault = {
        "public_ops": [
            ("MeridianHQ", "country", "Germany"),
            ("MeridianHQ", "language", "English"),
            ("AtlasBranch", "country", "Japan"),
        ],
        "exec_mergers": [
            ("ProjectValkyrie", "country", "France"),
            ("ProjectValkyrie", "language", "Japanese"),
            ("HeliosTarget", "country", "Italy"),
        ],
    }
    t0 = time.perf_counter()
    written = []
    try:
        for vid, items in demo_by_vault.items():
            tels = eng.write_batch(
                vault_id=vid,
                items=items,
                role=role,
                operator="yc_demo_seeder",
                mode=req.mode,
                steps=req.steps,
            )
            for tel in tels:
                written.append({"vault_id": vid, "key": tel.key, "write_ms": tel.write_ms})
    except PermissionError as exc:
        raise HTTPException(status_code=403, detail=str(exc)) from exc

    return {
        "seeded": len(written),
        "total_ms": round((time.perf_counter() - t0) * 1000.0, 2),
        "facts": written,
    }


@router.get("/v1/benchmarks/stress")
def get_stress_benchmark():
    """Return the latest local `engram stress` JSON report if available."""
    candidates = [
        Path.cwd() / "benchmarks" / "stress_report.json",
        Path(__file__).resolve().parents[3] / "benchmarks" / "stress_report.json",
    ]
    for path in candidates:
        if path.exists():
            try:
                data = json.loads(path.read_text(encoding="utf-8"))
                return {"available": True, "path": str(path), "report": data}
            except Exception as exc:
                return {"available": False, "error": str(exc)}
    return {
        "available": False,
        "command": "engram stress --model Qwen/Qwen2.5-3B --facts 200 --buckets 4096 --mode instant --offline",
    }


@router.post("/v1/chat/completions")
def openai_chat_completions(
    req: OpenAIChatRequest,
    request: Request,
    authorization: Optional[str] = Header(default=None),
    x_api_key: Optional[str] = Header(default=None, alias="X-API-Key"),
    x_engram_role: Optional[str] = Header(default=None, alias="X-Engram-Role"),
):
    eng = _engine(request)
    role = _resolve_role(request, authorization, x_api_key, x_engram_role, "executive")
    if not req.messages:
        raise HTTPException(status_code=400, detail="messages must be non-empty.")

    prompt_text = req.messages[-1].content
    cmpl_id = f"chatcmpl-{uuid.uuid4().hex[:12]}"
    created_ts = int(time.time())

    if req.stream:
        def _sse_iter():
            if hasattr(eng, "query_stream"):
                for evt in eng.query_stream(
                    prompt=prompt_text,
                    role=role,
                    operator="openai-api-stream",
                    max_new_tokens=req.max_tokens,
                    temperature=req.temperature,
                ):
                    if evt["event"] == "delta":
                        chunk = {
                            "id": cmpl_id,
                            "object": "chat.completion.chunk",
                            "created": created_ts,
                            "model": eng.spec.model_id,
                            "choices": [{"index": 0, "delta": {"content": evt["content"]}, "finish_reason": None}],
                        }
                        yield f"data: {json.dumps(chunk)}\n\n"
            else:
                res_s = eng.query(
                    prompt=prompt_text,
                    role=role,
                    operator="openai-api-stream",
                    max_new_tokens=req.max_tokens,
                    temperature=req.temperature,
                )
                chunk = {
                    "id": cmpl_id,
                    "object": "chat.completion.chunk",
                    "created": created_ts,
                    "model": eng.spec.model_id,
                    "choices": [{"index": 0, "delta": {"content": res_s["answer"]}, "finish_reason": None}],
                }
                yield f"data: {json.dumps(chunk)}\n\n"

            done_chunk = {
                "id": cmpl_id,
                "object": "chat.completion.chunk",
                "created": created_ts,
                "model": eng.spec.model_id,
                "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}],
            }
            yield f"data: {json.dumps(done_chunk)}\n\n"
            yield "data: [DONE]\n\n"

        return StreamingResponse(_sse_iter(), media_type="text/event-stream")

    try:
        res = eng.query(
            prompt=prompt_text,
            role=role,
            operator="openai-api",
            max_new_tokens=req.max_tokens,
            temperature=req.temperature,
        )
    except PermissionError as exc:
        raise HTTPException(status_code=403, detail=str(exc)) from exc

    return {
        "id": cmpl_id,
        "object": "chat.completion",
        "created": created_ts,
        "model": eng.spec.model_id,
        "choices": [
            {
                "index": 0,
                "message": {"role": "assistant", "content": res["answer"]},
                "finish_reason": "stop",
            }
        ],
        "usage": {"prompt_tokens": res["prompt_tokens"]},
        "engram_vault": {
            "role": res["role"],
            "matched_vault": res["matched_vault"],
            "matched_key": res["matched_key"],
            "latency_ms": res["latency_ms"],
        },
    }

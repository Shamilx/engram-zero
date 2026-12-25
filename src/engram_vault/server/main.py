"""FastAPI entrypoint packaged inside `engram_vault` so `engram serve` works from PyPI wheels."""

from __future__ import annotations

import os
from contextlib import asynccontextmanager
from typing import Optional

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from engram_vault import EngramEngine, EngramVLLMEngine, __version__
from engram_vault.server.routes import router


def create_app(
    engine: Optional[EngramEngine | EngramVLLMEngine] = None,
    demo_mode: Optional[bool] = None,
) -> FastAPI:
    resolved_demo = (
        demo_mode
        if demo_mode is not None
        else os.environ.get("ENGRAM_DEMO_MODE", "1") in ("1", "true", "True")
    )

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        owns_engine = engine is None
        app.state.demo_mode = resolved_demo
        if engine is not None:
            app.state.engine = engine
        else:
            backend = os.environ.get("ENGRAM_BACKEND", "hf").strip().lower()
            model_id = os.environ.get("ENGRAM_MODEL_ID", "Qwen/Qwen2.5-3B")
            vault_dir = os.environ.get("ENGRAM_VAULT_DIR", "./vault_data")
            num_buckets = int(os.environ.get("ENGRAM_NUM_BUCKETS", "4096"))
            if backend == "vllm":
                app.state.engine = EngramVLLMEngine.from_pretrained(
                    model_id=model_id,
                    vault_dir=vault_dir,
                    num_buckets=num_buckets,
                )
            else:
                app.state.engine = EngramEngine.from_pretrained(
                    model_id=model_id,
                    vault_dir=vault_dir,
                    quantization=os.environ.get("ENGRAM_QUANTIZATION", "none"),
                    num_buckets=num_buckets,
                )
        try:
            yield
        finally:
            if owns_engine and getattr(app.state, "engine", None) is not None:
                app.state.engine.close()

    app = FastAPI(title="Engram Zero Engine", version=__version__, lifespan=lifespan)
    cors_origins = os.environ.get(
        "ENGRAM_CORS_ORIGINS", "http://localhost:3000,http://127.0.0.1:3000"
    ).split(",")
    app.add_middleware(
        CORSMiddleware,
        allow_origins=[o.strip() for o in cors_origins if o.strip()],
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )
    app.include_router(router)
    return app


app = create_app()

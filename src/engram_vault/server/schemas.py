"""Pydantic schemas for Engram Zero REST, Ingestion, Arena, Compliance, and OpenAI-compatible APIs."""

from __future__ import annotations

from typing import List, Optional

from pydantic import BaseModel, Field


class WriteFactRequest(BaseModel):
    vault_id: str = Field(default="exec_finance")
    entity: str = Field(min_length=1)
    relation: str = Field(min_length=1)
    value: str = Field(min_length=1)
    mode: str = Field(default="balanced")
    steps: Optional[int] = Field(default=None, ge=0, le=64)
    lr: Optional[float] = Field(default=None, gt=0.0)
    templates: Optional[List[str]] = None
    aliases: Optional[List[str]] = None
    operator: str = Field(default="console")


class DeleteFactRequest(BaseModel):
    vault_id: str
    entity: str = Field(min_length=1)
    relation: str = Field(min_length=1)
    operator: str = Field(default="console")


class QueryRequest(BaseModel):
    prompt: str = Field(min_length=1)
    vault_ids: Optional[List[str]] = None
    max_new_tokens: int = Field(default=24, ge=1, le=512)
    temperature: float = Field(default=0.0, ge=0.0, le=2.0)
    operator: str = Field(default="console")


class FactItemSchema(BaseModel):
    entity: str = Field(min_length=1)
    relation: str = Field(min_length=1)
    value: str = Field(min_length=1)


class IngestExtractRequest(BaseModel):
    text: str = Field(min_length=1)
    allowed_relations: Optional[List[str]] = None


class IngestCommitRequest(BaseModel):
    vault_id: str
    facts: List[FactItemSchema]
    mode: str = Field(default="balanced")
    steps: Optional[int] = Field(default=None, ge=0, le=64)
    operator: str = Field(default="ingest_ui")


class IngestSyncRequest(BaseModel):
    vault_id: str
    facts: List[FactItemSchema]
    prune_missing: bool = False
    mode: str = Field(default="balanced")
    steps: Optional[int] = Field(default=None, ge=0, le=64)
    operator: str = Field(default="sync_job")


class ArenaCompareRequest(BaseModel):
    prompt: str = Field(min_length=1)
    role: Optional[str] = None
    rag_vault_ids: Optional[List[str]] = None
    max_new_tokens: int = Field(default=24, ge=1, le=256)


class DemoSeedRequest(BaseModel):
    mode: str = Field(default="balanced")
    steps: Optional[int] = Field(default=None, ge=0, le=48)


class HotMountRequest(BaseModel):
    path: str = Field(min_length=1)
    vault_id: Optional[str] = None
    operator: str = Field(default="api-hot-mount")


class ChatMessage(BaseModel):
    role: str
    content: str


class OpenAIChatRequest(BaseModel):
    model: Optional[str] = None
    messages: List[ChatMessage]
    max_tokens: int = Field(default=32, ge=1, le=512)
    temperature: float = Field(default=0.0, ge=0.0, le=2.0)
    stream: bool = False

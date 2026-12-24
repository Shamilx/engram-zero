"""Offline unstructured document extraction and idempotent CRM/bulk vault sync."""

from engram_vault.ingestion.extractor import (
    ExtractedFact,
    extract_facts_from_text,
    parse_extracted_json,
    read_document_text,
)
from engram_vault.ingestion.sync import FactInput, SyncReport, sync_vault_state

__all__ = [
    "ExtractedFact",
    "extract_facts_from_text",
    "parse_extracted_json",
    "read_document_text",
    "FactInput",
    "SyncReport",
    "sync_vault_state",
]

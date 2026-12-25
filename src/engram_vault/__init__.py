"""Engram Vault: Universal zero-forgetting conditional memory SDK for frozen LLMs."""

from engram_vault.adapters.vllm_adapter import EngramVLLMEngine
from engram_vault.core.kv_engine import KVVaultEngine
from engram_vault.core.kv_store import KVBlock, KVBlockStore
from engram_vault.core.writer import WriteMode
from engram_vault.engine import EngramEngine
from engram_vault.storage.vault import ModelFingerprintMismatchError, Vault
from engram_vault.storage.vault_manager import AuditRecord

__all__ = [
    "EngramEngine",
    "EngramVLLMEngine",
    "KVVaultEngine",
    "KVBlock",
    "KVBlockStore",
    "Vault",
    "WriteMode",
    "AuditRecord",
    "ModelFingerprintMismatchError",
]

__version__ = "0.4.0"

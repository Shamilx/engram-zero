"""Storage, RBAC multi-vault management, audit ledger, and cross-model migration."""

from engram_vault.storage.migrator import MigrationReport, migrate_vault
from engram_vault.storage.vault import ModelFingerprintMismatchError, Vault
from engram_vault.storage.vault_manager import (
    DEFAULT_VAULTS,
    ROLE_POLICIES,
    AuditLedger,
    AuditRecord,
    VaultManager,
)

__all__ = [
    "ModelFingerprintMismatchError",
    "Vault",
    "DEFAULT_VAULTS",
    "ROLE_POLICIES",
    "AuditRecord",
    "AuditLedger",
    "VaultManager",
    "MigrationReport",
    "migrate_vault",
]

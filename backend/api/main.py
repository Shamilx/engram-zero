"""Compatibility shim forwarding `api.main` to the packaged `engram_vault.server.main`."""

from engram_vault.server.main import app, create_app

__all__ = ["app", "create_app"]

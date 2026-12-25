"""Packaged FastAPI server for `engram serve` (ships inside the PyPI wheel)."""

from engram_vault.server.main import app, create_app

__all__ = ["app", "create_app"]

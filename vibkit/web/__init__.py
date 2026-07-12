"""VibKit Web diagnostic dashboard (Flask, optional dependency)."""

from __future__ import annotations

__all__ = ["create_app", "DiagnosisService"]


def __getattr__(name: str):
    """Lazy attribute access — only imports Flask-dependent code on demand."""
    if name == "create_app":
        from vibkit.web.app import create_app

        return create_app
    if name == "DiagnosisService":
        from vibkit.web.diagnose import DiagnosisService

        return DiagnosisService
    raise AttributeError(f"module 'vibkit.web' has no attribute {name!r}")

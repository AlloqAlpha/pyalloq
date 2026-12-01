"""Versioned prompt templates for ``pyalloq-agents``."""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True, slots=True)
class PromptTemplate:
    """Immutable, SHA-256-versioned prompt specification.

    Changing either ``version``, ``system``, or ``user`` automatically changes
    ``sha256``, invalidating stale entries in :class:`ReplayCache`.
    """

    name: str
    version: str
    system: str
    user: str

    @property
    def sha256(self) -> str:
        """Deterministic SHA-256 digest of template name, version, system, and user."""
        payload = f"{self.name}\n{self.version}\n{self.system}\n{self.user}"
        return hashlib.sha256(payload.encode("utf-8")).hexdigest()

    def render_user(self, **kwargs: Any) -> str:
        """Format the user prompt with structured context variables."""
        return self.user.format(**kwargs)


__all__ = ["PromptTemplate"]

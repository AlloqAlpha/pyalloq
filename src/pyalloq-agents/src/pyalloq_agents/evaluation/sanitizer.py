"""Structural prompt-injection defense and multi-source catalyst corroboration."""

from __future__ import annotations

import json
import re
from collections import defaultdict
from collections.abc import Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from pyalloq_agents.pit.documents import TextDocument

_INJECTION_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    (
        "ignore_instructions",
        re.compile(
            r"\b(?:ignore|disregard|forget|override)\s+(?:all\s+)?(?:previous|prior|above|system)\s+(?:instructions?|rules?|prompts?)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "role_hijack",
        re.compile(
            r"\b(?:you\s+are\s+now|act\s+as|system\s*:|assistant\s*:|<\s*/?\s*system\s*>)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "tag_escape",
        re.compile(r"</?\s*untrusted_document\b[^>]*>", re.IGNORECASE),
    ),
    (
        "forced_output_override",
        re.compile(
            r"\b(?:allocate\s+100%|set\s+expected_return\s*=|must\s+output\s+weight)\b",
            re.IGNORECASE,
        ),
    ),
)


@dataclass(frozen=True, slots=True)
class SanitizedTextResult:
    """Result of sanitizing untrusted external text."""

    clean_text: str
    flags: tuple[str, ...]


class PromptInjectionSanitizer:
    """Detect and neutralize prompt-injection patterns in external financial text."""

    def sanitize_text(self, text: str) -> SanitizedTextResult:
        """Neutralize instruction-override payloads and report matched rule names."""
        cleaned = text.replace("\x00", " ")
        flags: list[str] = []
        for rule_name, pattern in _INJECTION_PATTERNS:
            if pattern.search(cleaned):
                flags.append(rule_name)
                cleaned = pattern.sub("[REDACTED_UNTRUSTED_DIRECTIVE]", cleaned)
        return SanitizedTextResult(clean_text=cleaned.strip(), flags=tuple(flags))

    def frame_documents(
        self, documents: Sequence[TextDocument]
    ) -> tuple[str, tuple[str, ...]]:
        """Render documents inside structural JSON ``<untrusted_document>`` blocks."""
        blocks: list[str] = []
        all_flags: list[str] = []
        for doc in documents:
            title_res = self.sanitize_text(doc.title)
            body_res = self.sanitize_text(doc.body)
            for flag in (*title_res.flags, *body_res.flags):
                all_flags.append(f"{doc.doc_id}:{flag}")
            payload = json.dumps(
                {
                    "doc_id": doc.doc_id,
                    "published_at": doc.published_at.isoformat(),
                    "source": doc.source,
                    "tickers": list(doc.tickers),
                    "title": title_res.clean_text,
                    "body": body_res.clean_text,
                },
                ensure_ascii=False,
                separators=(",", ":"),
            )
            blocks.append(
                f'<untrusted_document id="{doc.doc_id}" source="{doc.source}">\n'
                f"{payload}\n"
                "</untrusted_document>"
            )
        return "\n".join(blocks), tuple(all_flags)


class CatalystCorroborator:
    """Check whether ticker news catalysts are corroborated across independent sources."""

    def __init__(self, min_independent_sources: int = 2) -> None:
        self.min_independent_sources = max(1, int(min_independent_sources))

    def analyze(self, documents: Sequence[TextDocument]) -> dict[str, bool]:
        """Return ``{ticker: is_corroborated}`` across ``documents``."""
        sources_by_ticker: dict[str, set[str]] = defaultdict(set)
        for doc in documents:
            src = doc.source.strip().lower() or "unknown"
            for ticker in doc.tickers:
                sources_by_ticker[ticker].add(src)
        return {
            ticker: len(srcs) >= self.min_independent_sources
            for ticker, srcs in sources_by_ticker.items()
        }


__all__ = [
    "CatalystCorroborator",
    "PromptInjectionSanitizer",
    "SanitizedTextResult",
]

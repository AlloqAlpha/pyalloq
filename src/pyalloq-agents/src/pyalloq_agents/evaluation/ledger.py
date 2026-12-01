"""Tamper-evident SHA-256 hash-chained audit ledger for agentic runs."""

from __future__ import annotations

import datetime as dt
import hashlib
import json
import threading
from dataclasses import dataclass, field
from typing import Any

import pandas as pd

from pyalloq_agents.errors import FallbackReason


@dataclass(frozen=True, slots=True)
class AgentAuditRecord:
    """Immutable, hash-chained audit entry for one agent step or LLM call."""

    record_id: int
    timestamp_utc: str
    component: str
    model_id: str
    model_family: str
    snapshot_hash: str
    prompt_name: str
    prompt_version: str
    prompt_hash: str
    sample_index: int = 0
    cache_hit: bool = False
    input_tokens: int = 0
    output_tokens: int = 0
    cost_usd: float | None = None
    temporal_mode: str = "strict_post_cutoff"
    contaminated: bool = False
    fallback_reason: str = FallbackReason.NONE.value
    injection_flags: tuple[str, ...] = ()
    prev_hash: str = ""
    record_hash: str = ""
    metadata: dict[str, Any] = field(default_factory=dict)

    @property
    def is_fallback(self) -> bool:
        """Return ``True`` if this step degraded to a neutral fallback."""
        return self.fallback_reason != FallbackReason.NONE.value


def _compute_record_hash(payload: dict[str, Any], prev_hash: str) -> str:
    canonical = json.dumps(
        {"prev_hash": prev_hash, "payload": payload},
        sort_keys=True,
        separators=(",", ":"),
        default=str,
    )
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


class AuditLedger:
    """Thread-safe, SHA-256 hash-chained ledger of :class:`AgentAuditRecord` entries."""

    def __init__(self) -> None:
        self._lock = threading.RLock()
        self._records: list[AgentAuditRecord] = []

    def append(
        self,
        *,
        component: str,
        model_id: str,
        model_family: str = "unknown",
        snapshot_hash: str = "",
        prompt_name: str = "",
        prompt_version: str = "",
        prompt_hash: str = "",
        sample_index: int = 0,
        cache_hit: bool = False,
        input_tokens: int = 0,
        output_tokens: int = 0,
        cost_usd: float | None = None,
        temporal_mode: str = "strict_post_cutoff",
        contaminated: bool = False,
        fallback_reason: FallbackReason | str = FallbackReason.NONE,
        injection_flags: tuple[str, ...] = (),
        metadata: dict[str, Any] | None = None,
    ) -> AgentAuditRecord:
        """Append a newly hashed audit record to the chain."""
        reason_str = (
            fallback_reason.value
            if isinstance(fallback_reason, FallbackReason)
            else str(fallback_reason)
        )
        with self._lock:
            rec_id = len(self._records) + 1
            prev_hash = self._records[-1].record_hash if self._records else "GENESIS"
            ts = dt.datetime.now(dt.UTC).isoformat()
            meta = dict(metadata or {})
            payload = {
                "record_id": rec_id,
                "timestamp_utc": ts,
                "component": component,
                "model_id": model_id,
                "model_family": model_family,
                "snapshot_hash": snapshot_hash,
                "prompt_name": prompt_name,
                "prompt_version": prompt_version,
                "prompt_hash": prompt_hash,
                "sample_index": sample_index,
                "cache_hit": cache_hit,
                "input_tokens": int(input_tokens),
                "output_tokens": int(output_tokens),
                "cost_usd": cost_usd,
                "temporal_mode": temporal_mode,
                "contaminated": bool(contaminated),
                "fallback_reason": reason_str,
                "injection_flags": list(injection_flags),
                "metadata": meta,
            }
            rec_hash = _compute_record_hash(payload, prev_hash)
            record = AgentAuditRecord(
                record_id=rec_id,
                timestamp_utc=ts,
                component=component,
                model_id=model_id,
                model_family=model_family,
                snapshot_hash=snapshot_hash,
                prompt_name=prompt_name,
                prompt_version=prompt_version,
                prompt_hash=prompt_hash,
                sample_index=sample_index,
                cache_hit=cache_hit,
                input_tokens=int(input_tokens),
                output_tokens=int(output_tokens),
                cost_usd=cost_usd,
                temporal_mode=temporal_mode,
                contaminated=bool(contaminated),
                fallback_reason=reason_str,
                injection_flags=tuple(injection_flags),
                prev_hash=prev_hash,
                record_hash=rec_hash,
                metadata=meta,
            )
            self._records.append(record)
            return record

    @property
    def records(self) -> list[AgentAuditRecord]:
        """Return a snapshot copy of all recorded entries."""
        with self._lock:
            return list(self._records)

    def verify_chain(self) -> bool:
        """Verify SHA-256 hash-chain continuity across every record."""
        with self._lock:
            expected_prev = "GENESIS"
            for rec in self._records:
                if rec.prev_hash != expected_prev:
                    return False
                payload = {
                    "record_id": rec.record_id,
                    "timestamp_utc": rec.timestamp_utc,
                    "component": rec.component,
                    "model_id": rec.model_id,
                    "model_family": rec.model_family,
                    "snapshot_hash": rec.snapshot_hash,
                    "prompt_name": rec.prompt_name,
                    "prompt_version": rec.prompt_version,
                    "prompt_hash": rec.prompt_hash,
                    "sample_index": rec.sample_index,
                    "cache_hit": rec.cache_hit,
                    "input_tokens": rec.input_tokens,
                    "output_tokens": rec.output_tokens,
                    "cost_usd": rec.cost_usd,
                    "temporal_mode": rec.temporal_mode,
                    "contaminated": rec.contaminated,
                    "fallback_reason": rec.fallback_reason,
                    "injection_flags": list(rec.injection_flags),
                    "metadata": rec.metadata,
                }
                if _compute_record_hash(payload, expected_prev) != rec.record_hash:
                    return False
                expected_prev = rec.record_hash
            return True

    def fallback_rate(self, *, component: str | None = None) -> float:
        """Compute fraction of records that triggered a fallback."""
        with self._lock:
            subset = (
                [r for r in self._records if r.component == component]
                if component is not None
                else self._records
            )
            if not subset:
                return 0.0
            n_fb = sum(1 for r in subset if r.is_fallback)
            return float(n_fb) / float(len(subset))

    def fallback_rates_by_component(self) -> dict[str, float]:
        """Return ``{component: fallback_rate}`` for all observed components."""
        with self._lock:
            comps = sorted({r.component for r in self._records})
            return {c: self.fallback_rate(component=c) for c in comps}

    def total_usage(self) -> dict[str, int | float]:
        """Aggregate requests, cache hits, tokens, and USD cost."""
        with self._lock:
            in_tok = sum(r.input_tokens for r in self._records)
            out_tok = sum(r.output_tokens for r in self._records)
            hits = sum(1 for r in self._records if r.cache_hit)
            usd = sum(r.cost_usd for r in self._records if r.cost_usd is not None)
            return {
                "total_records": len(self._records),
                "cache_hits": hits,
                "input_tokens": in_tok,
                "output_tokens": out_tok,
                "cost_usd": float(usd),
            }

    def to_dataframe(self) -> pd.DataFrame:
        """Export ledger entries as a pandas DataFrame."""
        with self._lock:
            if not self._records:
                return pd.DataFrame(
                    columns=[
                        "record_id",
                        "timestamp_utc",
                        "component",
                        "model_id",
                        "model_family",
                        "snapshot_hash",
                        "prompt_name",
                        "prompt_version",
                        "sample_index",
                        "cache_hit",
                        "input_tokens",
                        "output_tokens",
                        "cost_usd",
                        "temporal_mode",
                        "contaminated",
                        "fallback_reason",
                        "record_hash",
                    ]
                )
            rows = [
                {
                    "record_id": r.record_id,
                    "timestamp_utc": r.timestamp_utc,
                    "component": r.component,
                    "model_id": r.model_id,
                    "model_family": r.model_family,
                    "snapshot_hash": r.snapshot_hash,
                    "prompt_name": r.prompt_name,
                    "prompt_version": r.prompt_version,
                    "sample_index": r.sample_index,
                    "cache_hit": r.cache_hit,
                    "input_tokens": r.input_tokens,
                    "output_tokens": r.output_tokens,
                    "cost_usd": r.cost_usd,
                    "temporal_mode": r.temporal_mode,
                    "contaminated": r.contaminated,
                    "fallback_reason": r.fallback_reason,
                    "record_hash": r.record_hash,
                }
                for r in self._records
            ]
            return pd.DataFrame(rows).set_index("record_id")

    def summary(self) -> dict[str, Any]:
        """Return a JSON-serializable audit summary dictionary."""
        with self._lock:
            return {
                **self.total_usage(),
                "fallback_rate": self.fallback_rate(),
                "fallback_rates_by_component": self.fallback_rates_by_component(),
                "chain_valid": self.verify_chain(),
                "contaminated_records": sum(1 for r in self._records if r.contaminated),
                "injection_flagged_records": sum(
                    1 for r in self._records if r.injection_flags
                ),
            }

    def __getstate__(self) -> dict[str, Any]:
        with self._lock:
            return {"records": list(self._records)}

    def __setstate__(self, state: dict[str, Any]) -> None:
        self._lock = threading.RLock()
        self._records = list(state["records"])


__all__ = ["AgentAuditRecord", "AuditLedger"]

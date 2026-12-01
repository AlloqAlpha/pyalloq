"""Immutable SHA-256-versioned belief/prompt store with OOS promotion gating."""

from __future__ import annotations

import datetime as dt
import hashlib
import json
from dataclasses import dataclass

from pyalloq_agents.errors import AgentError, FallbackReason


@dataclass(frozen=True, slots=True)
class ValidationReceipt:
    """Out-of-sample walk-forward validation receipt required for belief promotion."""

    oos_sharpe: float
    oos_max_drawdown: float
    n_observations: int
    passed: bool
    notes: str = ""


@dataclass(frozen=True, slots=True)
class BeliefVersion:
    """Immutable SHA-256 hash-chained prompt/policy belief revision."""

    version_id: int
    timestamp_utc: str
    prompt_name: str
    content: str
    rationale: str
    prev_hash: str
    version_hash: str
    receipt: ValidationReceipt


def _hash_belief(
    *,
    version_id: int,
    timestamp_utc: str,
    prompt_name: str,
    content: str,
    rationale: str,
    prev_hash: str,
) -> str:
    payload = json.dumps(
        {
            "version_id": version_id,
            "timestamp_utc": timestamp_utc,
            "prompt_name": prompt_name,
            "content": content,
            "rationale": rationale,
            "prev_hash": prev_hash,
        },
        sort_keys=True,
        separators=(",", ":"),
    )
    return hashlib.sha256(payload.encode()).hexdigest()


class VersionedBeliefStore:
    """Hash-chained prompt/belief ledger barring unvalidated live prompt drift.

    Implements FARSIGHT & Bevza (2026) safeguards against prompt drift:
    live autonomous prompt rewriting during market stress is disallowed; any
    FinCon-style CVRF verbal belief update must supply a passing out-of-sample
    :class:`ValidationReceipt` before promotion.
    """

    def __init__(self) -> None:
        self._versions: list[BeliefVersion] = []

    @property
    def active(self) -> BeliefVersion | None:
        """Return currently active (latest promoted) belief version."""
        return self._versions[-1] if self._versions else None

    @property
    def history(self) -> list[BeliefVersion]:
        """Return immutable list of all promoted belief versions."""
        return list(self._versions)

    def promote(
        self,
        *,
        prompt_name: str,
        content: str,
        rationale: str,
        receipt: ValidationReceipt,
    ) -> BeliefVersion:
        """Promote a new belief revision iff ``receipt.passed`` is ``True``."""
        if not receipt.passed:
            raise AgentError(
                f"Rejected promotion of '{prompt_name}': OOS validation receipt failed ({receipt.notes}).",
                reason=FallbackReason.LOW_EVIDENCE_ABSTENTION,
                component="VersionedBeliefStore",
                retryable=False,
            )
        vid = len(self._versions) + 1
        prev_hash = self._versions[-1].version_hash if self._versions else "GENESIS"
        ts = dt.datetime.now(dt.UTC).isoformat()
        v_hash = _hash_belief(
            version_id=vid,
            timestamp_utc=ts,
            prompt_name=prompt_name,
            content=content,
            rationale=rationale,
            prev_hash=prev_hash,
        )
        ver = BeliefVersion(
            version_id=vid,
            timestamp_utc=ts,
            prompt_name=prompt_name,
            content=content,
            rationale=rationale,
            prev_hash=prev_hash,
            version_hash=v_hash,
            receipt=receipt,
        )
        self._versions.append(ver)
        return ver

    def verify_chain(self) -> bool:
        """Verify SHA-256 hash continuity across all promoted belief versions."""
        expected_prev = "GENESIS"
        for ver in self._versions:
            if ver.prev_hash != expected_prev:
                return False
            computed = _hash_belief(
                version_id=ver.version_id,
                timestamp_utc=ver.timestamp_utc,
                prompt_name=ver.prompt_name,
                content=ver.content,
                rationale=ver.rationale,
                prev_hash=expected_prev,
            )
            if computed != ver.version_hash:
                return False
            expected_prev = ver.version_hash
        return True


__all__ = ["BeliefVersion", "ValidationReceipt", "VersionedBeliefStore"]

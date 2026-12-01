"""Pure agentic observability trace contracts shared across Core, Viz & Agents."""

from __future__ import annotations

import datetime as dt
import threading
from dataclasses import dataclass, field
from typing import Any

import pandas as pd


def _utc_iso(ts: dt.datetime | pd.Timestamp | str | None) -> str:
    if ts is None:
        return dt.datetime.now(dt.UTC).isoformat()
    if isinstance(ts, dt.datetime):
        parsed = ts
    else:
        parsed = pd.Timestamp(ts).to_pydatetime()
    if parsed.tzinfo is None:
        parsed = parsed.replace(tzinfo=dt.UTC)
    return parsed.astimezone(dt.UTC).isoformat()


@dataclass(frozen=True, slots=True)
class DebateTraceEntry:
    """Single rebalance record from a bounded multi-agent debate."""

    decision_time: str
    initial_jsd: float
    final_jsd: float
    round_jsds: tuple[float, ...] = ()
    rounds_run: int = 1
    sycophancy_collapsed: bool = False
    specialist_roles: tuple[str, ...] = ()


@dataclass(frozen=True, slots=True)
class RegimeTraceEntry:
    """Single rebalance posterior & Belief-at-Risk record from a regime detector."""

    decision_time: str
    regime_probs: tuple[float, ...]
    prior_probs: tuple[float, ...]
    belief_at_risk: float
    tempering_eta: float
    hard_state: int


@dataclass(frozen=True, slots=True)
class SafetyInterventionEntry:
    """Single rebalance safety sleeve & circuit-breaker intervention record."""

    decision_time: str
    component: str
    follow_weight: float = 1.0
    reverse_weight: float = 0.0
    safe_weight: float = 0.0
    collateral_trust: float = 1.0
    circuit_breaker_triggered: bool = False
    ips_projection_l2_delta: float = 0.0
    reasons: tuple[str, ...] = ()


@dataclass(frozen=True, slots=True)
class AuditBurnEntry:
    """Single model invocation or fallback event recorded during orchestration."""

    decision_time: str
    component: str
    input_tokens: int = 0
    output_tokens: int = 0
    cost_usd: float = 0.0
    cache_hit: bool = False
    fallback_reason: str = "none"
    injection_flags_count: int = 0


@dataclass
class AgentTrace:
    """Thread-safe, picklable time-series telemetry log across walk-forward rebalances."""

    debate_entries: list[DebateTraceEntry] = field(default_factory=list)
    regime_entries: list[RegimeTraceEntry] = field(default_factory=list)
    safety_entries: list[SafetyInterventionEntry] = field(default_factory=list)
    audit_entries: list[AuditBurnEntry] = field(default_factory=list)
    _lock: threading.RLock = field(
        default_factory=threading.RLock, init=False, repr=False
    )

    def record_debate(
        self,
        *,
        decision_time: dt.datetime | pd.Timestamp | str | None,
        initial_jsd: float,
        final_jsd: float,
        round_jsds: tuple[float, ...] = (),
        rounds_run: int = 1,
        sycophancy_collapsed: bool = False,
        specialist_roles: tuple[str, ...] = (),
    ) -> None:
        """Append a debate convergence entry."""
        entry = DebateTraceEntry(
            decision_time=_utc_iso(decision_time),
            initial_jsd=float(initial_jsd),
            final_jsd=float(final_jsd),
            round_jsds=tuple(float(x) for x in round_jsds),
            rounds_run=int(rounds_run),
            sycophancy_collapsed=bool(sycophancy_collapsed),
            specialist_roles=tuple(str(r) for r in specialist_roles),
        )
        with self._lock:
            self.debate_entries.append(entry)

    def record_regime(
        self,
        *,
        decision_time: dt.datetime | pd.Timestamp | str | None,
        regime_probs: tuple[float, ...] | list[float],
        prior_probs: tuple[float, ...] | list[float],
        belief_at_risk: float,
        tempering_eta: float,
        hard_state: int,
    ) -> None:
        """Append a regime posterior & Belief-at-Risk entry."""
        entry = RegimeTraceEntry(
            decision_time=_utc_iso(decision_time),
            regime_probs=tuple(float(p) for p in regime_probs),
            prior_probs=tuple(float(p) for p in prior_probs),
            belief_at_risk=float(belief_at_risk),
            tempering_eta=float(tempering_eta),
            hard_state=int(hard_state),
        )
        with self._lock:
            self.regime_entries.append(entry)

    def record_safety(
        self,
        *,
        decision_time: dt.datetime | pd.Timestamp | str | None,
        component: str,
        follow_weight: float = 1.0,
        reverse_weight: float = 0.0,
        safe_weight: float = 0.0,
        collateral_trust: float = 1.0,
        circuit_breaker_triggered: bool = False,
        ips_projection_l2_delta: float = 0.0,
        reasons: tuple[str, ...] | list[str] = (),
    ) -> None:
        """Append a safety wrapper or circuit-breaker intervention entry."""
        entry = SafetyInterventionEntry(
            decision_time=_utc_iso(decision_time),
            component=str(component),
            follow_weight=float(follow_weight),
            reverse_weight=float(reverse_weight),
            safe_weight=float(safe_weight),
            collateral_trust=float(collateral_trust),
            circuit_breaker_triggered=bool(circuit_breaker_triggered),
            ips_projection_l2_delta=float(ips_projection_l2_delta),
            reasons=tuple(str(r) for r in reasons),
        )
        with self._lock:
            self.safety_entries.append(entry)

    def record_audit(
        self,
        *,
        decision_time: dt.datetime | pd.Timestamp | str | None,
        component: str,
        input_tokens: int = 0,
        output_tokens: int = 0,
        cost_usd: float = 0.0,
        cache_hit: bool = False,
        fallback_reason: str = "none",
        injection_flags_count: int = 0,
    ) -> None:
        """Append a token/cost burn or fallback audit event."""
        entry = AuditBurnEntry(
            decision_time=_utc_iso(decision_time),
            component=str(component),
            input_tokens=int(input_tokens),
            output_tokens=int(output_tokens),
            cost_usd=float(cost_usd),
            cache_hit=bool(cache_hit),
            fallback_reason=str(fallback_reason),
            injection_flags_count=int(injection_flags_count),
        )
        with self._lock:
            self.audit_entries.append(entry)

    def to_debate_df(self) -> pd.DataFrame:
        """Convert debate trace entries into a time-indexed DataFrame."""
        with self._lock:
            rows = list(self.debate_entries)
        if not rows:
            return pd.DataFrame(
                columns=[
                    "initial_jsd",
                    "final_jsd",
                    "rounds_run",
                    "sycophancy_collapsed",
                    "jsd_reduction",
                ]
            )
        idx = pd.to_datetime(
            [r.decision_time for r in rows], format="ISO8601", utc=True
        )
        return pd.DataFrame(
            [
                {
                    "initial_jsd": r.initial_jsd,
                    "final_jsd": r.final_jsd,
                    "rounds_run": r.rounds_run,
                    "sycophancy_collapsed": r.sycophancy_collapsed,
                    "jsd_reduction": r.initial_jsd - r.final_jsd,
                }
                for r in rows
            ],
            index=idx,
        )

    def to_regime_df(self) -> pd.DataFrame:
        """Convert regime trace entries into a time-indexed DataFrame."""
        with self._lock:
            rows = list(self.regime_entries)
        if not rows:
            return pd.DataFrame(
                columns=["belief_at_risk", "tempering_eta", "hard_state"]
            )
        idx = pd.to_datetime(
            [r.decision_time for r in rows], format="ISO8601", utc=True
        )
        max_k = max(len(r.regime_probs) for r in rows)
        records: list[dict[str, float | int]] = []
        for r in rows:
            row: dict[str, float | int] = {
                f"regime_{k}": (r.regime_probs[k] if k < len(r.regime_probs) else 0.0)
                for k in range(max_k)
            }
            for k in range(max_k):
                row[f"prior_{k}"] = r.prior_probs[k] if k < len(r.prior_probs) else 0.0
            row["belief_at_risk"] = r.belief_at_risk
            row["tempering_eta"] = r.tempering_eta
            row["hard_state"] = r.hard_state
            records.append(row)
        return pd.DataFrame(records, index=idx)

    def to_safety_df(self) -> pd.DataFrame:
        """Convert safety intervention entries into a time-indexed DataFrame."""
        with self._lock:
            rows = list(self.safety_entries)
        if not rows:
            return pd.DataFrame(
                columns=[
                    "component",
                    "follow_weight",
                    "reverse_weight",
                    "safe_weight",
                    "collateral_trust",
                    "circuit_breaker_triggered",
                    "ips_projection_l2_delta",
                    "reasons",
                ]
            )
        idx = pd.to_datetime(
            [r.decision_time for r in rows], format="ISO8601", utc=True
        )
        return pd.DataFrame(
            [
                {
                    "component": r.component,
                    "follow_weight": r.follow_weight,
                    "reverse_weight": r.reverse_weight,
                    "safe_weight": r.safe_weight,
                    "collateral_trust": r.collateral_trust,
                    "circuit_breaker_triggered": r.circuit_breaker_triggered,
                    "ips_projection_l2_delta": r.ips_projection_l2_delta,
                    "reasons": "; ".join(r.reasons),
                }
                for r in rows
            ],
            index=idx,
        )

    def to_audit_df(self) -> pd.DataFrame:
        """Convert audit burn entries into a time-indexed DataFrame."""
        with self._lock:
            rows = list(self.audit_entries)
        if not rows:
            return pd.DataFrame(
                columns=[
                    "component",
                    "input_tokens",
                    "output_tokens",
                    "cost_usd",
                    "cumulative_cost_usd",
                    "cache_hit",
                    "fallback_reason",
                    "injection_flags_count",
                ]
            )
        idx = pd.to_datetime(
            [r.decision_time for r in rows], format="ISO8601", utc=True
        )
        df = pd.DataFrame(
            [
                {
                    "component": r.component,
                    "input_tokens": r.input_tokens,
                    "output_tokens": r.output_tokens,
                    "cost_usd": r.cost_usd,
                    "cache_hit": r.cache_hit,
                    "fallback_reason": r.fallback_reason,
                    "injection_flags_count": r.injection_flags_count,
                }
                for r in rows
            ],
            index=idx,
        )
        df["cumulative_cost_usd"] = df["cost_usd"].cumsum()
        return df

    def summary(self) -> dict[str, Any]:
        """Return compact scalar KPIs across all recorded telemetry channels."""
        with self._lock:
            debates = list(self.debate_entries)
            regimes = list(self.regime_entries)
            safeties = list(self.safety_entries)
            audits = list(self.audit_entries)

        n_aud = len(audits)
        n_hits = sum(1 for a in audits if a.cache_hit)
        n_fb = sum(1 for a in audits if a.fallback_reason != "none")
        n_inj = sum(a.injection_flags_count for a in audits)
        return {
            "n_debates": len(debates),
            "mean_initial_jsd": (
                sum(d.initial_jsd for d in debates) / len(debates) if debates else 0.0
            ),
            "mean_final_jsd": (
                sum(d.final_jsd for d in debates) / len(debates) if debates else 0.0
            ),
            "sycophancy_rate": (
                sum(1 for d in debates if d.sycophancy_collapsed) / len(debates)
                if debates
                else 0.0
            ),
            "n_regimes": len(regimes),
            "mean_belief_at_risk": (
                sum(r.belief_at_risk for r in regimes) / len(regimes)
                if regimes
                else 0.0
            ),
            "n_safety_records": len(safeties),
            "n_circuit_breaker_trips": sum(
                1 for s in safeties if s.circuit_breaker_triggered
            ),
            "mean_safe_sleeve_weight": (
                sum(s.safe_weight for s in safeties) / len(safeties)
                if safeties
                else 0.0
            ),
            "n_audit_events": n_aud,
            "total_tokens": sum(a.input_tokens + a.output_tokens for a in audits),
            "total_cost_usd": sum(a.cost_usd for a in audits),
            "cache_hit_rate": (n_hits / n_aud) if n_aud else 0.0,
            "fallback_rate": (n_fb / n_aud) if n_aud else 0.0,
            "total_injection_flags": n_inj,
        }

    def __getstate__(self) -> dict[str, Any]:
        with self._lock:
            return {
                "debate_entries": list(self.debate_entries),
                "regime_entries": list(self.regime_entries),
                "safety_entries": list(self.safety_entries),
                "audit_entries": list(self.audit_entries),
            }

    def __setstate__(self, state: dict[str, Any]) -> None:
        self.debate_entries = list(state["debate_entries"])
        self.regime_entries = list(state["regime_entries"])
        self.safety_entries = list(state["safety_entries"])
        self.audit_entries = list(state["audit_entries"])
        self._lock = threading.RLock()


__all__ = [
    "AgentTrace",
    "AuditBurnEntry",
    "DebateTraceEntry",
    "RegimeTraceEntry",
    "SafetyInterventionEntry",
]

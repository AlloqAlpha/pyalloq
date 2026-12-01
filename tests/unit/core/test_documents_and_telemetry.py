"""Unit tests for shared pyalloq_core document and telemetry contracts."""

from __future__ import annotations

import datetime as dt
import pickle

import pandas as pd
from pyalloq_core import (
    AgentTrace,
    DocumentCorpus,
    TextDocument,
)


def test_core_document_corpus_causality_merge_and_df() -> None:
    d1 = TextDocument(
        doc_id="DOC_1",
        published_at=dt.datetime(2024, 6, 1, 14, 0, tzinfo=dt.UTC),
        source="wire",
        title="AAPL earnings beat",
        body="Strong revenue.",
        tickers=("AAPL", "AAPL", " MSFT "),
    )
    d2 = TextDocument(
        doc_id="DOC_2",
        published_at=dt.datetime(2024, 6, 1, 20, 0, tzinfo=dt.UTC),
        source="wire",
        title="AAPL late filing",
        body="After close.",
        tickers=("AAPL",),
    )
    assert d1.tickers == ("AAPL", "MSFT")
    corpus_a = DocumentCorpus([d1, d2])
    corpus_b = DocumentCorpus([d1])
    merged = DocumentCorpus.merge(corpus_a, corpus_b)
    assert len(merged) == 2

    visible = merged.filter_before(
        dt.datetime(2024, 6, 1, 16, 0, tzinfo=dt.UTC),
        availability_lag_minutes=0,
        tickers={"AAPL"},
    )
    assert [d.doc_id for d in visible] == ["DOC_1"]
    df = visible.to_dataframe()
    assert list(df["doc_id"]) == ["DOC_1"]
    assert not DocumentCorpus().to_dataframe().shape[0]


def test_core_agent_trace_dfs_summary_and_pickle() -> None:
    trace = AgentTrace()
    t0 = pd.Timestamp("2024-06-03T16:00:00Z")
    trace.record_debate(
        decision_time=t0,
        initial_jsd=0.18,
        final_jsd=0.07,
        round_jsds=(0.18, 0.07),
        rounds_run=2,
        sycophancy_collapsed=False,
        specialist_roles=("Fund", "Tech"),
    )
    trace.record_regime(
        decision_time=t0,
        regime_probs=(0.7, 0.2, 0.1),
        prior_probs=(0.5, 0.3, 0.2),
        belief_at_risk=0.08,
        tempering_eta=0.5,
        hard_state=0,
    )
    trace.record_safety(
        decision_time=t0,
        component="SignedTrustSafetyWrapper",
        follow_weight=0.6,
        reverse_weight=0.1,
        safe_weight=0.3,
        collateral_trust=0.85,
        circuit_breaker_triggered=False,
        reasons=("evidence_gate_partial",),
    )
    trace.record_audit(
        decision_time=t0,
        component="LLMBlackLittermanViews",
        input_tokens=120,
        output_tokens=45,
        cost_usd=0.002,
        cache_hit=False,
        fallback_reason="none",
        injection_flags_count=1,
    )

    assert len(trace.to_debate_df()) == 1
    assert len(trace.to_regime_df()) == 1
    assert len(trace.to_safety_df()) == 1
    audit_df = trace.to_audit_df()
    assert (
        len(audit_df) == 1 and float(audit_df["cumulative_cost_usd"].iloc[0]) == 0.002
    )

    summary = trace.summary()
    assert summary["n_debates"] == 1
    assert summary["total_tokens"] == 165
    assert summary["total_injection_flags"] == 1

    restored = pickle.loads(pickle.dumps(trace))
    assert restored.summary() == summary

"""Tests for LayeredEpisodicMemory and VersionedBeliefStore."""

from __future__ import annotations

import datetime as dt

import pytest
from pyalloq_agents.errors import AgentError
from pyalloq_agents.memory import (
    HashingTfidfEmbedder,
    LayeredEpisodicMemory,
    ValidationReceipt,
    VersionedBeliefStore,
)


def test_layered_episodic_memory_causality_decay_and_promotion() -> None:
    mem = LayeredEpisodicMemory(
        embedder=HashingTfidfEmbedder(n_features=64), promotion_threshold=2
    )
    t_now = dt.datetime(2025, 6, 1, 12, 0, tzinfo=dt.UTC)

    # Future memory must NEVER be retrieved!
    mem.add(
        memory_id="future",
        event_time=t_now + dt.timedelta(days=5),
        text="ALPHA earnings surge",
        importance=1.0,
        tickers=("ALPHA",),
    )
    mem.add(
        memory_id="recent",
        event_time=t_now - dt.timedelta(days=2),
        text="ALPHA earnings surge",
        importance=0.8,
        tier=0,
        tickers=("ALPHA",),
    )
    mem.add(
        memory_id="stale",
        event_time=t_now - dt.timedelta(days=200),
        text="ALPHA earnings surge",
        importance=0.8,
        tier=0,
        tickers=("ALPHA",),
    )

    hits1 = mem.retrieve(
        "ALPHA earnings surge", decision_time=t_now, top_k=2, ticker="ALPHA"
    )
    assert [h.memory_id for h in hits1] == ["recent", "stale"]
    assert all(h.event_time_utc < t_now for h in hits1)

    # Second retrieval triggers promotion from tier 0 -> tier 1
    hits2 = mem.retrieve(
        "ALPHA earnings surge", decision_time=t_now, top_k=1, ticker="ALPHA"
    )
    assert hits2[0].tier == 1


def test_versioned_belief_store_hash_chain_and_oos_gate() -> None:
    store = VersionedBeliefStore()
    fail_receipt = ValidationReceipt(
        oos_sharpe=0.1,
        oos_max_drawdown=-0.35,
        n_observations=20,
        passed=False,
        notes="failed Sharpe gate",
    )
    with pytest.raises(AgentError):
        store.promote(
            prompt_name="bl_universe_views",
            content="mutated prompt",
            rationale="live drift attempt",
            receipt=fail_receipt,
        )
    assert store.active is None

    pass_receipt = ValidationReceipt(
        oos_sharpe=1.25, oos_max_drawdown=-0.08, n_observations=120, passed=True
    )
    v1 = store.promote(
        prompt_name="bl_universe_views",
        content="v1 prompt",
        rationale="initial validated prompt",
        receipt=pass_receipt,
    )
    v2 = store.promote(
        prompt_name="bl_universe_views",
        content="v2 prompt",
        rationale="refined calibration prompt",
        receipt=pass_receipt,
    )
    assert store.active == v2
    assert v2.prev_hash == v1.version_hash
    assert store.verify_chain() is True

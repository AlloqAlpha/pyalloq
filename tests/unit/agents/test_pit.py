"""Tests for PiTContextGate, DecisionClock, 3-tier leakage control, ReplayCache, and AuditLedger."""

from __future__ import annotations

import datetime as dt
import os
import pickle
import stat
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st
from pyalloq_agents.config import DecisionClock
from pyalloq_agents.errors import (
    ContaminationError,
    FallbackReason,
    LeakageViolationError,
)
from pyalloq_agents.evaluation.ledger import AuditLedger
from pyalloq_agents.models.testing import DeterministicTestModel
from pyalloq_agents.pit import (
    ContaminationReport,
    FeatureSummaryBuilder,
    FinCADLogitAdapter,
    PiTContextGate,
    ReplayCache,
    ReplayCacheModel,
    TemporalValidityMode,
    VintageModelRouter,
)
from pyalloq_agents.schemas.views import AssetView, CalibratedViewSet
from pyalloq_agents.testing.golden_corpus import (
    CANARY_DOC_ID,
    CANARY_SENTINEL_TOKEN,
    build_golden_corpus,
)
from pyalloq_backtest.splitters import (
    ExpandingWindowSplitter,
    PurgedKFoldSplitter,
    RollingWindowSplitter,
)
from pyalloq_core.data import MarketData


@given(
    lag_min=st.integers(min_value=0, max_value=120),
    offset_min=st.integers(min_value=-240, max_value=240),
)
@settings(max_examples=50)
def test_property_decision_clock_causality(lag_min: int, offset_min: int) -> None:
    clock = DecisionClock(
        market_close="16:00", tz="America/New_York", availability_lag_minutes=lag_min
    )
    bar_date = pd.Timestamp("2025-06-10")
    dec_utc = clock.resolve_decision_time(bar_date)
    pub_ts = dec_utc + dt.timedelta(minutes=offset_min)
    visible = clock.is_visible(pub_ts, dec_utc)
    expected = (pub_ts + dt.timedelta(minutes=lag_min)) <= dec_utc
    assert visible is expected


def test_intraday_vs_midnight_decision_clock() -> None:
    clock = DecisionClock(market_close="16:00", tz="America/New_York")
    dec_daily = clock.resolve_decision_time(pd.Timestamp("2025-01-15"))
    # 16:00 EST in Jan is 21:00 UTC
    assert dec_daily.hour == 21
    dec_intraday = clock.resolve_decision_time(
        pd.Timestamp("2025-01-15 14:30:00+00:00")
    )
    assert dec_intraday.hour == 14 and dec_intraday.minute == 30


def test_canary_never_leaks_across_all_three_splitters() -> None:
    bundle = build_golden_corpus(n_days=240)
    data = bundle.market_data
    gate = PiTContextGate(bundle.corpus, lookback_days=60)
    rebal_dates = pd.DatetimeIndex(data.prices.index[120::21])

    for splitter in (
        RollingWindowSplitter(lookback_window=90),
        ExpandingWindowSplitter(min_periods=90),
    ):
        for dec_dt, sliced in splitter.split(data, rebal_dates):
            snap = gate.freeze(sliced)
            assert CANARY_DOC_ID not in snap.document_ids
            assert CANARY_SENTINEL_TOKEN not in snap.framed_documents
            # AgentMarketData.slice_time also preserved causal docs
            assert all(
                d.doc_id != CANARY_DOC_ID
                for d in sliced.corpus.documents  # type: ignore[attr-defined]
            )
            assert snap.decision_time_utc >= pd.Timestamp(
                dec_dt
            ).to_pydatetime().replace(tzinfo=dt.UTC)

    # PurgedKFoldSplitter constructs plain MarketData, proving gate stays immune!
    purged = PurgedKFoldSplitter(n_splits=3, embargo_pct=0.05)
    for _train_df, test_df in purged.split(data):
        snap = gate.freeze(test_df)
        assert CANARY_DOC_ID not in snap.document_ids
        assert len(snap.documents) > 0


def test_strict_gate_raises_on_explicit_future_docs_and_ragged_mask() -> None:
    bundle = build_golden_corpus(n_days=60)
    data = bundle.market_data
    prices = data.prices.copy()
    prices.iloc[-1, -1] = np.nan  # Delisted / ragged last bar
    ragged = MarketData(prices=prices, assets=list(prices.columns))

    gate = PiTContextGate(bundle.corpus, strict_causality=True)
    with pytest.raises(LeakageViolationError):
        gate.freeze(ragged, documents=[bundle.canary_document])

    snap = gate.freeze(ragged, strict=False)
    assert snap.active_mask["LAMBDA"] is False
    assert "LAMBDA" not in snap.active_assets
    _, feat_sum = FeatureSummaryBuilder().build(ragged)
    assert feat_sum["LAMBDA"]["active"] is False


def test_three_tier_parametric_leakage_controls() -> None:
    dates = pd.bdate_range("2024-01-02", periods=60)
    # 1. Contamination report: pre-cutoff warns by default, raises when strict=True
    m_old = DeterministicTestModel(knowledge_cutoff=dt.date(2025, 1, 1))
    with pytest.warns(UserWarning):
        rep = ContaminationReport.evaluate(dates, [m_old], strict=False)
    assert rep.mode == TemporalValidityMode.CONTAMINATED_IN_SAMPLE
    assert rep.pre_cutoff_fraction == 1.0
    with pytest.raises(ContaminationError):
        ContaminationReport.evaluate(dates, [m_old], strict=True)

    m_post = DeterministicTestModel(knowledge_cutoff=dt.date(2023, 1, 1))
    rep_clean = ContaminationReport.evaluate(dates, [m_post], strict=True)
    assert rep_clean.is_clean

    # 2. VintageModelRouter routes strictly to cutoff < decision_date
    v2022 = DeterministicTestModel(
        model_id="chronogpt-2022", knowledge_cutoff=dt.date(2022, 12, 31)
    )
    v2023 = DeterministicTestModel(
        model_id="chronogpt-2023", knowledge_cutoff=dt.date(2023, 12, 31)
    )
    router = VintageModelRouter({2022: v2022, 2023: v2023})
    resp_2023 = router.generate_structured(
        '{"assets":["ALPHA"]}',
        CalibratedViewSet,
        metadata={"decision_time": dt.date(2023, 6, 15)},
    )
    assert resp_2023.model_id == "chronogpt-2022"
    with pytest.raises(LeakageViolationError):
        router.resolve_adapter(dt.date(2022, 6, 1))

    # 3. FinCADLogitAdapter exact contrast math
    class _StubLogits:
        def get_label_logprobs(
            self, prompt: str, candidate_labels: list[str], *, system_prompt: str = ""
        ) -> dict[str, float]:
            if "PRIOR" in prompt:
                return {"UP": 2.0, "DOWN": 0.0}
            return {"UP": 1.0, "DOWN": 2.0}

    fincad = FinCADLogitAdapter(_StubLogits(), base_alpha=1.0)
    probs, _ = fincad.score_contrastive(
        context_prompt="CTX: weak earnings",
        prior_prompt="PRIOR: AAPL 2021",
        candidate_labels=["UP", "DOWN"],
    )
    # (1+1)*[1, 2] - 1*[2, 0] = [0, 4] -> DOWN dominates strongly!
    assert probs["DOWN"] > probs["UP"]


def test_replay_cache_sample_index_concurrency_permissions_and_pickle(
    tmp_path: Path,
) -> None:
    db_file = tmp_path / "replay.sqlite"
    cache = ReplayCache(db_file, mode="read_through", store_prompts=False)
    if os.name == "posix":
        mode = stat.S_IMODE(db_file.stat().st_mode)
        assert (mode & 0o077) == 0

    calls = {"n": 0}

    def _handler(
        prompt: str, schema: type[CalibratedViewSet], meta: dict
    ) -> CalibratedViewSet:
        calls["n"] += 1
        idx = int(meta.get("sample_index", 0))
        return CalibratedViewSet(
            views=[AssetView(ticker="ALPHA", expected_return=0.05 + 0.02 * idx)]
        )

    base = DeterministicTestModel(handler=_handler)
    cached_model = ReplayCacheModel(base, cache)

    r0 = cached_model.generate_structured(
        "p", CalibratedViewSet, metadata={"snapshot_hash": "s1", "sample_index": 0}
    )
    r1 = cached_model.generate_structured(
        "p", CalibratedViewSet, metadata={"snapshot_hash": "s1", "sample_index": 1}
    )
    r0_hit = cached_model.generate_structured(
        "p", CalibratedViewSet, metadata={"snapshot_hash": "s1", "sample_index": 0}
    )
    assert calls["n"] == 2
    assert r0_hit.cache_hit is True
    assert r0.output.views[0].expected_return != r1.output.views[0].expected_return

    # Concurrent thread-safety check
    def _worker(i: int) -> float:
        res = cached_model.generate_structured(
            "p",
            CalibratedViewSet,
            metadata={"snapshot_hash": "s1", "sample_index": i % 2},
        )
        return res.output.views[0].expected_return

    with ThreadPoolExecutor(max_workers=4) as pool:
        vals = list(pool.map(_worker, range(12)))
    assert len(vals) == 12

    # Pickle round-trip (process safety) & replay_only mode
    restored: ReplayCacheModel = pickle.loads(pickle.dumps(cached_model))
    restored.cache.mode = "replay_only"
    r_replay = restored.generate_structured(
        "p", CalibratedViewSet, metadata={"snapshot_hash": "s1", "sample_index": 0}
    )
    assert r_replay.cache_hit is True
    jsonl_path = tmp_path / "export.jsonl"
    assert cache.export_jsonl(jsonl_path) >= 2
    cache.close()
    restored.close()


def test_audit_ledger_hash_chain_and_tamper_detection() -> None:
    ledger = AuditLedger()
    ledger.append(
        component="LLMBlackLittermanViews",
        model_id="m1",
        snapshot_hash="h1",
        input_tokens=100,
        output_tokens=40,
        cost_usd=0.001,
    )
    ledger.append(
        component="LLMBlackLittermanViews",
        model_id="m1",
        snapshot_hash="h2",
        fallback_reason=FallbackReason.REFUSAL,
    )
    assert ledger.verify_chain() is True
    assert ledger.fallback_rate() == pytest.approx(0.5)
    assert len(ledger.to_dataframe()) == 2

    # Tamper with record hash -> verify_chain detects it!
    object.__setattr__(ledger._records[0], "input_tokens", 999999)
    assert ledger.verify_chain() is False

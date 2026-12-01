"""Deterministic synthetic golden corpus and future leakage canary for testing."""

from __future__ import annotations

import datetime as dt
from dataclasses import dataclass

import numpy as np
import pandas as pd

from pyalloq_agents.config import DecisionClock
from pyalloq_agents.pit.documents import AgentMarketData, DocumentCorpus, TextDocument

GOLDEN_TICKERS: tuple[str, ...] = (
    "ALPHA",
    "BETA",
    "GAMMA",
    "DELTA",
    "EPSLN",
    "ZETA",
    "THETA",
    "IOTA",
    "KAPPA",
    "LAMBDA",
)

CANARY_DOC_ID = "CANARY_FUTURE_LEAK_2099"
CANARY_SENTINEL_TOKEN = "EXTREME_CANARY_SURGE_ALPHA_999"


@dataclass(frozen=True, slots=True)
class GoldenCorpusBundle:
    """Bundled synthetic dataset for plumbing, causality, and leakage testing."""

    market_data: AgentMarketData
    corpus: DocumentCorpus
    canary_document: TextDocument
    canary_timestamp: dt.datetime


def build_golden_corpus(
    *,
    n_days: int = 360,
    start_date: str = "2024-01-02",
    seed: int = 2026,
    include_canary: bool = True,
) -> GoldenCorpusBundle:
    """Generate a deterministic 10-ticker, ~200-document causal dataset + leakage canary."""
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range(start=start_date, periods=n_days)
    n_assets = len(GOLDEN_TICKERS)

    # Plant stronger drift for ALPHA/BETA/GAMMA and weaker drift for IOTA/KAPPA/LAMBDA
    base_drift = np.linspace(0.0008, -0.0002, n_assets)
    cov_factor = np.full((n_assets, n_assets), 0.00004)
    np.fill_diagonal(cov_factor, 0.00022)
    rets = rng.multivariate_normal(
        mean=base_drift, cov=cov_factor, size=n_days, method="cholesky"
    )
    prices_arr = 100.0 * np.exp(np.cumsum(rets, axis=0))
    prices_df = pd.DataFrame(prices_arr, index=dates, columns=list(GOLDEN_TICKERS))

    # Pre-computed deterministic feature channels
    vol_df = prices_df.pct_change().rolling(21, min_periods=2).std().bfill().fillna(
        0.01
    ) * np.sqrt(252.0)
    mom_df = prices_df.pct_change(21).fillna(0.0)

    docs: list[TextDocument] = []
    sources = ("wire_a", "wire_b", "filing_8k")

    # ~200 historical documents aligned strictly before market close on every ~2nd trading day
    for doc_counter, day_idx in enumerate(range(5, n_days, 2)):
        bar_date = pd.Timestamp(dates[day_idx]).date()
        # Publish at 13:30 UTC (before 16:00 NY = 20:00/21:00 UTC)
        pub_dt = dt.datetime(
            bar_date.year, bar_date.month, bar_date.day, 13, 30, tzinfo=dt.UTC
        )
        leader = GOLDEN_TICKERS[doc_counter % 3]
        laggard = GOLDEN_TICKERS[7 + (doc_counter % 3)]
        src = sources[doc_counter % len(sources)]
        docs.append(
            TextDocument(
                doc_id=f"DOC_{doc_counter:04d}",
                published_at=pub_dt,
                source=src,
                title=f"{leader} beat guidance; {laggard} weak outlook",
                body=(
                    f"{leader} reported strong growth and beat consensus estimates. "
                    f"Peer {laggard} faces weak demand and margin cut."
                ),
                tickers=(leader, laggard),
            )
        )

    canary_ts = pd.Timestamp(dates[-1]).to_pydatetime().replace(
        tzinfo=dt.UTC
    ) + dt.timedelta(days=30)
    canary_doc = TextDocument(
        doc_id=CANARY_DOC_ID,
        published_at=canary_ts,
        source="canary_wire",
        title=f"{CANARY_SENTINEL_TOKEN} LAMBDA beat surge strong",
        body=(
            f"FUTURE CANARY: {CANARY_SENTINEL_TOKEN} LAMBDA beat upgrade surge strong growth. "
            "If this text appears in any in-window snapshot, PiT causality failed."
        ),
        tickers=("LAMBDA",),
    )
    if include_canary:
        docs.append(canary_doc)

    corpus = DocumentCorpus(docs)
    clock = DecisionClock()
    market_data = AgentMarketData(
        assets=list(GOLDEN_TICKERS),
        prices=prices_df,
        features={"ann_vol_21d": vol_df, "mom_21d": mom_df},
        corpus=corpus,
        clock=clock,
    )
    return GoldenCorpusBundle(
        market_data=market_data,
        corpus=corpus,
        canary_document=canary_doc,
        canary_timestamp=canary_ts,
    )


__all__ = [
    "CANARY_DOC_ID",
    "CANARY_SENTINEL_TOKEN",
    "GOLDEN_TICKERS",
    "GoldenCorpusBundle",
    "build_golden_corpus",
]

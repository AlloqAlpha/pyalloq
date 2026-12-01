"""Alpha Vantage NEWS_SENTIMENT PiT document client."""

from __future__ import annotations

import datetime as dt
import os
from collections.abc import Sequence

import requests
from pyalloq_core.documents import TextDocument

from pyalloq_data_connector.documents.base import BaseDocumentClient


class AlphaVantageNewsClient(BaseDocumentClient):
    """Fetch timestamped news from Alpha Vantage's ``NEWS_SENTIMENT`` endpoint."""

    BASE_URL = "https://www.alphavantage.co/query"

    def __init__(
        self,
        api_key: str | None = None,
        *,
        min_ticker_relevance: float = 0.2,
        limit: int = 200,
        rate_limit_seconds: float = 0.5,
        session: requests.Session | None = None,
    ) -> None:
        key = api_key or os.environ.get("ALPHAVANTAGE_API_KEY")
        super().__init__(api_key=key, rate_limit_seconds=rate_limit_seconds)
        self.min_ticker_relevance = float(min_ticker_relevance)
        self.limit = max(1, int(limit))
        self._session = session or requests.Session()

    @staticmethod
    def _parse_av_utc(raw: str) -> dt.datetime:
        cleaned = raw.strip()
        return dt.datetime.strptime(cleaned, "%Y%m%dT%H%M%S").replace(tzinfo=dt.UTC)

    def fetch_raw_documents(
        self,
        tickers: Sequence[str],
        start: dt.datetime,
        end: dt.datetime,
    ) -> Sequence[TextDocument]:
        """Fetch Alpha Vantage news articles stamped to exact UTC publication time."""
        if not self.api_key:
            raise ValueError(
                "AlphaVantageNewsClient requires an api_key (or ALPHAVANTAGE_API_KEY env var)."
            )
        if not tickers:
            return []

        self._throttle()
        resp = self._session.get(
            self.BASE_URL,
            params={
                "function": "NEWS_SENTIMENT",
                "tickers": ",".join(tickers),
                "time_from": start.astimezone(dt.UTC).strftime("%Y%m%dT%H%M"),
                "time_to": end.astimezone(dt.UTC).strftime("%Y%m%dT%H%M"),
                "limit": str(self.limit),
                "apikey": self.api_key,
            },
            timeout=20,
        )
        resp.raise_for_status()
        payload = resp.json()
        feed = payload.get("feed", [])
        if not isinstance(feed, list):
            return []

        docs: list[TextDocument] = []
        requested = {t.strip().upper() for t in tickers}

        for idx, item in enumerate(feed):
            raw_time = item.get("time_published")
            if not raw_time:
                continue
            pub_utc = self._parse_av_utc(str(raw_time))
            title = str(item.get("title", "")).strip()
            summary = str(item.get("summary", "")).strip() or title
            if not title and not summary:
                continue

            matched: list[str] = []
            for ts_entry in item.get("ticker_sentiment", []):
                sym = str(ts_entry.get("ticker", "")).strip().upper()
                rel = float(ts_entry.get("relevance_score", 0.0))
                if sym in requested and rel >= self.min_ticker_relevance:
                    matched.append(sym)
            if not matched:
                continue

            docs.append(
                TextDocument(
                    doc_id=f"AV_{raw_time}_{idx}",
                    published_at=pub_utc,
                    source=f"alphavantage:{item.get('source', 'feed')}",
                    title=title,
                    body=summary,
                    tickers=tuple(matched),
                    metadata={"url": str(item.get("url", ""))},
                )
            )
        return docs


__all__ = ["AlphaVantageNewsClient"]

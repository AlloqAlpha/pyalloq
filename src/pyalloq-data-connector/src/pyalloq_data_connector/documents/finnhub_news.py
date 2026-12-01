"""Finnhub company-news PiT document client."""

from __future__ import annotations

import datetime as dt
import os
from collections.abc import Sequence

import requests
from pyalloq_core.documents import TextDocument

from pyalloq_data_connector.documents.base import BaseDocumentClient


class FinnhubNewsClient(BaseDocumentClient):
    """Fetch timestamped company news from Finnhub's ``/company-news`` endpoint."""

    BASE_URL = "https://finnhub.io/api/v1/company-news"

    def __init__(
        self,
        api_key: str | None = None,
        *,
        rate_limit_seconds: float = 0.5,
        session: requests.Session | None = None,
    ) -> None:
        key = api_key or os.environ.get("FINNHUB_API_KEY")
        super().__init__(api_key=key, rate_limit_seconds=rate_limit_seconds)
        self._session = session or requests.Session()

    def fetch_raw_documents(
        self,
        tickers: Sequence[str],
        start: dt.datetime,
        end: dt.datetime,
    ) -> Sequence[TextDocument]:
        """Fetch Finnhub company news converted to UTC :class:`TextDocument`s."""
        if not self.api_key:
            raise ValueError(
                "FinnhubNewsClient requires an api_key (or FINNHUB_API_KEY env var)."
            )

        docs: list[TextDocument] = []
        from_str = start.astimezone(dt.UTC).strftime("%Y-%m-%d")
        to_str = end.astimezone(dt.UTC).strftime("%Y-%m-%d")

        for ticker in tickers:
            self._throttle()
            resp = self._session.get(
                self.BASE_URL,
                params={
                    "symbol": ticker,
                    "from": from_str,
                    "to": to_str,
                    "token": self.api_key,
                },
                timeout=20,
            )
            resp.raise_for_status()
            items = resp.json()
            if not isinstance(items, list):
                continue

            for idx, item in enumerate(items):
                unix_ts = item.get("datetime")
                if unix_ts is None:
                    continue
                pub_utc = dt.datetime.fromtimestamp(float(unix_ts), tz=dt.UTC)
                headline = str(item.get("headline", "")).strip()
                summary = str(item.get("summary", "")).strip() or headline
                if not headline and not summary:
                    continue
                related = str(item.get("related", ticker))
                rel_tickers = tuple(
                    dict.fromkeys(
                        [
                            ticker,
                            *(
                                t.strip().upper()
                                for t in related.split(",")
                                if t.strip()
                            ),
                        ]
                    )
                )
                ext_id = item.get("id") or f"{int(float(unix_ts))}_{idx}"
                docs.append(
                    TextDocument(
                        doc_id=f"FINNHUB_{ticker}_{ext_id}",
                        published_at=pub_utc,
                        source=f"finnhub:{item.get('source', 'wire')}",
                        title=headline or summary[:120],
                        body=summary,
                        tickers=rel_tickers,
                        metadata={
                            "url": str(item.get("url", "")),
                            "category": str(item.get("category", "")),
                        },
                    )
                )
        return docs


__all__ = ["FinnhubNewsClient"]

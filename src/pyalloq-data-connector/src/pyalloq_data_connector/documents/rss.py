"""Generic stdlib XML parser for RSS 2.0 and Atom financial news feeds."""

from __future__ import annotations

import datetime as dt
import email.utils
import re
import xml.etree.ElementTree as ET
from collections.abc import Mapping, Sequence

import requests
from pyalloq_core.documents import TextDocument

from pyalloq_data_connector.documents.base import (
    BaseDocumentClient,
    normalize_utc_datetime,
)


def _strip_ns(tag: str) -> str:
    return tag.split("}", 1)[-1].lower()


def _parse_rss_datetime(raw: str) -> dt.datetime:
    txt = raw.strip()
    try:
        parsed = email.utils.parsedate_to_datetime(txt)
        if parsed.tzinfo is None:
            return parsed.replace(tzinfo=dt.UTC)
        return parsed.astimezone(dt.UTC)
    except (TypeError, ValueError):
        return normalize_utc_datetime(txt)


class RSSDocumentClient(BaseDocumentClient):
    """Fetch and ticker-tag articles from RSS 2.0 and Atom XML feeds."""

    def __init__(
        self,
        feed_urls: Sequence[str],
        *,
        source_name: str = "rss",
        ticker_aliases: Mapping[str, Sequence[str]] | None = None,
        rate_limit_seconds: float = 0.0,
        session: requests.Session | None = None,
    ) -> None:
        super().__init__(rate_limit_seconds=rate_limit_seconds, strict_timestamps=True)
        self.feed_urls = tuple(u for u in feed_urls if u.strip())
        self.source_name = source_name
        self.ticker_aliases = (
            {k.strip().upper(): tuple(v) for k, v in ticker_aliases.items()}
            if ticker_aliases
            else {}
        )
        self._session = session or requests.Session()

    def _match_tickers(self, text: str, tickers: Sequence[str]) -> tuple[str, ...]:
        matched: list[str] = []
        for t in tickers:
            patterns = [t, *self.ticker_aliases.get(t, ())]
            for pat in patterns:
                if re.search(rf"\b{re.escape(pat)}\b", text, flags=re.IGNORECASE):
                    matched.append(t)
                    break
        return tuple(matched)

    def fetch_raw_documents(
        self,
        tickers: Sequence[str],
        start: dt.datetime,
        end: dt.datetime,
    ) -> Sequence[TextDocument]:
        """Parse RSS 2.0 and Atom entries with explicit UTC timestamps."""
        docs: list[TextDocument] = []
        for feed_idx, url in enumerate(self.feed_urls):
            self._throttle()
            resp = self._session.get(url, timeout=20)
            resp.raise_for_status()
            root = ET.fromstring(resp.text)

            entries: list[tuple[str, str, str, str]] = []
            # RSS 2.0 <item>
            for item in root.iter():
                lname = _strip_ns(item.tag)
                if lname == "item":
                    title = ""
                    desc = ""
                    pub = ""
                    guid = ""
                    for child in item:
                        ctag = _strip_ns(child.tag)
                        val = (child.text or "").strip()
                        if ctag == "title":
                            title = val
                        elif ctag in ("description", "summary", "encoded"):
                            desc = desc or val
                        elif ctag in ("pubdate", "date"):
                            pub = val
                        elif ctag in ("guid", "link"):
                            guid = guid or val
                    entries.append((guid, title, desc or title, pub))
                elif lname == "entry":
                    title = ""
                    summary = ""
                    pub = ""
                    eid = ""
                    for child in item:
                        ctag = _strip_ns(child.tag)
                        val = (child.text or "").strip()
                        if ctag == "title":
                            title = val
                        elif ctag in ("summary", "content"):
                            summary = summary or val
                        elif ctag in ("published", "updated"):
                            pub = pub or val
                        elif ctag == "id":
                            eid = val
                    entries.append((eid, title, summary or title, pub))

            for idx, (eid, title, body, pub_raw) in enumerate(entries):
                if not pub_raw:
                    continue
                pub_utc = _parse_rss_datetime(pub_raw)
                matched = self._match_tickers(f"{title}\n{body}", tickers)
                if tickers and not matched:
                    continue
                docs.append(
                    TextDocument(
                        doc_id=f"RSS_{feed_idx}_{idx}_{abs(hash(eid or title)) % 10**8}",
                        published_at=pub_utc,
                        source=self.source_name,
                        title=title,
                        body=re.sub(r"<[^>]+>", " ", body).strip(),
                        tickers=matched,
                        metadata={"feed_url": url, "entry_id": eid},
                    )
                )
        return docs


__all__ = ["RSSDocumentClient"]

"""Point-in-time SEC EDGAR client supporting both pure-requests and edgartools backends."""

from __future__ import annotations

import datetime as dt
import logging
import re
from collections.abc import Mapping, Sequence
from html.parser import HTMLParser
from typing import Any, Literal

import requests
from pyalloq_core.documents import TextDocument

from pyalloq_data_connector.documents.base import (
    BaseDocumentClient,
    normalize_utc_datetime,
)

logger = logging.getLogger("pyalloq_data_connector")

EDGARBackend = Literal["auto", "requests", "edgartools"]


class _HTMLTextExtractor(HTMLParser):
    """Lightweight stdlib HTML-to-text extractor stripping scripts and styles."""

    def __init__(self) -> None:
        super().__init__()
        self._skip_depth = 0
        self._chunks: list[str] = []

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        if tag.lower() in ("script", "style"):
            self._skip_depth += 1

    def handle_endtag(self, tag: str) -> None:
        if tag.lower() in ("script", "style") and self._skip_depth > 0:
            self._skip_depth -= 1

    def handle_data(self, data: str) -> None:
        if self._skip_depth == 0:
            stripped = data.strip()
            if stripped:
                self._chunks.append(stripped)

    def get_text(self) -> str:
        return re.sub(r"\s+", " ", " ".join(self._chunks)).strip()


def _strip_html(raw_html: str) -> str:
    parser = _HTMLTextExtractor()
    parser.feed(raw_html)
    parser.close()
    return parser.get_text()


class SECEdgarDocumentClient(BaseDocumentClient):
    """Fetch SEC EDGAR filings (8-K/10-K/10-Q) stamped with exact UTC ``acceptanceDateTime``.

    Supports two backends:
      - ``"requests"``: Zero extra dependencies using SEC Submissions JSON API.
      - ``"edgartools"``: Clean Markdown & Item section extraction via optional
        ``edgartools`` package (``pip install 'pyalloq-data-connector[edgar]'``).
      - ``"auto"`` (default): Uses ``edgartools`` when installed, otherwise falls
        back transparently to ``requests``.
    """

    TICKER_MAP_URL = "https://www.sec.gov/files/company_tickers.json"
    SUBMISSIONS_URL_TMPL = "https://data.sec.gov/submissions/CIK{cik}.json"
    ARCHIVES_BASE_URL = "https://www.sec.gov/Archives/edgar/data"

    def __init__(
        self,
        user_agent: str,
        *,
        forms: Sequence[str] = ("8-K", "10-K", "10-Q"),
        backend: EDGARBackend = "auto",
        sections: Sequence[str] = ("Item 1A", "Item 7"),
        max_chars_per_doc: int = 12_000,
        rate_limit_seconds: float = 0.12,
        ticker_to_cik: Mapping[str, str] | None = None,
        session: requests.Session | None = None,
        fetch_body: bool = True,
    ) -> None:
        if not user_agent.strip():
            raise ValueError(
                "SEC EDGAR requires a descriptive User-Agent (e.g. 'OrgName contact@domain.com')."
            )
        super().__init__(rate_limit_seconds=rate_limit_seconds, strict_timestamps=True)
        self.user_agent = user_agent.strip()
        self.forms = tuple(str(f).strip().upper() for f in forms if f.strip())
        if backend not in ("auto", "requests", "edgartools"):
            raise ValueError(
                "backend must be one of 'auto', 'requests', or 'edgartools'."
            )
        self.backend: EDGARBackend = backend
        self.sections = tuple(sections)
        self.max_chars_per_doc = max(256, int(max_chars_per_doc))
        self.fetch_body = bool(fetch_body)
        self._session = session or requests.Session()
        self._cik_cache: dict[str, str] = (
            {k.strip().upper(): str(v).zfill(10) for k, v in ticker_to_cik.items()}
            if ticker_to_cik
            else {}
        )

    def _headers(self) -> dict[str, str]:
        return {"User-Agent": self.user_agent, "Accept-Encoding": "gzip, deflate"}

    def _resolve_backend(self) -> Literal["requests", "edgartools"]:
        if self.backend == "requests":
            return "requests"
        try:
            import edgar  # noqa: F401

            return "edgartools"
        except ImportError as exc:
            if self.backend == "edgartools":
                raise ImportError(
                    "SECEdgarDocumentClient(backend='edgartools') requires `edgartools`. "
                    "Install via `pip install 'pyalloq-data-connector[edgar]'`."
                ) from exc
            return "requests"

    def _resolve_cik(self, ticker: str) -> str | None:
        up = ticker.strip().upper()
        if up in self._cik_cache:
            return self._cik_cache[up]
        self._throttle()
        resp = self._session.get(
            self.TICKER_MAP_URL, headers=self._headers(), timeout=20
        )
        resp.raise_for_status()
        payload = resp.json()
        for item in payload.values():
            sym = str(item.get("ticker", "")).strip().upper()
            cik_int = item.get("cik_str")
            if sym and cik_int is not None:
                self._cik_cache[sym] = str(int(cik_int)).zfill(10)
        return self._cik_cache.get(up)

    def _fetch_requests_backend(
        self, tickers: Sequence[str], start: dt.datetime, end: dt.datetime
    ) -> list[TextDocument]:
        docs: list[TextDocument] = []
        allowed_forms = set(self.forms)

        for ticker in tickers:
            cik = self._resolve_cik(ticker)
            if not cik:
                continue
            self._throttle()
            url = self.SUBMISSIONS_URL_TMPL.format(cik=cik)
            resp = self._session.get(url, headers=self._headers(), timeout=20)
            resp.raise_for_status()
            data = resp.json()
            recent = data.get("filings", {}).get("recent", {})
            forms_col = recent.get("form", [])
            acc_nums = recent.get("accessionNumber", [])
            acc_dts = recent.get("acceptanceDateTime", [])
            prim_docs = recent.get("primaryDocument", [])
            items_col = recent.get("items", [])

            for idx, form_raw in enumerate(forms_col):
                form = str(form_raw).strip().upper()
                if allowed_forms and form not in allowed_forms:
                    continue
                if idx >= len(acc_dts) or not acc_dts[idx]:
                    continue
                pub_utc = normalize_utc_datetime(str(acc_dts[idx]))
                if pub_utc < start or pub_utc > end:
                    continue

                acc_num = str(acc_nums[idx]) if idx < len(acc_nums) else f"{cik}_{idx}"
                prim_doc = str(prim_docs[idx]) if idx < len(prim_docs) else ""
                items_str = (
                    ",".join(str(x) for x in items_col[idx])
                    if idx < len(items_col) and items_col[idx]
                    else ""
                )

                body = f"SEC {form} filing {acc_num} (items={items_str})."
                doc_url = ""
                if self.fetch_body and prim_doc:
                    acc_nodash = acc_num.replace("-", "")
                    doc_url = (
                        f"{self.ARCHIVES_BASE_URL}/{int(cik)}/{acc_nodash}/{prim_doc}"
                    )
                    try:
                        self._throttle()
                        doc_resp = self._session.get(
                            doc_url, headers=self._headers(), timeout=20
                        )
                        if doc_resp.status_code == 200 and doc_resp.text:
                            cleaned = _strip_html(doc_resp.text)
                            if cleaned:
                                body = cleaned[: self.max_chars_per_doc]
                    except requests.RequestException:
                        pass

                docs.append(
                    TextDocument(
                        doc_id=f"EDGAR_{ticker}_{acc_num}",
                        published_at=pub_utc,
                        source="sec_edgar",
                        title=f"{ticker} SEC {form} ({acc_num})",
                        body=body[: self.max_chars_per_doc],
                        tickers=(ticker,),
                        metadata={
                            "form": form,
                            "cik": cik,
                            "accession_number": acc_num,
                            "acceptance_datetime": pub_utc.isoformat(),
                            "items": items_str,
                            "url": doc_url,
                            "backend": "requests",
                        },
                    )
                )
        return docs

    def _extract_edgartools_body(self, filing: Any) -> str:
        parts: list[str] = []
        handled = (
            KeyError,
            IndexError,
            TypeError,
            AttributeError,
            ValueError,
            RuntimeError,
        )
        try:
            obj = filing.obj()
        except handled as exc:
            logger.debug("edgartools filing.obj() unavailable: %s", exc)
            obj = None
        if obj is not None:
            for sec in self.sections:
                try:
                    val = obj[sec] if hasattr(obj, "__getitem__") else None
                except handled:
                    val = None
                if val:
                    parts.append(f"## {sec}\n{val!s}")
        if not parts and hasattr(filing, "markdown"):
            try:
                md = filing.markdown()
                if md:
                    parts.append(str(md))
            except handled as exc:
                logger.debug("edgartools filing.markdown() failed: %s", exc)
        if not parts and hasattr(filing, "text"):
            try:
                txt = filing.text()
                if txt:
                    parts.append(str(txt))
            except handled as exc:
                logger.debug("edgartools filing.text() failed: %s", exc)
        combined = "\n\n".join(parts).strip()
        return combined[: self.max_chars_per_doc]

    def _fetch_edgartools_backend(
        self, tickers: Sequence[str], start: dt.datetime, end: dt.datetime
    ) -> list[TextDocument]:
        import edgar

        edgar.set_identity(self.user_agent)
        docs: list[TextDocument] = []

        for ticker in tickers:
            company = edgar.Company(ticker)
            filings = company.get_filings(
                form=list(self.forms) if len(self.forms) > 1 else self.forms[0]
            )
            for filing in filings:
                raw_acc = getattr(filing, "acceptance_datetime", None) or getattr(
                    filing, "filing_date", None
                )
                if raw_acc is None:
                    continue
                pub_utc = normalize_utc_datetime(raw_acc)
                if pub_utc < start or pub_utc > end:
                    continue
                form = str(getattr(filing, "form", "FILING")).upper()
                acc_num = str(
                    getattr(filing, "accession_no", None)
                    or getattr(
                        filing, "accession_number", f"{ticker}_{pub_utc.isoformat()}"
                    )
                )
                body = (
                    self._extract_edgartools_body(filing)
                    if self.fetch_body
                    else f"SEC {form} filing {acc_num}"
                )
                if not body:
                    body = f"SEC {form} filing {acc_num}"
                docs.append(
                    TextDocument(
                        doc_id=f"EDGAR_{ticker}_{acc_num}",
                        published_at=pub_utc,
                        source="sec_edgar",
                        title=f"{ticker} SEC {form} ({acc_num})",
                        body=body,
                        tickers=(ticker,),
                        metadata={
                            "form": form,
                            "accession_number": acc_num,
                            "acceptance_datetime": pub_utc.isoformat(),
                            "backend": "edgartools",
                        },
                    )
                )
        return docs

    def fetch_raw_documents(
        self,
        tickers: Sequence[str],
        start: dt.datetime,
        end: dt.datetime,
    ) -> Sequence[TextDocument]:
        """Fetch SEC filings using the active EDGAR backend."""
        resolved = self._resolve_backend()
        if resolved == "edgartools":
            return self._fetch_edgartools_backend(tickers, start, end)
        return self._fetch_requests_backend(tickers, start, end)


__all__ = ["EDGARBackend", "SECEdgarDocumentClient"]

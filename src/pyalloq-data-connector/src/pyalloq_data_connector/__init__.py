"""Vendor-agnostic market data and point-in-time document adapters for PyAlloq."""

from pyalloq_data_connector.alpha_vantage import AlphaVantageClient
from pyalloq_data_connector.base import BaseDataClient
from pyalloq_data_connector.documents import (
    AlphaVantageNewsClient,
    BaseDocumentClient,
    CompositeDocumentClient,
    DocumentCorpusStore,
    EDGARBackend,
    FinnhubNewsClient,
    LocalDocumentClient,
    RSSDocumentClient,
    SECEdgarDocumentClient,
    load_corpus_csv,
    load_corpus_jsonl,
    load_corpus_parquet,
    normalize_utc_datetime,
    save_corpus_csv,
    save_corpus_jsonl,
    save_corpus_parquet,
)
from pyalloq_data_connector.eod import EODClient
from pyalloq_data_connector.finnhub import FinnhubClient
from pyalloq_data_connector.yahoo_finance import YahooFinanceClient

__all__ = [
    "AlphaVantageClient",
    "AlphaVantageNewsClient",
    "BaseDataClient",
    "BaseDocumentClient",
    "CompositeDocumentClient",
    "DocumentCorpusStore",
    "EDGARBackend",
    "EODClient",
    "FinnhubClient",
    "FinnhubNewsClient",
    "LocalDocumentClient",
    "RSSDocumentClient",
    "SECEdgarDocumentClient",
    "YahooFinanceClient",
    "load_corpus_csv",
    "load_corpus_jsonl",
    "load_corpus_parquet",
    "normalize_utc_datetime",
    "save_corpus_csv",
    "save_corpus_jsonl",
    "save_corpus_parquet",
]

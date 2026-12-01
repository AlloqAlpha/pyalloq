"""Point-in-time document ingestion clients for pyalloq-data-connector."""

from pyalloq_data_connector.documents.alpha_vantage_news import AlphaVantageNewsClient
from pyalloq_data_connector.documents.base import (
    BaseDocumentClient,
    normalize_utc_datetime,
)
from pyalloq_data_connector.documents.composite import CompositeDocumentClient
from pyalloq_data_connector.documents.finnhub_news import FinnhubNewsClient
from pyalloq_data_connector.documents.local import (
    DocumentCorpusStore,
    LocalDocumentClient,
    load_corpus_csv,
    load_corpus_jsonl,
    load_corpus_parquet,
    save_corpus_csv,
    save_corpus_jsonl,
    save_corpus_parquet,
)
from pyalloq_data_connector.documents.rss import RSSDocumentClient
from pyalloq_data_connector.documents.sec_edgar import (
    EDGARBackend,
    SECEdgarDocumentClient,
)

__all__ = [
    "AlphaVantageNewsClient",
    "BaseDocumentClient",
    "CompositeDocumentClient",
    "DocumentCorpusStore",
    "EDGARBackend",
    "FinnhubNewsClient",
    "LocalDocumentClient",
    "RSSDocumentClient",
    "SECEdgarDocumentClient",
    "load_corpus_csv",
    "load_corpus_jsonl",
    "load_corpus_parquet",
    "normalize_utc_datetime",
    "save_corpus_csv",
    "save_corpus_jsonl",
    "save_corpus_parquet",
]

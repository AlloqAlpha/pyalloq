"""Thread-safe, process-picklable SQLite WAL replay cache (snapshot & doc level)."""

from __future__ import annotations

import datetime as dt
import hashlib
import json
import os
import sqlite3
import threading
from pathlib import Path
from typing import Any, Literal, Self, TypeVar

from pydantic import BaseModel

from pyalloq_agents.errors import FallbackReason, ProviderError
from pyalloq_agents.models.base import (
    BaseModelAdapter,
    ModelResponse,
    TokenUsage,
)
from pyalloq_agents.schemas.lint import schema_hash

T = TypeVar("T", bound=BaseModel)

CacheMode = Literal["read_through", "record", "replay_only"]

_SCHEMA_VERSION = 1


class ReplayCache:
    """Content-addressed SQLite WAL cache for deterministic agent replay.

    Supports both:
      1. **Snapshot-level caching** keyed by ``(snapshot_hash, prompt_hash,
         prompt_version, model_id, temperature, seed, sample_index, role, schema_hash)``.
      2. **Document-level extraction caching** keyed by ``(doc_hash, task,
         model_id, prompt_version)`` so historical news graphs and regime
         evidence are never re-extracted redundantly across rebalances.
    """

    def __init__(
        self,
        db_path: str | Path = ":memory:",
        *,
        mode: CacheMode = "read_through",
        store_prompts: bool = False,
    ) -> None:
        self.db_path = str(db_path)
        self.mode: CacheMode = mode
        self.store_prompts = bool(store_prompts)
        self._lock = threading.RLock()
        self._connections: dict[int, sqlite3.Connection] = {}
        # Initialize schema eagerly on the creating thread
        self._get_conn()

    def _get_conn(self) -> sqlite3.Connection:
        tid = threading.get_ident()
        with self._lock:
            conn = self._connections.get(tid)
            if conn is not None:
                return conn
            is_memory = self.db_path == ":memory:"
            is_new_file = (not is_memory) and (not Path(self.db_path).exists())
            if not is_memory:
                Path(self.db_path).parent.mkdir(parents=True, exist_ok=True)
            conn = sqlite3.connect(self.db_path, timeout=30.0, check_same_thread=False)
            conn.execute("PRAGMA busy_timeout = 5000")
            if not is_memory:
                conn.execute("PRAGMA journal_mode = WAL")
                if is_new_file and os.name == "posix":
                    try:
                        os.chmod(self.db_path, 0o600)
                    except OSError:
                        pass
            self._migrate(conn)
            self._connections[tid] = conn
            return conn

    @staticmethod
    def _migrate(conn: sqlite3.Connection) -> None:
        cur = conn.execute("PRAGMA user_version")
        version = int(cur.fetchone()[0])
        if version < 1:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS cache_entries (
                    cache_key TEXT PRIMARY KEY,
                    snapshot_hash TEXT NOT NULL,
                    prompt_hash TEXT NOT NULL,
                    prompt_version TEXT NOT NULL,
                    model_id TEXT NOT NULL,
                    temperature REAL NOT NULL,
                    seed INTEGER,
                    sample_index INTEGER NOT NULL,
                    role TEXT NOT NULL,
                    schema_hash TEXT NOT NULL,
                    output_json TEXT NOT NULL,
                    input_tokens INTEGER NOT NULL,
                    output_tokens INTEGER NOT NULL,
                    provider TEXT NOT NULL,
                    model_family TEXT NOT NULL,
                    prompt_text TEXT,
                    created_at_utc TEXT NOT NULL
                )
                """
            )
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS doc_extractions (
                    doc_key TEXT PRIMARY KEY,
                    doc_hash TEXT NOT NULL,
                    task TEXT NOT NULL,
                    model_id TEXT NOT NULL,
                    prompt_version TEXT NOT NULL,
                    output_json TEXT NOT NULL,
                    input_tokens INTEGER NOT NULL,
                    output_tokens INTEGER NOT NULL,
                    created_at_utc TEXT NOT NULL
                )
                """
            )
            conn.execute(f"PRAGMA user_version = {_SCHEMA_VERSION}")
            conn.commit()

    @staticmethod
    def build_snapshot_key(
        *,
        snapshot_hash: str,
        prompt_hash: str,
        prompt_version: str,
        model_id: str,
        temperature: float,
        seed: int | None,
        sample_index: int,
        role: str,
        model_schema_hash: str,
    ) -> str:
        """Compute deterministic content-addressed key for snapshot calls."""
        payload = json.dumps(
            {
                "snapshot_hash": snapshot_hash,
                "prompt_hash": prompt_hash,
                "prompt_version": prompt_version,
                "model_id": model_id,
                "temperature": round(float(temperature), 6),
                "seed": seed,
                "sample_index": int(sample_index),
                "role": role,
                "schema_hash": model_schema_hash,
            },
            sort_keys=True,
            separators=(",", ":"),
        )
        return hashlib.sha256(payload.encode("utf-8")).hexdigest()

    @staticmethod
    def build_document_key(
        *,
        doc_hash: str,
        task: str,
        model_id: str,
        prompt_version: str,
    ) -> str:
        """Compute deterministic content-addressed key for document-level extractions."""
        payload = f"{doc_hash}|{task}|{model_id}|{prompt_version}"
        return hashlib.sha256(payload.encode("utf-8")).hexdigest()

    def get_snapshot_entry(
        self, cache_key: str, output_schema: type[T]
    ) -> ModelResponse[T] | None:
        """Look up a cached snapshot response; return ``None`` on miss."""
        if self.mode == "record":
            return None
        with self._lock:
            conn = self._get_conn()
            row = conn.execute(
                """
                SELECT output_json, input_tokens, output_tokens, model_id, provider, model_family
                FROM cache_entries WHERE cache_key = ?
                """,
                (cache_key,),
            ).fetchone()
        if row is None:
            return None
        output_json, in_tok, out_tok, model_id, provider, family = row
        parsed = output_schema.model_validate_json(output_json)
        return ModelResponse(
            output=parsed,
            model_id=str(model_id),
            provider=str(provider),
            model_family=str(family),
            usage=TokenUsage(input_tokens=int(in_tok), output_tokens=int(out_tok)),
            cache_hit=True,
            raw_text=str(output_json),
        )

    def put_snapshot_entry(
        self,
        *,
        cache_key: str,
        snapshot_hash: str,
        prompt_hash: str,
        prompt_version: str,
        model_id: str,
        temperature: float,
        seed: int | None,
        sample_index: int,
        role: str,
        model_schema_hash: str,
        response: ModelResponse[Any],
        prompt_text: str | None = None,
    ) -> None:
        """Persist a snapshot response atomically (``INSERT OR IGNORE``)."""
        with self._lock:
            conn = self._get_conn()
            conn.execute(
                """
                INSERT OR IGNORE INTO cache_entries (
                    cache_key, snapshot_hash, prompt_hash, prompt_version, model_id,
                    temperature, seed, sample_index, role, schema_hash,
                    output_json, input_tokens, output_tokens, provider, model_family,
                    prompt_text, created_at_utc
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    cache_key,
                    snapshot_hash,
                    prompt_hash,
                    prompt_version,
                    model_id,
                    float(temperature),
                    seed,
                    int(sample_index),
                    role,
                    model_schema_hash,
                    response.output.model_dump_json(),
                    int(response.usage.input_tokens),
                    int(response.usage.output_tokens),
                    response.provider,
                    response.model_family,
                    prompt_text if self.store_prompts else None,
                    dt.datetime.now(dt.UTC).isoformat(),
                ),
            )
            conn.commit()

    def get_document_extraction(self, doc_key: str, output_schema: type[T]) -> T | None:
        """Look up a cached document-level extraction."""
        if self.mode == "record":
            return None
        with self._lock:
            conn = self._get_conn()
            row = conn.execute(
                "SELECT output_json FROM doc_extractions WHERE doc_key = ?",
                (doc_key,),
            ).fetchone()
        if row is None:
            return None
        return output_schema.model_validate_json(row[0])

    def put_document_extraction(
        self,
        *,
        doc_key: str,
        doc_hash: str,
        task: str,
        model_id: str,
        prompt_version: str,
        output: BaseModel,
        usage: TokenUsage | None = None,
    ) -> None:
        """Persist a document-level extraction atomically."""
        u = usage or TokenUsage()
        with self._lock:
            conn = self._get_conn()
            conn.execute(
                """
                INSERT OR IGNORE INTO doc_extractions (
                    doc_key, doc_hash, task, model_id, prompt_version,
                    output_json, input_tokens, output_tokens, created_at_utc
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    doc_key,
                    doc_hash,
                    task,
                    model_id,
                    prompt_version,
                    output.model_dump_json(),
                    int(u.input_tokens),
                    int(u.output_tokens),
                    dt.datetime.now(dt.UTC).isoformat(),
                ),
            )
            conn.commit()

    def export_jsonl(self, path: str | Path) -> int:
        """Export all cached snapshot entries to JSONL and return row count."""
        out_path = Path(path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        with self._lock:
            conn = self._get_conn()
            rows = conn.execute(
                """
                SELECT cache_key, snapshot_hash, prompt_hash, prompt_version, model_id,
                       temperature, seed, sample_index, role, schema_hash, output_json,
                       input_tokens, output_tokens, provider, model_family, created_at_utc
                FROM cache_entries
                """
            ).fetchall()
        with out_path.open("w", encoding="utf-8") as fh:
            for r in rows:
                obj = {
                    "cache_key": r[0],
                    "snapshot_hash": r[1],
                    "prompt_hash": r[2],
                    "prompt_version": r[3],
                    "model_id": r[4],
                    "temperature": r[5],
                    "seed": r[6],
                    "sample_index": r[7],
                    "role": r[8],
                    "schema_hash": r[9],
                    "output_json": r[10],
                    "input_tokens": r[11],
                    "output_tokens": r[12],
                    "provider": r[13],
                    "model_family": r[14],
                    "created_at_utc": r[15],
                }
                fh.write(json.dumps(obj) + "\n")
        return len(rows)

    def close(self) -> None:
        """Close all open SQLite connections cleanly."""
        with self._lock:
            for conn in self._connections.values():
                conn.close()
            self._connections.clear()

    def __enter__(self) -> Self:
        return self

    def __exit__(self, *args: object) -> None:
        self.close()

    def __getstate__(self) -> dict[str, Any]:
        return {
            "db_path": self.db_path,
            "mode": self.mode,
            "store_prompts": self.store_prompts,
        }

    def __setstate__(self, state: dict[str, Any]) -> None:
        self.db_path = state["db_path"]
        self.mode = state["mode"]
        self.store_prompts = state["store_prompts"]
        self._lock = threading.RLock()
        self._connections = {}


class ReplayCacheModel(BaseModelAdapter):
    """Model adapter decorator wrapping any :class:`BaseModelAdapter` with :class:`ReplayCache`."""

    def __init__(
        self,
        adapter: BaseModelAdapter,
        cache: ReplayCache,
    ) -> None:
        self.adapter = adapter
        self.cache = cache
        super().__init__(
            provider=adapter.provider,
            model_id=adapter.model_id,
            model_family=adapter.model_family,
            knowledge_cutoff=adapter.knowledge_cutoff,
            reasoning_effort=adapter.reasoning_effort,
            capabilities=adapter.capabilities,
        )

    def _compute_key(
        self,
        *,
        prompt: str,
        output_schema: type[BaseModel],
        system_prompt: str,
        temperature: float,
        seed: int | None,
        metadata: dict[str, Any] | None,
    ) -> tuple[str, str, str, str, int, str, str]:
        meta = metadata or {}
        snap_hash = str(meta.get("snapshot_hash", "no_snapshot"))
        prompt_ver = str(meta.get("prompt_version", "1.0"))
        sample_idx = int(meta.get("sample_index", 0))
        role = str(meta.get("role", "default"))
        p_hash = hashlib.sha256(f"{system_prompt}\n{prompt}".encode()).hexdigest()
        s_hash = schema_hash(output_schema)
        key = ReplayCache.build_snapshot_key(
            snapshot_hash=snap_hash,
            prompt_hash=p_hash,
            prompt_version=prompt_ver,
            model_id=self.model_id,
            temperature=temperature,
            seed=seed,
            sample_index=sample_idx,
            role=role,
            model_schema_hash=s_hash,
        )
        return key, snap_hash, p_hash, prompt_ver, sample_idx, role, s_hash

    def generate_structured(
        self,
        prompt: str,
        output_schema: type[T],
        *,
        system_prompt: str = "",
        temperature: float = 0.0,
        seed: int | None = None,
        max_tokens: int | None = None,
        metadata: dict[str, Any] | None = None,
    ) -> ModelResponse[T]:
        key, snap_hash, p_hash, prompt_ver, sample_idx, role, s_hash = (
            self._compute_key(
                prompt=prompt,
                output_schema=output_schema,
                system_prompt=system_prompt,
                temperature=temperature,
                seed=seed,
                metadata=metadata,
            )
        )
        cached = self.cache.get_snapshot_entry(key, output_schema)
        if cached is not None:
            return cached
        if self.cache.mode == "replay_only":
            raise ProviderError(
                f"ReplayCacheModel miss in replay_only mode (key={key[:12]}).",
                reason=FallbackReason.CACHE_MISS_REPLAY_ONLY,
                component="replay_cache",
                retryable=False,
            )
        resp = self.adapter.generate_structured(
            prompt,
            output_schema,
            system_prompt=system_prompt,
            temperature=temperature,
            seed=seed,
            max_tokens=max_tokens,
            metadata=metadata,
        )
        self.cache.put_snapshot_entry(
            cache_key=key,
            snapshot_hash=snap_hash,
            prompt_hash=p_hash,
            prompt_version=prompt_ver,
            model_id=self.model_id,
            temperature=temperature,
            seed=seed,
            sample_index=sample_idx,
            role=role,
            model_schema_hash=s_hash,
            response=resp,
            prompt_text=prompt,
        )
        return resp

    async def agenerate_structured(
        self,
        prompt: str,
        output_schema: type[T],
        *,
        system_prompt: str = "",
        temperature: float = 0.0,
        seed: int | None = None,
        max_tokens: int | None = None,
        metadata: dict[str, Any] | None = None,
    ) -> ModelResponse[T]:
        key, snap_hash, p_hash, prompt_ver, sample_idx, role, s_hash = (
            self._compute_key(
                prompt=prompt,
                output_schema=output_schema,
                system_prompt=system_prompt,
                temperature=temperature,
                seed=seed,
                metadata=metadata,
            )
        )
        cached = self.cache.get_snapshot_entry(key, output_schema)
        if cached is not None:
            return cached
        if self.cache.mode == "replay_only":
            raise ProviderError(
                f"ReplayCacheModel miss in replay_only mode (key={key[:12]}).",
                reason=FallbackReason.CACHE_MISS_REPLAY_ONLY,
                component="replay_cache",
                retryable=False,
            )
        resp = await self.adapter.agenerate_structured(
            prompt,
            output_schema,
            system_prompt=system_prompt,
            temperature=temperature,
            seed=seed,
            max_tokens=max_tokens,
            metadata=metadata,
        )
        self.cache.put_snapshot_entry(
            cache_key=key,
            snapshot_hash=snap_hash,
            prompt_hash=p_hash,
            prompt_version=prompt_ver,
            model_id=self.model_id,
            temperature=temperature,
            seed=seed,
            sample_index=sample_idx,
            role=role,
            model_schema_hash=s_hash,
            response=resp,
            prompt_text=prompt,
        )
        return resp

    def close(self) -> None:
        self.adapter.close()
        self.cache.close()

    async def aclose(self) -> None:
        await self.adapter.aclose()
        self.cache.close()

    def __getstate__(self) -> dict[str, Any]:
        return {"adapter": self.adapter, "cache": self.cache}

    def __setstate__(self, state: dict[str, Any]) -> None:
        self.adapter = state["adapter"]
        self.cache = state["cache"]
        super().__init__(
            provider=self.adapter.provider,
            model_id=self.adapter.model_id,
            model_family=self.adapter.model_family,
            knowledge_cutoff=self.adapter.knowledge_cutoff,
            reasoning_effort=self.adapter.reasoning_effort,
            capabilities=self.adapter.capabilities,
        )


__all__ = ["CacheMode", "ReplayCache", "ReplayCacheModel"]

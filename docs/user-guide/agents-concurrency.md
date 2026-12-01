# Concurrency, Async Bridging & Replay Cache

Quantitative backtests mix synchronous `WalkForwardEngine` loops, Jupyter event loops, concurrent async multi-agent committees, and multiprocess `ParallelMonteCarloEngine` workers.

## Bounded Async Fan-Out & Sync Bridging

Committees (`BoundedDebateGraph`, `HeterogeneousSensibleScreener`) and multi-sample estimators (`LLMBlackLittermanViews`, `NewsGraphCovarianceEstimator`) coordinate concurrent LLM calls using bounded semaphores (`gather_bounded(..., max_concurrency=ctx.max_concurrency)`).

- **Synchronous scripts**: Synchronous entry points (`generate`, `generate_weights`, `score_and_weight`) execute cleanly without requiring callers to manage an event loop.
- **Active event loops (Jupyter / `asyncio`)**: If an underlying adapter only exposes async execution and is invoked synchronously inside an already running event loop, `_runtime.run_coro_sync` raises `ProviderError(..., reason=FallbackReason.UNSUPPORTED_EVENT_LOOP)` explicitly (closing unawaited coroutines cleanly to avoid interpreter warnings) rather than silently nest-patching loops. Call `agenerate`, `abuild_views`, `aextract_adjacency`, `atranslate`, or `agenerate_weights` directly inside async applications and notebooks.

## Deterministic `ReplayCache` (SQLite WAL)

`ReplayCache` persists structured responses and document extractions keyed by:

- `snapshot_hash` / `doc_hash`
- `model_id`
- `prompt_template.sha256` + version
- `schema_hash`
- **`sample_index`** (preserving distinct Monte Carlo multi-sample draws for \(\Omega\) variance calibration!)

Modes supported by `ReplayCache`:

| Mode | Behavior on Hit | Behavior on Miss | Recommended Use |
|------|----------------|------------------|-----------------|
| `"read_through"` | Returns cached Pydantic model (0 API tokens spent) | Calls upstream `BaseModelAdapter`, writes SQLite atomically | Iterative research & cache warming |
| `"replay_only"` | Returns cached Pydantic model | Raises `CacheMissError` (`CACHE_MISS_REPLAY_ONLY`) | Deterministic CI, zero-network Monte Carlo replay |
| `"bypass"` | Calls upstream directly | Calls upstream directly | Live sensitivity checks |

### Multiprocess Pickling (`ParallelMonteCarloEngine`)

`ReplayCache` and `AgentRunContext` are explicitly pickle-safe for Python `ProcessPoolExecutor` workers:

- `__getstate__` serializes only the SQLite database file path (`db_path`), cache `mode`, and configuration—never open `sqlite3.Connection` handles, `threading.RLock` instances, or API keys (`SecretStr` secrets are stripped cleanly).
- Worker processes lazily reopen SQLite connections configured with `WAL` journal mode and `busy_timeout`, enabling safe concurrent read/write access across CPU cores.

!!! tip "In-Memory Cache Limitation"
    `:memory:` SQLite databases cannot be shared across OS child processes in `ParallelMonteCarloEngine`. Always pass an on-disk `.sqlite` path when warming caches before parallel Monte Carlo runs.

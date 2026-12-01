# Leakage Controls & Methodological Limitations

Agentic portfolio backtests face two distinct forms of look-ahead contamination:

1. **Data-window leakage**: Unfiltered news, filings, or intraday timestamps bleeding past the portfolio decision cutoff.
2. **Parametric pretraining leakage**: Frontier foundation models having memorized post-cutoff corporate events, earnings surprises, and bankruptcies in their weights.

`pyalloq-agents` addresses both explicitly and documents where fundamental limitations remain.

## Strict Point-in-Time Causality (`PiTContextGate`)

- **`DecisionClock`**: Normalizes timestamps to UTC. Midnight/date-only bars resolve to exchange market close (`16:00 America/New_York` by default), while intraday timestamps preserve their exact bar time. A `TextDocument` is visible at `decision_ts` if and only if:

$$
t_{\text{pub, UTC}} + \text{availability\_lag} \le t_{\text{decision, UTC}}
$$

- **Immune to upstream `MarketData` rebuilds**: Because components such as `PurgedKFoldSplitter` reconstruct plain `MarketData` objects without custom subclasses, pass `AgentRunContext(gate=PiTContextGate(corpus))` directly into agents rather than relying solely on `AgentMarketData`. Explicit gate corpora (including empty `NoNewsCorpus.build()` controls) take precedence cleanly.
- **Canary & Prompt-Injection Defense**: `PiTContextGate` isolates untrusted document payloads inside structural `<untrusted_document>` JSON tags via `PromptInjectionSanitizer` and tracks independent sources per catalyst via `CatalystCorroborator`.

## Why `EntityMasker` Is Intentionally Omitted

!!! danger "Why Entity Anonymization Is Excluded"
    Empirical evidence (FinCAD, EMNLP 2026) demonstrates that prompt-level ticker anonymization (`Company_A`, date masking) **degrades predictive performance without curing look-ahead memorization**—reducing look-ahead advantage from `+0.779` to `+0.547`/`+0.482` while stripping genuine cross-sectional economic context (supply chains, sector structure, peer correlations). Instead of flawed string masking, `pyalloq-agents` implements **Three-Tier Parametric Leakage Control**.

## Three-Tier Parametric Leakage Control

Managed via `pyalloq_agents.pit.temporal`:

1. **Tier 1 (`ContaminationReport`)**: Compares model `knowledge_cutoff` against backtest `[start_date, end_date]` under `TemporalValidityMode` (`"strict_post_cutoff"`, `"warn_if_contaminated"`, `"allow_historical_with_audit"`). Logs `contaminated=True` in `AgentAuditRecord` and raises `ContaminationError` under `strict=True` when in-sample leakage is disallowed.
2. **Tier 2 (`VintageModelRouter`)**: Routes historical walk-forward windows cleanly across vintage models whose verified `knowledge_cutoff` predates each rebalance window start date.
3. **Tier 3 (`FinCADLogitAdapter`)**: Supports token-level log-probability extraction via the `LogitProvider` protocol to measure and penalize parametric memorization differentials across candidate vintages when logprobs are available from supporting servers.

## Operational Limitations & Trade-Offs

- **Micro-Alpha vs. Latency & Inference Cost (`CBS` & `TradeLens`)**: Multi-round multi-agent debates typically have inference/orchestration costs that are uneconomic on small AUM or sub-daily turnover unless alpha exceeds transaction half-spread costs. `run_agent_backtest` emits cadence warnings below daily-weekly scales, `CBSThresholdEvaluator` tests coordination viability against spread width, and `TradeLensCostAccountant` decomposes gross return into systemic (`p_sys`), asset (`p_asset`), and timing (`p_timing`) minus dollar-scaled LLM drag across AUM tiers.
- **Single-Trial Backtest Inflation**: Testing `n_samples` stochastic draws plus ablations inflates apparent Sharpe (`BacktestTracker` deflation). `AgentBenchmarkSuite` passes `track_trial=False` to `WalkForwardEngine` for multi-sample variance draws, controls (`NoNewsCorpus`, `ShuffledNewsCorpus`, `LeaveOneOutAblator`), and Monte Carlo nulls—incrementing `BacktestTracker` **at most once** per candidate strategy.
- **Deferred Scope (Phase 4)**: Autonomous agent code evolution (`AlphaAgent` / `LLM-AutoFactor` AST synthesis and sandboxed evaluation loops) is outside `pyalloq-agents` `< 0.3.0` and explicitly deferred.

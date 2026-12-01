# Agentic Portfolio Optimization (`pyalloq-agents`)

`pyalloq-agents` extends PyAlloq with **Bring-Your-Own-Model (BYOM)** qualitative reasoning that plugs directly into `pyalloq-core`'s deterministic optimization and backtesting contracts without asking an LLM to emit final portfolio weights directly.

!!! warning "Experimental API (`< 0.3.0`)"
    Importing `pyalloq_agents` emits an `ExperimentalWarning` (`UserWarning`) while pre-0.3.0 APIs stabilize. Set `PYALLOQ_AGENTS_SILENCE_EXPERIMENTAL=1` in your environment to silence it.

## Architectural Separation of Concerns

LLMs translate unstructured point-in-time market context (news, 8-K/10-K filings, regime memos, supply-chain links) into **calibrated inputs** consumed by convex solvers, entropy poolers, covariance estimators, meta-strategies, and safety layers:

```mermaid
flowchart LR
    DOC["TextDocument / DocumentCorpus"] --> GATE["PiTContextGate\n(DecisionClock + Sanitizer)"]
    MKT["MarketData / AgentMarketData"] --> GATE
    GATE -->|"FrozenSnapshot\n(hash-verified)"| TRAN["Translators\n(LLMBlackLittermanViews,\nNewsGraphCovarianceEstimator,\nOrdinalEntropyRankingViews)"]
    GATE -->|"FrozenSnapshot"| COMM["Committees\n(HeterogeneousSensibleScreener,\nBoundedDebateGraph)"]
    GATE -->|"FrozenSnapshot"| ROUT["Routers & Safety\n(BayesianLLMRegimeDetector,\nContestWeightingMetaStrategy,\nRetrievalLLMMetaStrategy,\nSignedTrustSafetyWrapper)"]
    TRAN -->|"P, Q, Omega / Sigma"| CORE["pyalloq StrategyPipeline\n& WalkForwardEngine"]
    COMM -->|"ScreenedPipeline / Views"| CORE
    ROUT -->|"Meta Weights / Safe Projections"| CORE
    CORE --> EVAL["AgentBenchmarkSuite\n(TradeLens, CBS, DSR, Ledoit-Wolf)"]
```

## Quickstart (100% Offline via `DeterministicTestModel`)

Every component works offline out of the box using `DeterministicTestModel` and `build_golden_corpus` for deterministic causality verification before spending any live API tokens:

```python
from pyalloq.classical.estimators.black_litterman.bayesian import (
    BlackLittermanReturnEstimator,
)
from pyalloq.classical.optimizers.markowitz import MarkowitzAllocator
from pyalloq_core.pipeline import StrategyPipeline

from pyalloq_agents import (
    AgentRunContext,
    DeterministicTestModel,
    LLMBlackLittermanViews,
    NewsGraphCovarianceEstimator,
    PiTContextGate,
    SignedTrustSafetyWrapper,
    run_agent_backtest,
)
from pyalloq_agents.testing.golden_corpus import build_golden_corpus

bundle = build_golden_corpus(n_days=240)
ctx = AgentRunContext(gate=PiTContextGate(bundle.corpus, lookback_days=30))

# Swap in openrouter_adapter(...), "openai:gpt-4o-mini", etc.
models = [
    DeterministicTestModel(model_id="analyst_llama", model_family="llama", seed=1),
    DeterministicTestModel(model_id="analyst_qwen", model_family="qwen", seed=2),
]

cov_est = NewsGraphCovarianceEstimator(models[0], context=ctx, shrinkage_to_empirical=0.65)
bl_views = LLMBlackLittermanViews(models, context=ctx, n_samples=3)
ret_est = BlackLittermanReturnEstimator(cov_estimator=cov_est, view_generator=bl_views)

safe_allocator = SignedTrustSafetyWrapper(
    MarkowitzAllocator(),
    context=ctx,
)

pipeline = StrategyPipeline(
    allocator=safe_allocator,
    returns_estimator=ret_est,
    cov_estimator=cov_est,
)

result = run_agent_backtest(pipeline, bundle.market_data, rebalance_freq="ME")
print(result.metadata["agent_audit"])
```

## Core Component Families

| Layer | Classes | `pyalloq-core` Contract / Role |
|-------|---------|-------------------------------|
| **Point-in-Time & Audit** | `DecisionClock`, `PiTContextGate`, `ReplayCache`, `AuditLedger`, `AgentMarketData` | Enforces \(t_{\text{pub}} + \text{lag} \le t_{\text{decision}}\), prompt-injection framing, SHA-256 snapshot/audit hash chains |
| **Translators** | `LLMBlackLittermanViews`, `OrdinalEntropyRankingViews`, `OrdinalEntropyReturnEstimator`, `NewsGraphCovarianceEstimator`, `IPSConstraintTranslator`, `SemanticFeaturePublisher` | Emits Black-Litterman \((P, Q, \Omega)\), Meucci relative views, PSD news-graph covariance, tightening-only IPS mandates |
| **Committees** | `HeterogeneousSensibleScreener`, `ScreenedPipeline`, `BoundedDebateGraph`, `DebateViewGenerator` | Dual-agent Intersection-with-Union-Fallback screening; JSD & CRIT-gated multi-round debate |
| **Routers & Safety** | `BayesianLLMRegimeDetector`, `RegimeStateActionController`, `ContestWeightingMetaStrategy`, `RetrievalLLMMetaStrategy`, `SignedTrustSafetyWrapper`, `DrawdownCircuitBreakerAllocator` | Tempered \(\eta\) regime detection, contest/retrieval ensemble weighting, exact convex safety projection & stop-loss |
| **Memory** | `LayeredEpisodicMemory`, `VersionedBeliefStore`, `HashingTfidfEmbedder` | Causally filtered episodic lessons + OOS-validated versioned belief updates |
| **Evaluation** | `AgentBenchmarkSuite`, `TradeLensCostAccountant`, `CBSThresholdEvaluator`, `AdversarialStressRunner`, `MonteCarloNullEvaluator`, `ledoit_wolf_sharpe_diff` | No-News / Shuffled-News / LOO ablations, Net-of-LLM TradeLens waterfall, CBS gating, single-trial DSR protection |

## Further Reading

- [Bring Your Own Model (BYOM)](agents-byom.md): Provider coercion, zero-SDK OpenAI-compatible presets, structured decoding downgrade, and budget controls.
- [Leakage & Limitations](agents-leakage-and-limitations.md): Why `EntityMasker` was deliberately omitted, parametric leakage controls, and deferred Phase 4 scope.
- [Concurrency & Replay Cache](agents-concurrency.md): Async/sync bridging, WAL SQLite multiprocessing safety, and Monte Carlo replay.
- [Agentic Portfolio Optimization Math](../mathematics/agentic-portfolio-optimization.md): Formal mathematical specifications.

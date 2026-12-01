# Agentic Observability & `AgentTearSheet`

Multi-agent portfolio runs produce rich intermediate telemetry that standard equity curves hide: how quickly analyst debates converged, which market regime posterior shifted allocations, when a safety wrapper intervened, and how LLM token + trading friction scale with AUM.

`pyalloq-core` records these structured events into `AgentTrace`, and `pyalloq-viz` renders them as an interactive HTML dashboard via `AgentTearSheet`.

---

## Zero-Config Trace Recording (`AgentTrace`)

`AgentRunContext` automatically initializes an `AgentTrace` container (`pyalloq_core.telemetry.AgentTrace`) and records events across components during walk-forward backtesting:

| Event Stream | Recording Component | Key Telemetry Fields |
|--------------|---------------------|----------------------|
| **Debate Rounds** | `BoundedDebateGraph` | `decision_time`, `initial_jsd`, `final_jsd`, `round_jsds`, `rounds_run`, `sycophancy_collapsed` |
| **Regime Posteriors** | `BayesianLLMRegimeDetector` | `decision_time`, per-regime `regime_probs`, `prior_probs`, `belief_at_risk`, `tempering_eta`, `hard_state` |
| **Safety Interventions** | `SignedTrustSafetyWrapper` / circuit breakers | `decision_time`, `component`, `follow_weight`, `reverse_weight`, `safe_weight`, `collateral_trust`, `circuit_breaker_triggered`, `ips_projection_l2_delta` |
| **Audit & Cost Burn** | `invoke_with_budget` / `EvolutionEngine` | `decision_time`, `component`, `input_tokens`, `output_tokens`, `cost_usd`, `cache_hit`, `fallback_reason` |

```python
from pyalloq_agents import AgentRunContext, run_agent_backtest

ctx = AgentRunContext(gate=pit_gate)
result = run_agent_backtest(
    agent_pipeline,
    market_data,
    context=ctx,
    rebalance_freq="ME",
)

# Access typed DataFrames directly from AgentTrace attached on BacktestResult.metadata
trace = result.metadata["agent_trace"]
debate_df = trace.to_debate_df()
regime_df = trace.to_regime_df()
safety_df = trace.to_safety_df()
burn_df = trace.to_audit_df()
```

---

## Interactive Dashboard (`AgentTearSheet`)

`AgentTearSheet` extends `pyalloq_viz.tearsheets.BaseTearSheet` so agentic diagnostics share the same dark/light Plotly styling and HTML export workflow as `AllocationTearSheet`, `ComparisonTearSheet`, and `MultiPeriodTearSheet`:

```python
from pyalloq_viz import AgentTearSheet

ts = AgentTearSheet(
    result,
    agent_trace=trace,
    tradelens_table=result.metadata.get("tradelens_table"),
    tradelens_decomposition=result.metadata.get("tradelens_decomposition"),
)

# Standalone responsive HTML file
ts.to_html("agent_observability.html", theme="alloq_dark")
```

### Individual Plotly Plotters (`pyalloq_viz.agentic`)

If you prefer embedding individual figures inside custom notebooks or reports:

* `plot_debate_jsd_convergence(trace)` — Mean and range of Jensen-Shannon divergence across bounded debate rounds versus threshold.
* `plot_regime_posterior_timeline(trace)` — Stacked area chart of Bayesian LLM regime posterior probabilities over rebalance dates.
* `plot_safety_interventions(trace)` — Timeline & L1 adjustment scatter of IPS projections, fallbacks, and drawdown circuit breakers.
* `plot_tradelens_capacity(tradelens_table)` — Net return & LLM cost drag (bps) across AUM capacity tiers (`$100k` to `$1B+`).
* `plot_agent_audit_burn(trace)` — Per-rebalance & cumulative LLM token/dollar burn alongside cache hit rate.

See `scripts/agents/run_agent_tearsheet.py` for an end-to-end offline script generating `AgentTearSheet`.

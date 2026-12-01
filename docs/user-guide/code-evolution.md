# Phase 4: Autonomous Code Evolution Sandbox

`pyalloq_agents.evolution` implements an autonomous research-and-evolution loop in which an LLM proposes and mutates executable Python signal/allocation code, validates it statically and dynamically inside an isolated sandbox, and promotes candidates **only** if they clear Walk-Forward, CPCV, CSCV/PBO, structural novelty, and honest Deflated Sharpe Ratio (DSR) gates.

---

## Dual-Track Architecture

`EvolutionEngine` supports two quantitative synthesis tracks (`target_track="alpha" | "weights"`):

1. **Track 1 — `SandboxedReturnEstimator` (`target_track="alpha"`)**
   * LLM synthesizes `def compute_alpha(prices, features): -> pd.Series`.
   * Executes inside the sandbox as a `BaseReturnEstimator` paired with a downstream convex optimizer (`BaseAllocator`, defaulting to `EqualWeightBaseline` or any `Markowitz` / `DRO` allocator).
2. **Track 2 — `SandboxedAllocator` (`target_track="weights"`)**
   * LLM synthesizes `def compute_weights(prices, cov, mu, features): -> pd.Series`.
   * Candidate raw weights are **always** projected onto the Investment Policy Statement polytope via `IPSComputabilityValidator` (`min_asset_weight`, `max_asset_weight`, `max_annual_volatility`, budget = 1.0), falling back safely on sandbox error.

---

## Defense-in-Depth Sandbox Security

Untrusted LLM-generated Python passes three independent containment barriers before touching backtest metrics:

### 1. Pre-Execution `ASTSafetyValidator`
Parses candidate source with `ast.parse()` without executing it and rejects:
* Imports outside the strict scientific allowlist (`numpy`, `pandas`, `scipy`, `math`, `statistics`, `pyalloq_core`)
* Relative imports and wildcard `*` imports
* Dangerous calls (`open`, `eval`, `exec`, `compile`, `__import__`, `getattr`, `globals`, `locals`, etc.)
* Forbidden dunder attributes (`__class__`, `__bases__`, `__subclasses__`, `__globals__`, etc.)
* Excessive AST complexity (`max_nodes=500`, `max_depth=24`) and async definitions
* Missing required entry point (`compute_alpha` or `compute_weights`)

Structural Jaccard deduplication (`ast_structural_similarity`) also blocks trivial variable-renaming clones (`max_ast_similarity=0.85`).

### 2. Isolated `SubprocessSandbox` & Hardened `DockerSandbox`
* **`SubprocessSandbox`**: Runs `sys.executable -I` (isolated mode) with a **scrubbed environment** (no API keys or host variables leak), restricted `__builtins__`, safe `__import__` hook, `RLIMIT_AS` memory ceiling, wall-clock `timeout_seconds`, and strict NaN/Inf rejection.
* **`DockerSandbox`**: Optional container backend executing inside `--network=none`, `--read-only`, `--cap-drop=ALL`, `--pids-limit=64`, memory/CPU caps, and wall-clock timeout.

---

## Multi-Generation Evolution & Promotion Gates

```python
from pathlib import Path
from pyalloq_agents import (
    AgentRunContext,
    DeterministicTestModel,
    EvolutionEngine,
    PromotionPolicy,
    SubprocessSandbox,
)

engine = EvolutionEngine(
    model=DeterministicTestModel(seed=2026),
    target_track="alpha",
    population_size=4,
    n_generations=2,
    promotion_policy=PromotionPolicy(
        min_sharpe_uplift=0.0,
        min_cpcv_median_sharpe=-0.25,
        min_cpcv_p10_sharpe=-1.5,
        max_pbo=0.45,
        min_dsr=0.50,
        max_ast_similarity=0.85,
    ),
    sandbox=SubprocessSandbox(timeout_seconds=10.0),
    context=AgentRunContext(),
)

report = engine.run(market_data)

# Persist audited .py + .provenance.json bundles
artifacts = report.export_promoted(Path("artifacts/evolved"))

# Promote top winner directly into BenchmarkArena
if report.promoted:
    arena_entry = engine.to_arena_entry(report.promoted[0], name="Evolved_Alpha_v1")
```

!!! warning "Honest Multiple-Testing Accounting"
    `EvolutionEngine.run()` records **every** evaluated candidate inside `BacktestTracker` across all generations so Deflated Sharpe Ratio reflects the true cumulative search trial count $N$, never cherry-picked winner counts.

See `scripts/agents/run_code_evolution.py` for an end-to-end offline evolution + promotion + arena benchmark script.

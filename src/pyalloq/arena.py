"""Umbrella Unified Benchmark Arena factory wiring Classical, MPC, DL, RL, and Agentic strategies."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import pandas as pd
from pyalloq_backtest import (
    ArenaEntry,
    BaseCostModel,
    BaseWindowSplitter,
    BenchmarkArena,
    FlatBpsCostModel,
    RollingWindowSplitter,
)
from pyalloq_core.data import MarketData
from pyalloq_core.documents import DocumentCorpus
from pyalloq_core.enums import ObjectiveFunction
from pyalloq_core.pipeline import StrategyPipeline

from pyalloq.classical import (
    BlackLittermanReturnEstimator,
    EmpiricalCovariance,
    EqualWeightAllocator,
    EWMAReturnEstimator,
    LedoitWolfShrinkage,
    MarkowitzAllocator,
    MultiPeriodMPCAllocator,
)
from pyalloq.ml import HRPAllocator


def build_unified_arena(
    market_data: MarketData,
    *,
    corpus: DocumentCorpus | None = None,
    model: Any | None = None,
    splitter: BaseWindowSplitter | None = None,
    cost_model: BaseCostModel | None = None,
    rebalance_freq: str = "ME",
    include_classical: bool = True,
    include_mpc: bool = True,
    include_dl: bool = False,
    include_rl: bool = False,
    include_agents: bool = True,
    include_world_model: bool = False,
    run_cscv_pbo: bool = True,
    run_cpcv: bool = False,
    extra_entries: Sequence[ArenaEntry] = (),
) -> BenchmarkArena:
    """Assemble a head-to-head :class:`BenchmarkArena` across PyAlloq paradigms.

    Combines Classical/ML, Multi-Period MPC, optional Deep Learning (`SetTransformer`),
    optional RL (`HierarchicalMetaRLAllocator`), Agentic (`LLMBlackLittermanViews`
    and `DebateViewGenerator`), plus any caller-supplied extra/evolved entries under
    one identical cost model, splitter, and DSR tracker.
    """
    entries: list[ArenaEntry] = []

    if include_classical:
        entries.append(
            ArenaEntry(
                name="EqualWeight",
                category="classical",
                strategy=StrategyPipeline(
                    allocator=EqualWeightAllocator(),
                    returns_estimator=EWMAReturnEstimator(),
                    cov_estimator=EmpiricalCovariance(),
                ),
            )
        )
        entries.append(
            ArenaEntry(
                name="Markowitz_LW",
                category="classical",
                strategy=StrategyPipeline(
                    allocator=MarkowitzAllocator(
                        objective=ObjectiveFunction.MAX_RETURN
                    ),
                    returns_estimator=EWMAReturnEstimator(),
                    cov_estimator=LedoitWolfShrinkage(),
                ),
            )
        )
        entries.append(
            ArenaEntry(
                name="HRP",
                category="ml",
                strategy=StrategyPipeline(
                    allocator=HRPAllocator(),
                    returns_estimator=EWMAReturnEstimator(),
                    cov_estimator=LedoitWolfShrinkage(),
                ),
            )
        )

    if include_mpc:
        entries.append(
            ArenaEntry(
                name="MultiPeriod_MPC",
                category="mpc",
                strategy=StrategyPipeline(
                    allocator=MultiPeriodMPCAllocator(horizon=4, backend="admm"),
                    returns_estimator=EWMAReturnEstimator(),
                    cov_estimator=LedoitWolfShrinkage(),
                ),
            )
        )

    if include_dl:
        try:
            from pyalloq.dl.estimators.e2e.deep_allocator import DeepAllocator
            from pyalloq.dl.estimators.e2e.models.set_policy import (
                SetTransformerPolicyNet,
            )

            n_feat = 1 + len(market_data.features)
            dl_net = SetTransformerPolicyNet(
                n_features=n_feat, hidden_dim=16, num_heads=2, num_inds=4, num_layers=1
            )
            entries.append(
                ArenaEntry(
                    name="SetTransformer_DL",
                    category="dl",
                    strategy=StrategyPipeline(
                        allocator=DeepAllocator(dl_net, lookback_window=20),
                        returns_estimator=EWMAReturnEstimator(),
                        cov_estimator=LedoitWolfShrinkage(),
                    ),
                )
            )
        except ImportError:
            pass

    if include_world_model:
        try:
            from pyalloq.dl.world_models import ThreeStageWorldModelPipeline

            wm_lb = 16
            init_end = min(
                len(market_data.prices) - 1,
                int(getattr(splitter, "lookback_window", 90)) - 1,
            )
            init_end = max(init_end, wm_lb + 8)
            if init_end < len(market_data.prices):
                train_slice = market_data.slice_time(market_data.prices.index[init_end])
                wm_pipe = ThreeStageWorldModelPipeline(
                    lookback_window=wm_lb,
                    hidden_dim=16,
                    num_heads=2,
                    num_inds=4,
                    num_layers=1,
                    jepa_epochs=2,
                    horizons=(1, 2),
                    trajectory_epochs=2,
                    trajectory_horizon=4,
                    cost_model=cost_model or FlatBpsCostModel(bps=10.0),
                    run_stage3=True,
                    rl_timesteps=24,
                    critic_warmup_steps=8,
                )
                wm_res = wm_pipe.fit(train_slice)
                entries.append(
                    ArenaEntry(
                        name="MarketJEPA_3Stage",
                        category="dl",
                        strategy=StrategyPipeline(
                            allocator=wm_pipe.to_allocator(wm_res),
                            returns_estimator=EWMAReturnEstimator(),
                            cov_estimator=LedoitWolfShrinkage(),
                        ),
                    )
                )
        except ImportError:
            pass

    if include_rl:
        try:
            from pyalloq.rl.agents.meta_allocator import HierarchicalMetaRLAllocator

            meta_alloc = HierarchicalMetaRLAllocator(
                base_allocators=[
                    MarkowitzAllocator(objective=ObjectiveFunction.MAX_RETURN),
                    HRPAllocator(),
                    MultiPeriodMPCAllocator(horizon=3, backend="admm"),
                ],
                lookback_window=20,
            )
            entries.append(
                ArenaEntry(
                    name="HierarchicalMeta_RL",
                    category="rl",
                    strategy=StrategyPipeline(
                        allocator=meta_alloc,
                        returns_estimator=EWMAReturnEstimator(),
                        cov_estimator=LedoitWolfShrinkage(),
                    ),
                )
            )
        except ImportError:
            pass

    if include_agents:
        from pyalloq_agents.committees import (
            BoundedDebateGraph,
            DebateViewGenerator,
            SpecialistSpec,
        )
        from pyalloq_agents.context import AgentRunContext
        from pyalloq_agents.evaluation import TradeLensCostAccountant
        from pyalloq_agents.models import DeterministicTestModel, as_model_adapter
        from pyalloq_agents.pit import PiTContextGate
        from pyalloq_agents.translators import LLMBlackLittermanViews

        resolved_corpus = corpus or getattr(market_data, "corpus", DocumentCorpus())
        base_adapter = (
            as_model_adapter(model)
            if model is not None
            else DeterministicTestModel(model_id="arena-agent-1", model_family="llama")
        )

        bl_ctx = AgentRunContext(gate=PiTContextGate(resolved_corpus, lookback_days=30))
        bl_views = LLMBlackLittermanViews(base_adapter, context=bl_ctx, n_samples=1)
        bl_cov = LedoitWolfShrinkage()

        def _make_agent_hook(bound_ctx: AgentRunContext) -> Any:
            def _hook(_entry: ArenaEntry, res: Any, data: MarketData) -> dict[str, Any]:
                mkt_r = data.prices.pct_change().mean(axis=1).dropna()
                tl = TradeLensCostAccountant().evaluate(
                    agent_result=res,
                    market_returns=mkt_r,
                    ledger=bound_ctx.get_ledger(),
                )
                row_10m = tl.aum_tier_table.iloc[min(1, len(tl.aum_tier_table) - 1)]
                res.metadata["agent_trace"] = bound_ctx.trace
                res.metadata["tradelens_table"] = tl.aum_tier_table
                res.metadata["tradelens_decomposition"] = {
                    "p_sys_return": tl.p_sys_return,
                    "p_asset_return": tl.p_asset_return,
                    "p_timing_return": tl.p_timing_return,
                    "gross_total_return": tl.gross_total_return,
                    "llm_cost_usd": float(
                        bound_ctx.get_ledger().summary().get("cost_usd", 0.0)
                    ),
                }
                return {
                    "net_return_10m": float(row_10m["net_return"]),
                    "llm_drag_bps_10m": float(row_10m["llm_drag_bps"]),
                    "llm_cost_usd": float(
                        bound_ctx.get_ledger().summary().get("cost_usd", 0.0)
                    ),
                    "trace_summary": bound_ctx.trace.summary(),
                }

            return _hook

        entries.append(
            ArenaEntry(
                name="LLM_BlackLitterman",
                category="agentic",
                strategy=StrategyPipeline(
                    allocator=MarkowitzAllocator(
                        objective=ObjectiveFunction.MAX_RETURN
                    ),
                    returns_estimator=BlackLittermanReturnEstimator(
                        cov_estimator=bl_cov, view_generator=bl_views
                    ),
                    cov_estimator=bl_cov,
                ),
                diagnostic_hook=_make_agent_hook(bl_ctx),
            )
        )

        deb_ctx = AgentRunContext(
            gate=PiTContextGate(resolved_corpus, lookback_days=30)
        )
        m2 = (
            as_model_adapter(model)
            if model is not None
            else DeterministicTestModel(model_id="arena-agent-2", model_family="qwen")
        )
        debate = BoundedDebateGraph(
            [
                SpecialistSpec("Fundamental", base_adapter),
                SpecialistSpec("Macro", m2),
            ],
            context=deb_ctx,
            max_rounds=1,
        )
        deb_cov = LedoitWolfShrinkage()
        entries.append(
            ArenaEntry(
                name="Debate_BlackLitterman",
                category="agentic",
                strategy=StrategyPipeline(
                    allocator=MarkowitzAllocator(
                        objective=ObjectiveFunction.MAX_RETURN
                    ),
                    returns_estimator=BlackLittermanReturnEstimator(
                        cov_estimator=deb_cov,
                        view_generator=DebateViewGenerator(debate),
                    ),
                    cov_estimator=deb_cov,
                ),
                diagnostic_hook=_make_agent_hook(deb_ctx),
            )
        )

    entries.extend(extra_entries)

    ew_bench = market_data.prices.pct_change().mean(axis=1).dropna()
    return BenchmarkArena(
        entries=entries,
        splitter=splitter or RollingWindowSplitter(lookback_window=90),
        cost_model=cost_model or FlatBpsCostModel(bps=10.0),
        rebalance_freq=rebalance_freq,
        benchmark=ew_bench if isinstance(ew_bench, pd.Series) else None,
        run_cscv_pbo=run_cscv_pbo,
        run_cpcv=run_cpcv,
    )


__all__ = ["build_unified_arena"]

"""Leakage-audited agent backtest runner and factory-isolated benchmark suite."""

from __future__ import annotations

import math
import warnings
from collections.abc import Callable, Mapping, Sequence
from dataclasses import asdict, dataclass, field
from typing import Any

import numpy as np
import pandas as pd
from pyalloq_backtest.benchmark import ComparisonResult, MultiStrategyComparator
from pyalloq_backtest.costs import BaseCostModel, FlatBpsCostModel
from pyalloq_backtest.engine import WalkForwardEngine
from pyalloq_backtest.splitters import BaseWindowSplitter, RollingWindowSplitter
from pyalloq_core.data import MarketData
from pyalloq_core.interfaces import BaseAllocator
from pyalloq_core.pipeline import StrategyPipeline
from pyalloq_core.results import BacktestResult

from pyalloq_agents.context import AgentRunContext
from pyalloq_agents.errors import AgentError, FallbackReason
from pyalloq_agents.evaluation.baselines import (
    EqualWeightBaseline,
    InverseVolBaseline,
    SimpleEmpiricalCovEstimator,
    SimpleMeanReturnEstimator,
)
from pyalloq_agents.evaluation.controls import NoNewsCorpus, ShuffledNewsCorpus
from pyalloq_agents.evaluation.costs import (
    CBSDiagnostic,
    CBSThresholdEvaluator,
    TradeLensCostAccountant,
    TradeLensReport,
)
from pyalloq_agents.evaluation.diagnostics import (
    MonteCarloNullEvaluator,
    MonteCarloNullResult,
)
from pyalloq_agents.evaluation.stats import (
    SharpeDifferenceResult,
    apply_holm_bonferroni,
    ledoit_wolf_sharpe_diff,
)
from pyalloq_agents.models.base import BaseModelAdapter
from pyalloq_agents.pit.documents import DocumentCorpus
from pyalloq_agents.pit.gate import PiTContextGate
from pyalloq_agents.pit.temporal import ContaminationReport, TemporalValidityMode

StrategyFactory = Callable[[AgentRunContext], StrategyPipeline]


def run_agent_backtest(
    pipeline: StrategyPipeline,
    data: MarketData,
    *,
    context: AgentRunContext | None = None,
    adapters: Sequence[BaseModelAdapter] = (),
    name: str | None = None,
    splitter: BaseWindowSplitter | None = None,
    cost_model: BaseCostModel | None = None,
    rebalance_freq: str = "ME",
    drift_weights: bool = True,
    rebalance_threshold: float | None = None,
    short_borrow_bps: float = 0.0,
    max_gross_leverage: float | None = None,
    benchmark_returns: pd.Series | None = None,
    track_trial: bool = True,
    temporal_mode: TemporalValidityMode | None = None,
    warn_on_daily_cadence: bool = True,
) -> BacktestResult:
    """Execute a leakage-audited walk-forward backtest and attach ``agent_audit`` metadata.

    Defaults to monthly rebalancing (``rebalance_freq="ME"``) per empirical
    post-cost agentic evidence (Practical Engineering Rule #2).
    """
    ctx = context or AgentRunContext()
    if warn_on_daily_cadence and rebalance_freq.upper() in ("D", "B"):
        warnings.warn(
            "Running agentic pipelines at daily cadence often bleeds LLM inference and "
            "turnover costs; consider 'ME' or 'W-FRI' except for lightweight covariance "
            "or risk circuit-breaker updates.",
            UserWarning,
            stacklevel=2,
        )

    dt_index = (
        data.prices.index
        if isinstance(data.prices.index, pd.DatetimeIndex)
        else pd.DatetimeIndex([])
    )
    contamination = ContaminationReport.evaluate(
        dt_index,
        list(adapters),
        strict=ctx.fallback.strict,
        mode_override=temporal_mode,
    )

    engine = WalkForwardEngine(
        pipeline=pipeline,
        splitter=splitter or RollingWindowSplitter(lookback_window=126),
        cost_model=cost_model or FlatBpsCostModel(bps=10.0),
        rebalance_freq=rebalance_freq,
        drift_weights=drift_weights,
        rebalance_threshold=rebalance_threshold,
        short_borrow_bps=short_borrow_bps,
        max_gross_leverage=max_gross_leverage,
        benchmark_returns=benchmark_returns,
        track_trial=track_trial,
    )
    res = engine.run(data)
    if name:
        res.name = name

    ledger = ctx.get_ledger()
    summary = ledger.summary()
    fb_rate = float(summary.get("fallback_rate", 0.0))
    if fb_rate > ctx.fallback.max_fallback_rate:
        msg = (
            f"Agent fallback rate {fb_rate:.1%} exceeded threshold "
            f"{ctx.fallback.max_fallback_rate:.1%}."
        )
        if ctx.fallback.strict:
            raise AgentError(
                msg,
                reason=FallbackReason.PROVIDER_ERROR,
                component="run_agent_backtest",
            )
        if ctx.fallback.warn_on_fallback_breach:
            warnings.warn(msg, UserWarning, stacklevel=2)

    res.metadata["agent_audit"] = {
        "rebalance_freq": rebalance_freq,
        "ledger": summary,
        "usage": ctx.usage_snapshot(),
        "contamination": asdict(contamination),
    }
    res.metadata["agent_trace"] = ctx.trace
    return res


@dataclass(frozen=True, slots=True)
class AgentBenchmarkReport:
    """Comprehensive evaluation report emitted by :class:`AgentBenchmarkSuite`."""

    comparison: ComparisonResult
    candidate_name: str
    multi_sample_sharpes: tuple[float, ...]
    sharpe_mean: float
    sharpe_sem: float
    return_mean: float
    return_sem: float
    sharpe_diff_tests: dict[str, SharpeDifferenceResult]
    contamination: ContaminationReport
    cutoff_split_table: pd.DataFrame
    fallback_rates: dict[str, float]
    tradelens: TradeLensReport
    cbs_diagnostic: CBSDiagnostic | None = None
    monte_carlo_null: MonteCarloNullResult | None = None
    audit_summaries: dict[str, dict[str, Any]] = field(default_factory=dict)


class AgentBenchmarkSuite:
    """Factory-isolated multi-strategy falsification, ablation, and cost benchmark.

    Enforces Practical Engineering Rule #1 & #4:
      - Evaluates every agent pipeline side-by-side against deterministic baselines
        (``EqualWeightBaseline``, ``InverseVolBaseline``), ``NoNews`` and
        ``ShuffledNews`` falsification controls, and optional Leave-One-Agent-Out
        ablations inside ``MultiStrategyComparator``.
      - Uses ``strategy_factory(ctx)`` so concurrent runs never share mutable state.
      - Isolates ``BacktestTracker`` by running controls/baselines/extra samples with
        ``track_trial=False`` so DSR counts only candidate configurations.
    """

    def __init__(
        self,
        strategy_factory: StrategyFactory,
        *,
        candidate_name: str = "AgentCandidate",
        base_context: AgentRunContext | None = None,
        corpus: DocumentCorpus | None = None,
        adapters: Sequence[BaseModelAdapter] = (),
        ablation_factories: Mapping[str, StrategyFactory] | None = None,
        extra_baselines: Mapping[str, BaseAllocator] | None = None,
        splitter: BaseWindowSplitter | None = None,
        cost_model: BaseCostModel | None = None,
        rebalance_freq: str = "ME",
        n_samples: int = 1,
        half_spread_bps: float | None = None,
        monte_carlo_draws: int = 200,
        temporal_mode: TemporalValidityMode | None = None,
        factor_returns: pd.DataFrame | None = None,
        shuffle_seed: int = 42,
    ) -> None:
        self.strategy_factory = strategy_factory
        self.candidate_name = candidate_name
        self.base_context = base_context or AgentRunContext()
        self.corpus = corpus
        self.adapters = list(adapters)
        self.ablation_factories = dict(ablation_factories or {})
        self.extra_baselines = dict(extra_baselines or {})
        self.splitter = splitter or RollingWindowSplitter(lookback_window=126)
        self.cost_model = cost_model or FlatBpsCostModel(bps=10.0)
        self.rebalance_freq = rebalance_freq
        self.n_samples = max(1, int(n_samples))
        self.half_spread_bps = half_spread_bps
        self.monte_carlo_draws = max(0, int(monte_carlo_draws))
        self.temporal_mode = temporal_mode
        self.factor_returns = factor_returns
        self.shuffle_seed = int(shuffle_seed)

    @staticmethod
    def _annualized_sharpe(returns: pd.Series) -> float:
        clean = returns.dropna().to_numpy(dtype=np.float64)
        if len(clean) < 2:
            return 0.0
        sd = float(np.std(clean, ddof=1))
        if sd <= 1e-12:
            return 0.0
        return float(np.mean(clean)) / sd * math.sqrt(252.0)

    @staticmethod
    def _total_return(returns: pd.Series) -> float:
        clean = returns.dropna().to_numpy(dtype=np.float64)
        if len(clean) == 0:
            return 0.0
        return float(np.prod(1.0 + clean) - 1.0)

    def _resolve_corpus(self, data: MarketData) -> DocumentCorpus:
        if self.corpus is not None:
            return self.corpus
        if self.base_context.gate is not None:
            return self.base_context.gate.corpus
        from pyalloq_agents.pit.documents import AgentMarketData

        if isinstance(data, AgentMarketData):
            return data.corpus
        return DocumentCorpus()

    def _build_baseline_pipeline(self, allocator: BaseAllocator) -> StrategyPipeline:
        return StrategyPipeline(
            allocator=allocator,
            returns_estimator=SimpleMeanReturnEstimator(),
            cov_estimator=SimpleEmpiricalCovEstimator(),
        )

    def _make_engine(
        self,
        pipeline: StrategyPipeline,
        *,
        track_trial: bool,
        benchmark_returns: pd.Series | None = None,
    ) -> WalkForwardEngine:
        return WalkForwardEngine(
            pipeline=pipeline,
            splitter=self.splitter,
            cost_model=self.cost_model,
            rebalance_freq=self.rebalance_freq,
            benchmark_returns=benchmark_returns,
            track_trial=track_trial,
        )

    def run(self, data: MarketData) -> AgentBenchmarkReport:
        """Execute candidate, multi-sampling, controls, baselines, and full diagnostics."""
        base_corpus = self._resolve_corpus(data)
        clock = self.base_context.clock

        # Factor/market proxy for attribution & TradeLens
        ew_market_returns = data.prices.pct_change().mean(axis=1).dropna()
        factor_df = (
            self.factor_returns
            if self.factor_returns is not None
            else pd.DataFrame({"MKT": ew_market_returns})
        )

        # Build isolated contexts & engines
        contexts: dict[str, AgentRunContext] = {}
        engines: dict[str, WalkForwardEngine] = {}

        # Primary candidate (ONLY engine with track_trial=True)
        cand_gate = PiTContextGate(base_corpus, clock=clock)
        cand_ctx = self.base_context.fork(gate=cand_gate, fresh_ledger=True)
        contexts[self.candidate_name] = cand_ctx
        engines[self.candidate_name] = self._make_engine(
            self.strategy_factory(cand_ctx),
            track_trial=True,
            benchmark_returns=ew_market_returns,
        )

        # Baselines (track_trial=False)
        baselines: dict[str, BaseAllocator] = {
            "EqualWeightBaseline": EqualWeightBaseline(),
            "InverseVolBaseline": InverseVolBaseline(),
            **self.extra_baselines,
        }
        for b_name, b_alloc in baselines.items():
            engines[b_name] = self._make_engine(
                self._build_baseline_pipeline(b_alloc),
                track_trial=False,
                benchmark_returns=ew_market_returns,
            )

        # Falsification controls: No-News & Shuffled-News (track_trial=False)
        no_news_ctx = self.base_context.fork(
            gate=PiTContextGate(NoNewsCorpus.build(), clock=clock), fresh_ledger=True
        )
        contexts["NoNews_Control"] = no_news_ctx
        engines["NoNews_Control"] = self._make_engine(
            self.strategy_factory(no_news_ctx),
            track_trial=False,
            benchmark_returns=ew_market_returns,
        )

        shuf_corpus = ShuffledNewsCorpus.build(base_corpus, seed=self.shuffle_seed)
        shuf_ctx = self.base_context.fork(
            gate=PiTContextGate(shuf_corpus, clock=clock), fresh_ledger=True
        )
        contexts["ShuffledNews_Control"] = shuf_ctx
        engines["ShuffledNews_Control"] = self._make_engine(
            self.strategy_factory(shuf_ctx),
            track_trial=False,
            benchmark_returns=ew_market_returns,
        )

        # Leave-one-agent-out ablations (track_trial=False)
        for abl_name, abl_factory in self.ablation_factories.items():
            abl_ctx = self.base_context.fork(
                gate=PiTContextGate(base_corpus, clock=clock), fresh_ledger=True
            )
            contexts[abl_name] = abl_ctx
            engines[abl_name] = self._make_engine(
                abl_factory(abl_ctx),
                track_trial=False,
                benchmark_returns=ew_market_returns,
            )

        comparator = MultiStrategyComparator(
            pipelines=engines,  # type: ignore[arg-type]
            splitter=self.splitter,
            cost_model=self.cost_model,
            rebalance_freq=self.rebalance_freq,
            benchmark=ew_market_returns,
            factor_returns=factor_df,
            track_trial=False,
        )
        comp_res = comparator.run(data)
        cand_res = comp_res.results[self.candidate_name]

        # Additional independent samplings (all track_trial=False)
        sample_sharpes: list[float] = [self._annualized_sharpe(cand_res.returns)]
        sample_rets: list[float] = [self._total_return(cand_res.returns)]
        for s_idx in range(1, self.n_samples):
            s_ctx = self.base_context.fork(
                gate=PiTContextGate(base_corpus, clock=clock), fresh_ledger=True
            )
            s_engine = self._make_engine(
                self.strategy_factory(s_ctx),
                track_trial=False,
                benchmark_returns=ew_market_returns,
            )
            s_res = s_engine.run(data)
            sample_sharpes.append(self._annualized_sharpe(s_res.returns))
            sample_rets.append(self._total_return(s_res.returns))
            contexts[f"{self.candidate_name}_sample_{s_idx}"] = s_ctx

        sharpe_mean = float(np.mean(sample_sharpes))
        sharpe_sem = (
            float(np.std(sample_sharpes, ddof=1) / math.sqrt(len(sample_sharpes)))
            if len(sample_sharpes) > 1
            else 0.0
        )
        ret_mean = float(np.mean(sample_rets))
        ret_sem = (
            float(np.std(sample_rets, ddof=1) / math.sqrt(len(sample_rets)))
            if len(sample_rets) > 1
            else 0.0
        )

        # Paired Ledoit-Wolf Sharpe-difference tests + Holm-Bonferroni correction
        raw_diffs: dict[str, SharpeDifferenceResult] = {}
        for other_name, other_res in comp_res.results.items():
            if other_name == self.candidate_name:
                continue
            raw_diffs[other_name] = ledoit_wolf_sharpe_diff(
                cand_res.returns, other_res.returns
            )
        holm_diffs = apply_holm_bonferroni(raw_diffs)

        # Contamination report & pre/post cutoff split
        dt_index = (
            cand_res.returns.index
            if isinstance(cand_res.returns.index, pd.DatetimeIndex)
            else pd.DatetimeIndex([])
        )
        contamination = ContaminationReport.evaluate(
            dt_index,
            self.adapters,
            strict=self.base_context.fallback.strict,
            mode_override=self.temporal_mode,
        )
        split_rows: list[dict[str, Any]] = []
        if contamination.effective_cutoff is not None and not cand_res.returns.empty:
            cutoff_ts = pd.Timestamp(contamination.effective_cutoff)
            pre_r = cand_res.returns[cand_res.returns.index <= cutoff_ts]
            post_r = cand_res.returns[cand_res.returns.index > cutoff_ts]
            for label, sub in (("pre_cutoff", pre_r), ("post_cutoff", post_r)):
                split_rows.append(
                    {
                        "segment": label,
                        "n_days": len(sub),
                        "annualized_sharpe": self._annualized_sharpe(sub),
                        "total_return": self._total_return(sub),
                    }
                )
        else:
            split_rows.append(
                {
                    "segment": "full_window",
                    "n_days": len(cand_res.returns),
                    "annualized_sharpe": self._annualized_sharpe(cand_res.returns),
                    "total_return": self._total_return(cand_res.returns),
                }
            )

        # Fallback rates & audit summaries
        fallback_rates: dict[str, float] = {}
        audit_summaries: dict[str, dict[str, Any]] = {}
        for k_name, k_ctx in contexts.items():
            summ = k_ctx.get_ledger().summary()
            fallback_rates[k_name] = float(summ.get("fallback_rate", 0.0))
            audit_summaries[k_name] = summ

        # TradeLens cost decomposition across 4 AUM tiers
        tradelens = TradeLensCostAccountant().evaluate(
            agent_result=cand_res,
            market_returns=ew_market_returns,
            base_selection_result=comp_res.results.get("NoNews_Control"),
            ledger=cand_ctx.get_ledger(),
        )

        # CBS diagnostic if half-spread is provided
        cbs_diag: CBSDiagnostic | None = None
        if self.half_spread_bps is not None:
            no_news_ret = self._total_return(comp_res.results["NoNews_Control"].returns)
            imp_bps = (self._total_return(cand_res.returns) - no_news_ret) * 10_000.0
            cbs_diag = CBSThresholdEvaluator().evaluate(
                expected_improvement_bps=imp_bps,
                half_spread_bps=self.half_spread_bps,
            )

        mc_null: MonteCarloNullResult | None = None
        if self.monte_carlo_draws > 0:
            mc_null = MonteCarloNullEvaluator(n_draws=self.monte_carlo_draws).evaluate(
                data, observed_returns=cand_res.returns
            )

        # Stamp candidate BacktestResult.metadata
        cand_res.metadata["agent_audit"] = {
            "ledger": audit_summaries[self.candidate_name],
            "usage": cand_ctx.usage_snapshot(),
            "contamination": asdict(contamination),
            "fallback_rates": fallback_rates,
        }
        cand_res.metadata["agent_trace"] = cand_ctx.trace
        cand_res.metadata["tradelens_table"] = tradelens.aum_tier_table.copy()
        cand_res.metadata["tradelens_decomposition"] = {
            "p_sys_return": tradelens.p_sys_return,
            "p_asset_return": tradelens.p_asset_return,
            "p_timing_return": tradelens.p_timing_return,
            "gross_total_return": tradelens.gross_total_return,
            "llm_cost_usd": float(
                audit_summaries[self.candidate_name].get("cost_usd", 0.0)
            ),
        }

        return AgentBenchmarkReport(
            comparison=comp_res,
            candidate_name=self.candidate_name,
            multi_sample_sharpes=tuple(sample_sharpes),
            sharpe_mean=sharpe_mean,
            sharpe_sem=sharpe_sem,
            return_mean=ret_mean,
            return_sem=ret_sem,
            sharpe_diff_tests=holm_diffs,
            contamination=contamination,
            cutoff_split_table=pd.DataFrame(split_rows),
            fallback_rates=fallback_rates,
            tradelens=tradelens,
            cbs_diagnostic=cbs_diag,
            monte_carlo_null=mc_null,
            audit_summaries=audit_summaries,
        )


__all__ = [
    "AgentBenchmarkReport",
    "AgentBenchmarkSuite",
    "StrategyFactory",
    "run_agent_backtest",
]

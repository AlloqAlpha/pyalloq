"""Autonomous code evolution loop with honest DSR trial accounting & PBO/CPCV promotion."""

from __future__ import annotations

import datetime as dt
import hashlib
import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Literal

import numpy as np
import pandas as pd
from pyalloq_backtest.arena import ArenaEntry
from pyalloq_backtest.benchmark import BacktestTracker
from pyalloq_backtest.costs import BaseCostModel, FlatBpsCostModel
from pyalloq_backtest.engine import WalkForwardEngine
from pyalloq_backtest.metrics import compute_deflated_sharpe_ratio
from pyalloq_backtest.overfitting import CPCVSplitter, PBOEvaluator
from pyalloq_backtest.splitters import BaseWindowSplitter, RollingWindowSplitter
from pyalloq_core.data import MarketData
from pyalloq_core.interfaces import BaseAllocator, BaseCovarianceEstimator
from pyalloq_core.pipeline import StrategyPipeline
from pyalloq_core.results import BacktestResult

from pyalloq_agents.context import AgentRunContext
from pyalloq_agents.evaluation.baselines import (
    EqualWeightBaseline,
    SimpleEmpiricalCovEstimator,
)
from pyalloq_agents.evolution.ast_guard import (
    ASTSafetyReport,
    ast_structural_similarity,
)
from pyalloq_agents.evolution.sandbox import BaseCodeSandbox, SubprocessSandbox
from pyalloq_agents.evolution.schemas import CodeCandidateProposal
from pyalloq_agents.evolution.wrappers import (
    SandboxedAllocator,
    SandboxedReturnEstimator,
)
from pyalloq_agents.models.base import BaseModelAdapter
from pyalloq_agents.models.coerce import ModelLike, as_model_adapter
from pyalloq_agents.prompts.registry import EVOLUTION_MUTATE, EVOLUTION_PROPOSE
from pyalloq_agents.schemas.ips import IPSConstraintSchema


@dataclass(frozen=True, slots=True)
class PromotionPolicy:
    """Strict Walk-Forward, CPCV, PBO, DSR, and AST novelty promotion thresholds."""

    min_sharpe_uplift: float = 0.0
    min_cpcv_median_sharpe: float = -0.25
    min_cpcv_p10_sharpe: float = -1.5
    max_pbo: float = 0.45
    min_dsr: float = 0.50
    max_ast_similarity: float = 0.85


@dataclass(frozen=True)
class CandidateEvaluation:
    """Evaluated evolutionary candidate record with safety, CPCV, PBO, and DSR metrics."""

    name: str
    generation: int
    target_track: Literal["alpha", "weights"]
    hypothesis: str
    python_source: str
    source_sha256: str
    ast_report: ASTSafetyReport
    parent_name: str | None
    wf_sharpe: float
    wf_total_return: float
    cpcv_median_sharpe: float
    cpcv_p10_sharpe: float
    pbo: float
    dsr: float
    promoted: bool
    rejection_reasons: tuple[str, ...] = ()
    backtest_result: BacktestResult | None = field(default=None, repr=False)


@dataclass
class EvolutionReport:
    """Aggregate report returned by :class:`EvolutionEngine.run`."""

    baseline_sharpe: float
    evaluations: list[CandidateEvaluation]
    promoted: list[CandidateEvaluation]
    total_trials_recorded: int
    rejected_unsafe_count: int
    rejected_duplicate_count: int

    def export_promoted(self, output_dir: str | Path) -> list[Path]:
        """Persist each promoted candidate as audited ``.py`` + ``.json`` artifacts."""
        out = Path(output_dir)
        out.mkdir(parents=True, exist_ok=True)
        paths: list[Path] = []
        for idx, cand in enumerate(self.promoted):
            slug = "".join(
                c if c.isalnum() or c == "_" else "_" for c in cand.name
            ).strip("_")
            base = f"{idx:02d}_{slug or 'candidate'}"
            py_path = out / f"{base}.py"
            json_path = out / f"{base}.provenance.json"
            py_path.write_text(cand.python_source, encoding="utf-8")
            meta = {
                "name": cand.name,
                "generation": cand.generation,
                "target_track": cand.target_track,
                "hypothesis": cand.hypothesis,
                "source_sha256": cand.source_sha256,
                "parent_name": cand.parent_name,
                "ast_report": asdict(cand.ast_report),
                "wf_sharpe": cand.wf_sharpe,
                "wf_total_return": cand.wf_total_return,
                "cpcv_median_sharpe": cand.cpcv_median_sharpe,
                "cpcv_p10_sharpe": cand.cpcv_p10_sharpe,
                "pbo": cand.pbo,
                "dsr": cand.dsr,
                "exported_at_utc": dt.datetime.now(dt.UTC).isoformat(),
            }
            json_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")
            paths.extend([py_path, json_path])
        return paths


class EvolutionEngine:
    """LLM-driven autonomous code evolution evaluated against Walk-Forward, CPCV & PBO/DSR."""

    def __init__(
        self,
        model: ModelLike,
        *,
        target_track: Literal["alpha", "weights"] = "alpha",
        base_allocator: BaseAllocator | None = None,
        cov_estimator: BaseCovarianceEstimator | None = None,
        ips_schema: IPSConstraintSchema | None = None,
        sandbox: BaseCodeSandbox | None = None,
        promotion_policy: PromotionPolicy | None = None,
        context: AgentRunContext | None = None,
        splitter: BaseWindowSplitter | None = None,
        cost_model: BaseCostModel | None = None,
        rebalance_freq: str = "ME",
        population_size: int = 3,
        n_generations: int = 2,
        cpcv_n_groups: int = 4,
        cpcv_k_test: int = 1,
        cpcv_max_paths: int = 8,
        base_seed: int = 42,
    ) -> None:
        self.adapter: BaseModelAdapter = as_model_adapter(model)
        self.target_track: Literal["alpha", "weights"] = target_track
        self.base_allocator: BaseAllocator = base_allocator or EqualWeightBaseline()
        self.cov_estimator: BaseCovarianceEstimator = (
            cov_estimator or SimpleEmpiricalCovEstimator()
        )
        self.ips_schema = ips_schema or IPSConstraintSchema()
        self.sandbox: BaseCodeSandbox = sandbox or SubprocessSandbox()
        self.promotion_policy = promotion_policy or PromotionPolicy()
        self.context = context or AgentRunContext()
        self.splitter = splitter or RollingWindowSplitter(lookback_window=90)
        self.cost_model = cost_model or FlatBpsCostModel(bps=10.0)
        self.rebalance_freq = rebalance_freq
        self.population_size = max(1, int(population_size))
        self.n_generations = max(1, int(n_generations))
        self.cpcv_n_groups = max(3, int(cpcv_n_groups))
        self.cpcv_k_test = max(1, int(cpcv_k_test))
        self.cpcv_max_paths = max(2, int(cpcv_max_paths))
        self.base_seed = int(base_seed)

    @staticmethod
    def _annualized_sharpe(returns: pd.Series) -> float:
        clean = returns.dropna().to_numpy(dtype=np.float64)
        if len(clean) < 2:
            return 0.0
        sd = float(np.std(clean, ddof=1))
        if sd <= 1e-12:
            return 0.0
        return float(float(np.mean(clean)) / sd * float(np.sqrt(252.0)))

    def _build_pipeline(self, proposal: CodeCandidateProposal) -> StrategyPipeline:
        if proposal.target_track == "weights":
            alloc: BaseAllocator = SandboxedAllocator(
                proposal.python_source,
                name=proposal.name,
                ips_schema=self.ips_schema,
                sandbox=self.sandbox,
            )
            ret_est = SandboxedReturnEstimator(
                "import numpy as np\ndef compute_alpha(prices, features):\n    return prices.pct_change().dropna().mean()\n",
                sandbox=self.sandbox,
            )
            return StrategyPipeline(
                allocator=alloc,
                returns_estimator=ret_est,
                cov_estimator=self.cov_estimator,
            )

        alpha_est = SandboxedReturnEstimator(
            proposal.python_source,
            name=proposal.name,
            sandbox=self.sandbox,
        )
        return StrategyPipeline(
            allocator=self.base_allocator,
            returns_estimator=alpha_est,
            cov_estimator=self.cov_estimator,
        )

    def to_arena_entry(
        self, candidate: CandidateEvaluation, *, name: str | None = None
    ) -> ArenaEntry:
        """Convert a promoted candidate into a plug-and-play :class:`ArenaEntry`."""
        prop = CodeCandidateProposal(
            name=candidate.name,
            target_track=candidate.target_track,
            hypothesis=candidate.hypothesis,
            python_source=candidate.python_source,
        )
        return ArenaEntry(
            name=name or candidate.name,
            category="evolved",
            strategy=lambda: self._build_pipeline(prop),
            metadata={
                "source_sha256": candidate.source_sha256,
                "wf_sharpe": candidate.wf_sharpe,
                "pbo": candidate.pbo,
                "dsr": candidate.dsr,
            },
        )

    def _propose_candidate(
        self,
        *,
        generation: int,
        idx: int,
        best_parent: CandidateEvaluation | None,
    ) -> CodeCandidateProposal:
        assets_str = "multi-asset universe"
        if best_parent is None:
            tmpl = EVOLUTION_PROPOSE
            prompt = tmpl.render_user(
                target_track=self.target_track,
                assets=assets_str,
                generation=generation,
                candidate_index=idx,
            )
        else:
            tmpl = EVOLUTION_MUTATE
            prompt = tmpl.render_user(
                target_track=self.target_track,
                parent_name=best_parent.name,
                parent_sharpe=f"{best_parent.wf_sharpe:.3f}",
                parent_pbo=f"{best_parent.pbo:.3f}",
                parent_source=best_parent.python_source,
                generation=generation,
                candidate_index=idx,
            )
        resp = self.adapter.generate_structured(
            prompt,
            CodeCandidateProposal,
            system_prompt=tmpl.system,
            temperature=0.3,
            seed=self.base_seed + generation * 100 + idx,
            metadata={
                "target_track": self.target_track,
                "generation": generation,
                "sample_index": generation * 10 + idx,
            },
        )
        self.context.trace.record_audit(
            decision_time=None,
            component="EvolutionEngine",
            input_tokens=resp.usage.input_tokens,
            output_tokens=resp.usage.output_tokens,
            cost_usd=0.0,
            cache_hit=resp.cache_hit,
        )
        return resp.output

    def run(self, data: MarketData) -> EvolutionReport:
        """Execute multi-generation code evolution with strict anti-overfitting promotion gates."""
        # Baseline benchmark (non-trial reference)
        base_pipe = StrategyPipeline(
            allocator=self.base_allocator,
            returns_estimator=SandboxedReturnEstimator(
                "def compute_alpha(prices, features):\n    return prices.pct_change().dropna().mean()\n",
                sandbox=self.sandbox,
            ),
            cov_estimator=self.cov_estimator,
        )
        base_engine = WalkForwardEngine(
            pipeline=base_pipe,
            splitter=self.splitter,
            cost_model=self.cost_model,
            rebalance_freq=self.rebalance_freq,
            track_trial=False,
        )
        base_res = base_engine.run(data)
        baseline_sharpe = self._annualized_sharpe(base_res.returns)

        evaluations: list[CandidateEvaluation] = []
        accepted_sources: list[str] = []
        unsafe_count = 0
        dup_count = 0

        cpcv_splitter = CPCVSplitter(
            n_groups=self.cpcv_n_groups,
            k_test_groups=self.cpcv_k_test,
            max_paths=self.cpcv_max_paths,
        )
        pbo_eval = PBOEvaluator(n_partitions=max(4, self.cpcv_n_groups))

        best_parent: CandidateEvaluation | None = None

        with BacktestTracker.session(reset=True, restore_on_exit=True) as tracker:
            for gen in range(self.n_generations):
                for idx in range(self.population_size):
                    proposal = self._propose_candidate(
                        generation=gen, idx=idx, best_parent=best_parent
                    )
                    req_fn = (
                        "compute_weights"
                        if proposal.target_track == "weights"
                        else "compute_alpha"
                    )
                    ast_rep = self.sandbox.ast_validator.validate(
                        proposal.python_source, required_function=req_fn
                    )
                    src_hash = hashlib.sha256(
                        proposal.python_source.encode("utf-8")
                    ).hexdigest()

                    if not ast_rep.is_safe:
                        unsafe_count += 1
                        evaluations.append(
                            CandidateEvaluation(
                                name=proposal.name,
                                generation=gen,
                                target_track=proposal.target_track,
                                hypothesis=proposal.hypothesis,
                                python_source=proposal.python_source,
                                source_sha256=src_hash,
                                ast_report=ast_rep,
                                parent_name=best_parent.name if best_parent else None,
                                wf_sharpe=float("-inf"),
                                wf_total_return=0.0,
                                cpcv_median_sharpe=float("-inf"),
                                cpcv_p10_sharpe=float("-inf"),
                                pbo=1.0,
                                dsr=0.0,
                                promoted=False,
                                rejection_reasons=("unsafe_ast",),
                            )
                        )
                        continue

                    max_sim = max(
                        (
                            ast_structural_similarity(proposal.python_source, prev)
                            for prev in accepted_sources
                        ),
                        default=0.0,
                    )
                    if max_sim > self.promotion_policy.max_ast_similarity:
                        dup_count += 1
                        evaluations.append(
                            CandidateEvaluation(
                                name=proposal.name,
                                generation=gen,
                                target_track=proposal.target_track,
                                hypothesis=proposal.hypothesis,
                                python_source=proposal.python_source,
                                source_sha256=src_hash,
                                ast_report=ast_rep,
                                parent_name=best_parent.name if best_parent else None,
                                wf_sharpe=float("-inf"),
                                wf_total_return=0.0,
                                cpcv_median_sharpe=float("-inf"),
                                cpcv_p10_sharpe=float("-inf"),
                                pbo=1.0,
                                dsr=0.0,
                                promoted=False,
                                rejection_reasons=(f"ast_duplicate({max_sim:.2f})",),
                            )
                        )
                        continue

                    accepted_sources.append(proposal.python_source)
                    cand_pipe = self._build_pipeline(proposal)
                    # Honest DSR trial tracking across EVERY evaluated candidate
                    wf_engine = WalkForwardEngine(
                        pipeline=cand_pipe,
                        splitter=self.splitter,
                        cost_model=self.cost_model,
                        rebalance_freq=self.rebalance_freq,
                        track_trial=True,
                    )
                    wf_res = wf_engine.run(data)
                    wf_sharpe = self._annualized_sharpe(wf_res.returns)
                    wf_vals = wf_res.returns.dropna().to_numpy(dtype=np.float64)
                    wf_ret = (
                        float(np.prod(1.0 + wf_vals) - 1.0) if len(wf_vals) else 0.0
                    )

                    cpcv_res = cpcv_splitter.scramble_timelines(wf_res)
                    pbo_res = pbo_eval.evaluate_benchmark(wf_res, cpcv_res)
                    cpcv_med = float(cpcv_res.sharpe_ratios.median())
                    cpcv_p10 = float(cpcv_res.sharpe_ratios.quantile(0.10))

                    # Cumulative tracker DSR across all evaluated candidates so far
                    cpcv_var = float(cpcv_res.sharpe_ratios.var(ddof=1))
                    dsr_val, _sr0 = compute_deflated_sharpe_ratio(
                        wf_res.returns.dropna(),
                        n_trials=max(1, tracker.n_trials),
                        sharpe_variance=max(0.01, cpcv_var),
                    )
                    dsr = float(dsr_val)

                    reasons: list[str] = []
                    pol = self.promotion_policy
                    if wf_sharpe - baseline_sharpe < pol.min_sharpe_uplift:
                        reasons.append("below_min_sharpe_uplift")
                    if cpcv_med < pol.min_cpcv_median_sharpe:
                        reasons.append("below_min_cpcv_median_sharpe")
                    if cpcv_p10 < pol.min_cpcv_p10_sharpe:
                        reasons.append("below_min_cpcv_p10_sharpe")
                    if float(pbo_res.pbo) > pol.max_pbo:
                        reasons.append("above_max_pbo")
                    if dsr < pol.min_dsr:
                        reasons.append("below_min_dsr")

                    ev = CandidateEvaluation(
                        name=proposal.name,
                        generation=gen,
                        target_track=proposal.target_track,
                        hypothesis=proposal.hypothesis,
                        python_source=proposal.python_source,
                        source_sha256=src_hash,
                        ast_report=ast_rep,
                        parent_name=best_parent.name if best_parent else None,
                        wf_sharpe=wf_sharpe,
                        wf_total_return=wf_ret,
                        cpcv_median_sharpe=cpcv_med,
                        cpcv_p10_sharpe=cpcv_p10,
                        pbo=float(pbo_res.pbo),
                        dsr=float(dsr),
                        promoted=(len(reasons) == 0),
                        rejection_reasons=tuple(reasons),
                        backtest_result=wf_res,
                    )
                    evaluations.append(ev)

                valid = [e for e in evaluations if e.wf_sharpe > float("-inf")]
                if valid:
                    best_parent = max(valid, key=lambda e: e.wf_sharpe)

            total_trials = int(tracker.n_trials)

        promoted = [e for e in evaluations if e.promoted]
        return EvolutionReport(
            baseline_sharpe=baseline_sharpe,
            evaluations=evaluations,
            promoted=promoted,
            total_trials_recorded=total_trials,
            rejected_unsafe_count=unsafe_count,
            rejected_duplicate_count=dup_count,
        )


__all__ = [
    "CandidateEvaluation",
    "EvolutionEngine",
    "EvolutionReport",
    "PromotionPolicy",
]

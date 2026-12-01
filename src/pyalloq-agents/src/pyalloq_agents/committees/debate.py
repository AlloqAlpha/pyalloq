"""Anti-sycophancy bounded debate finite state machine and BL view bridge."""

from __future__ import annotations

import json
import warnings
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any, Literal

import numpy as np
import pandas as pd
from pyalloq_core.data import MarketData
from pyalloq_core.interfaces import BaseViewGenerator

from pyalloq_agents._runtime import gather_bounded
from pyalloq_agents.context import AgentRunContext
from pyalloq_agents.errors import FallbackReason
from pyalloq_agents.evaluation.costs import CostEstimate, build_cost_estimate
from pyalloq_agents.models._invoke import (
    ainvoke_structured,
    invoke_structured_sync,
    record_fallback,
)
from pyalloq_agents.models.base import BaseModelAdapter
from pyalloq_agents.models.coerce import ModelLike, as_model_adapter
from pyalloq_agents.models.fallback import assert_heterogeneous_families
from pyalloq_agents.pit.gate import FrozenSnapshot, PiTContextGate
from pyalloq_agents.prompts.base import PromptTemplate
from pyalloq_agents.prompts.registry import (
    DEBATE_ANALYST,
    DEBATE_CONTRADICTION_RETENTION,
    DEBATE_CRITIQUE,
)
from pyalloq_agents.schemas.debate import AnalystProposal, DebateRoundSummary


@dataclass(frozen=True, slots=True)
class SpecialistSpec:
    """Configuration for a single specialist role inside :class:`BoundedDebateGraph`."""

    role: str
    model: ModelLike
    role_focus: str = "fundamental and quantitative risk-adjusted outlook"
    is_risk_or_adversarial: bool = False


@dataclass(frozen=True, slots=True)
class DebateResult:
    """Complete auditable output from :class:`BoundedDebateGraph`."""

    final_proposals: tuple[AnalystProposal, ...]
    round0_proposals: tuple[AnalystProposal, ...]
    rounds: tuple[DebateRoundSummary, ...]
    initial_jsd: float
    final_jsd: float
    sycophancy_detected: bool
    reverted_to_round0: bool
    snapshot_hash: str


def compute_multi_agent_jsd(
    proposals: Sequence[AnalystProposal],
    assets: Sequence[str],
) -> float:
    """Compute mean per-asset multi-agent Jensen-Shannon Divergence in ``[0, ln K]``.

    Given :math:`K` valid proposals each emitting categorical directional distributions
    :math:`p_k \\in \\Delta^3` over ``{bearish, neutral, bullish}`` for asset :math:`i`:

    .. math::
        \\operatorname{JSD}(p_1, \\dots, p_K)
        = H\\left(\\frac{1}{K}\\sum_{k=1}^K p_k\\right)
        - \\frac{1}{K}\\sum_{k=1}^K H(p_k)
    """
    active_props = [p for p in proposals if not p.abstain and p.distributions]
    if len(active_props) < 2 or not assets:
        return 0.0

    # Map (proposal_idx, ticker) -> simplex vector (3,)
    prop_maps: list[dict[str, np.ndarray]] = []
    for prop in active_props:
        t_map: dict[str, np.ndarray] = {}
        for d in prop.distributions:
            t_map[d.ticker] = np.array(d.normalized_probs(), dtype=np.float64)
        prop_maps.append(t_map)

    jsd_vals: list[float] = []
    for ticker in assets:
        vecs = [m[ticker] for m in prop_maps if ticker in m]
        if len(vecs) < 2:
            continue
        mat = np.vstack(vecs)  # (K, 3)
        mat = np.clip(mat, 1e-12, 1.0)
        mat = mat / np.sum(mat, axis=1, keepdims=True)
        mean_dist = np.mean(mat, axis=0)
        h_mean = -float(np.sum(mean_dist * np.log(mean_dist)))
        h_ind = -np.sum(mat * np.log(mat), axis=1)
        jsd = max(0.0, h_mean - float(np.mean(h_ind)))
        jsd_vals.append(jsd)

    return float(np.mean(jsd_vals)) if jsd_vals else 0.0


class BoundedDebateGraph:
    """Strictly bounded anti-sycophancy debate finite state machine.

    Implements Huang et al. (Stanford 2026, arXiv:2609.29701), Miyazaki et al.
    (2026, arXiv:2602.23330), and Ang et al. (2026):
      1. **IndependentAnalysisNode**: Parallel Round-0 specialists with zero peer
         visibility consuming pre-computed quantitative features.
      2. **BoundedCritiqueNode**: At most ``max_rounds <= 2`` structured proposal
         exchanges across heterogeneous model families (supports optional
         ``AdversarialDiversifier`` role and optional ``sector_peer_stage``).
      3. **JSDConvergenceGateNode**: Zero-LLM pure-Python Jensen-Shannon Divergence
         monitor detecting sycophancy collapse and enforcing either
         ``contradiction_prompt`` or ``revert_round0``.
      4. **ConsensusTranslatorNode**: Produces final validated proposals ready for
         deterministic portfolio solvers.
    """

    def __init__(
        self,
        specialists: Sequence[SpecialistSpec],
        *,
        context: AgentRunContext | None = None,
        max_rounds: int = 1,
        jsd_retention_floor: float = 0.50,
        min_absolute_jsd: float = 0.01,
        on_collapse: Literal[
            "contradiction_prompt", "revert_round0"
        ] = "contradiction_prompt",
        include_adversarial_diversifier: bool = False,
        sector_peer_stage: bool = False,
        analyst_prompt: PromptTemplate | None = None,
        critique_prompt: PromptTemplate | None = None,
        contradiction_prompt: PromptTemplate | None = None,
        base_seed: int = 42,
    ) -> None:
        if len(specialists) < 2:
            raise ValueError("BoundedDebateGraph requires at least 2 specialists.")
        if max_rounds < 0 or max_rounds > 2:
            raise ValueError(
                "max_rounds must be in [0, 2] to prevent sycophantic convergence."
            )

        specs = list(specialists)
        if include_adversarial_diversifier and not any(
            "adversarial" in s.role.lower() for s in specs
        ):
            specs.append(
                SpecialistSpec(
                    role="AdversarialDiversifier",
                    model=specs[-1].model,
                    role_focus="challenge consensus concentration and highlight tail risks",
                    is_risk_or_adversarial=True,
                )
            )

        if len(specs) > 4:
            warnings.warn(
                f"BoundedDebateGraph configured with {len(specs)} specialists (>4); "
                "empirical ablations (Huang et al. 2026; Miyazaki et al. 2026) show "
                "larger committees often dilute Sharpe.",
                UserWarning,
                stacklevel=2,
            )
        n_risk = sum(1 for s in specs if s.is_risk_or_adversarial)
        if n_risk > 2:
            warnings.warn(
                f"BoundedDebateGraph configured with {n_risk} risk/adversarial specialists (>2); "
                "Huang et al. (2026) found adding a 3rd risk agent collapsed JSD Sharpe gains.",
                UserWarning,
                stacklevel=2,
            )

        self.specialists = specs
        self.adapters: list[BaseModelAdapter] = [
            as_model_adapter(s.model) for s in specs
        ]
        self.context = context or AgentRunContext()
        assert_heterogeneous_families(
            self.adapters,
            strict=self.context.fallback.strict,
            context_label="BoundedDebateGraph",
        )
        self.max_rounds = int(max_rounds)
        self.jsd_retention_floor = float(np.clip(jsd_retention_floor, 0.0, 1.0))
        self.min_absolute_jsd = float(max(0.0, min_absolute_jsd))
        self.on_collapse: Literal["contradiction_prompt", "revert_round0"] = on_collapse
        self.sector_peer_stage = bool(sector_peer_stage)
        self.analyst_prompt = analyst_prompt or DEBATE_ANALYST
        self.critique_prompt = critique_prompt or DEBATE_CRITIQUE
        self.contradiction_prompt = (
            contradiction_prompt or DEBATE_CONTRADICTION_RETENTION
        )
        self.base_seed = int(base_seed)

    def estimate_cost(self, data: MarketData, *, n_rebalances: int = 1) -> CostEstimate:
        """Estimate pre-flight call count, tokens, and USD spend."""
        k = len(self.specialists)
        calls_per_reb = k * (1 + self.max_rounds)
        return build_cost_estimate(
            calls=calls_per_reb * max(1, int(n_rebalances)),
            avg_input_tokens=550,
            avg_output_tokens=220,
            model_ids=[a.model_id for a in self.adapters],
            pricing=self.context.pricing,
            component="BoundedDebateGraph",
        )

    def reset(self) -> None:
        """Reset transient state (debate FSM is stateless across runs)."""

    @staticmethod
    def _neutral_proposal(role: str, assets: Sequence[str]) -> AnalystProposal:
        return AnalystProposal(
            role=role,
            distributions=[],
            confidence=0.0,
            abstain=True,
            rationale="Abstained fallback.",
        )

    @staticmethod
    def _compact_proposal_json(prop: AnalystProposal) -> str:
        return json.dumps(
            {
                "role": prop.role,
                "abstain": prop.abstain,
                "confidence": prop.confidence,
                "distributions": [d.model_dump() for d in prop.distributions],
                "contradictory_evidence": prop.contradictory_evidence,
            },
            separators=(",", ":"),
        )

    def _run_independent_sync(self, snapshot: FrozenSnapshot) -> list[AnalystProposal]:
        assets = list(snapshot.active_assets)
        ctx_str = snapshot.to_prompt_context()
        if self.sector_peer_stage:
            ctx_str = f"STAGE: SECTOR_PEER_COMPARISON_ENABLED\n{ctx_str}"

        proposals: list[AnalystProposal] = []
        for idx, (spec, adapter) in enumerate(
            zip(self.specialists, self.adapters, strict=True)
        ):
            prompt = self.analyst_prompt.render_user(
                role=spec.role,
                role_focus=spec.role_focus,
                assets=", ".join(assets),
                context=ctx_str,
            )
            resp = invoke_structured_sync(
                adapter=adapter,
                context=self.context,
                prompt_template=self.analyst_prompt,
                user_prompt=prompt,
                output_schema=AnalystProposal,
                snapshot=snapshot,
                component="BoundedDebateGraph",
                seed=self.base_seed + idx,
                sample_index=idx,
                role=spec.role,
                extra_metadata={"role": spec.role},
            )
            if resp is None:
                proposals.append(self._neutral_proposal(spec.role, assets))
            else:
                proposals.append(resp.output)
        return proposals

    async def _arun_independent(
        self, snapshot: FrozenSnapshot
    ) -> list[AnalystProposal]:
        assets = list(snapshot.active_assets)
        ctx_str = snapshot.to_prompt_context()
        if self.sector_peer_stage:
            ctx_str = f"STAGE: SECTOR_PEER_COMPARISON_ENABLED\n{ctx_str}"

        async def _one(
            idx: int, spec: SpecialistSpec, adapter: BaseModelAdapter
        ) -> AnalystProposal:
            prompt = self.analyst_prompt.render_user(
                role=spec.role,
                role_focus=spec.role_focus,
                assets=", ".join(assets),
                context=ctx_str,
            )
            resp = await ainvoke_structured(
                adapter=adapter,
                context=self.context,
                prompt_template=self.analyst_prompt,
                user_prompt=prompt,
                output_schema=AnalystProposal,
                snapshot=snapshot,
                component="BoundedDebateGraph",
                seed=self.base_seed + idx,
                sample_index=idx,
                role=spec.role,
                extra_metadata={"role": spec.role},
            )
            return (
                resp.output
                if resp is not None
                else self._neutral_proposal(spec.role, assets)
            )

        return await gather_bounded(
            [
                _one(i, spec, ad)
                for i, (spec, ad) in enumerate(
                    zip(self.specialists, self.adapters, strict=True)
                )
            ],
            max_concurrency=self.context.max_concurrency,
        )

    def _run_critique_round_sync(
        self,
        snapshot: FrozenSnapshot,
        current: list[AnalystProposal],
        round_idx: int,
    ) -> list[AnalystProposal]:
        ctx_str = snapshot.to_prompt_context()
        revised: list[AnalystProposal] = []
        for idx, (spec, adapter, own) in enumerate(
            zip(self.specialists, self.adapters, current, strict=True)
        ):
            peers = [
                self._compact_proposal_json(p)
                for j, p in enumerate(current)
                if j != idx
            ]
            prompt = self.critique_prompt.render_user(
                role=spec.role,
                round_index=round_idx,
                own_proposal=self._compact_proposal_json(own),
                peer_proposals="\n".join(peers),
                context=ctx_str,
            )
            resp = invoke_structured_sync(
                adapter=adapter,
                context=self.context,
                prompt_template=self.critique_prompt,
                user_prompt=prompt,
                output_schema=AnalystProposal,
                snapshot=snapshot,
                component="BoundedDebateGraph",
                seed=self.base_seed + 100 * round_idx + idx,
                sample_index=100 * round_idx + idx,
                role=spec.role,
                extra_metadata={"role": spec.role},
            )
            revised.append(resp.output if resp is not None else own)
        return revised

    async def _arun_critique_round(
        self,
        snapshot: FrozenSnapshot,
        current: list[AnalystProposal],
        round_idx: int,
    ) -> list[AnalystProposal]:
        ctx_str = snapshot.to_prompt_context()

        async def _one(
            idx: int,
            spec: SpecialistSpec,
            adapter: BaseModelAdapter,
            own: AnalystProposal,
        ) -> AnalystProposal:
            peers = [
                self._compact_proposal_json(p)
                for j, p in enumerate(current)
                if j != idx
            ]
            prompt = self.critique_prompt.render_user(
                role=spec.role,
                round_index=round_idx,
                own_proposal=self._compact_proposal_json(own),
                peer_proposals="\n".join(peers),
                context=ctx_str,
            )
            resp = await ainvoke_structured(
                adapter=adapter,
                context=self.context,
                prompt_template=self.critique_prompt,
                user_prompt=prompt,
                output_schema=AnalystProposal,
                snapshot=snapshot,
                component="BoundedDebateGraph",
                seed=self.base_seed + 100 * round_idx + idx,
                sample_index=100 * round_idx + idx,
                role=spec.role,
                extra_metadata={"role": spec.role},
            )
            return resp.output if resp is not None else own

        return await gather_bounded(
            [
                _one(i, spec, ad, own)
                for i, (spec, ad, own) in enumerate(
                    zip(self.specialists, self.adapters, current, strict=True)
                )
            ],
            max_concurrency=self.context.max_concurrency,
        )

    def _run_contradiction_sync(
        self,
        snapshot: FrozenSnapshot,
        round0: list[AnalystProposal],
        collapsed: list[AnalystProposal],
    ) -> list[AnalystProposal]:
        ctx_str = snapshot.to_prompt_context()
        out: list[AnalystProposal] = []
        for idx, (spec, adapter, r0, cur) in enumerate(
            zip(self.specialists, self.adapters, round0, collapsed, strict=True)
        ):
            prompt = self.contradiction_prompt.render_user(
                role=spec.role,
                round0_proposal=self._compact_proposal_json(r0),
                current_proposal=self._compact_proposal_json(cur),
                context=ctx_str,
            )
            resp = invoke_structured_sync(
                adapter=adapter,
                context=self.context,
                prompt_template=self.contradiction_prompt,
                user_prompt=prompt,
                output_schema=AnalystProposal,
                snapshot=snapshot,
                component="BoundedDebateGraph",
                seed=self.base_seed + 900 + idx,
                sample_index=900 + idx,
                role=f"{spec.role}_contradiction",
                extra_metadata={"role": spec.role},
            )
            out.append(resp.output if resp is not None else r0)
        return out

    async def _arun_contradiction(
        self,
        snapshot: FrozenSnapshot,
        round0: list[AnalystProposal],
        collapsed: list[AnalystProposal],
    ) -> list[AnalystProposal]:
        ctx_str = snapshot.to_prompt_context()

        async def _one(
            idx: int,
            spec: SpecialistSpec,
            adapter: BaseModelAdapter,
            r0: AnalystProposal,
            cur: AnalystProposal,
        ) -> AnalystProposal:
            prompt = self.contradiction_prompt.render_user(
                role=spec.role,
                round0_proposal=self._compact_proposal_json(r0),
                current_proposal=self._compact_proposal_json(cur),
                context=ctx_str,
            )
            resp = await ainvoke_structured(
                adapter=adapter,
                context=self.context,
                prompt_template=self.contradiction_prompt,
                user_prompt=prompt,
                output_schema=AnalystProposal,
                snapshot=snapshot,
                component="BoundedDebateGraph",
                seed=self.base_seed + 900 + idx,
                sample_index=900 + idx,
                role=f"{spec.role}_contradiction",
                extra_metadata={"role": spec.role},
            )
            return resp.output if resp is not None else r0

        return await gather_bounded(
            [
                _one(i, spec, ad, r0, cur)
                for i, (spec, ad, r0, cur) in enumerate(
                    zip(self.specialists, self.adapters, round0, collapsed, strict=True)
                )
            ],
            max_concurrency=self.context.max_concurrency,
        )

    def _is_collapsed(self, jsd_val: float, jsd_0: float) -> bool:
        if jsd_0 <= 1e-8:
            return False
        return (jsd_val < self.jsd_retention_floor * jsd_0) or (
            jsd_val < self.min_absolute_jsd
        )

    def run(self, data: MarketData) -> DebateResult:
        """Synchronously execute the bounded debate finite state machine."""
        gate = self.context.gate or PiTContextGate(clock=self.context.clock)
        snapshot = gate.freeze(data, strict=self.context.fallback.strict)
        assets = list(snapshot.active_assets)

        round0 = self._run_independent_sync(snapshot)
        jsd_0 = compute_multi_agent_jsd(round0, assets)
        rounds: list[DebateRoundSummary] = [
            DebateRoundSummary(
                round_index=0,
                jsd_value=jsd_0,
                initial_jsd=jsd_0,
                sycophancy_triggered=False,
                action_taken="independent_round0",
                proposals=round0,
            )
        ]

        current = round0
        reverted = False
        sycophancy = False
        final_jsd = jsd_0

        for r_idx in range(1, self.max_rounds + 1):
            revised = self._run_critique_round_sync(snapshot, current, r_idx)
            jsd_r = compute_multi_agent_jsd(revised, assets)
            if self._is_collapsed(jsd_r, jsd_0):
                sycophancy = True
                record_fallback(
                    context=self.context,
                    component="BoundedDebateGraph",
                    model_id="committee",
                    model_family="heterogeneous",
                    snapshot_hash=snapshot.snapshot_hash,
                    prompt_template=self.critique_prompt,
                    reason=FallbackReason.SYCOPHANCY_COLLAPSE,
                    detail=f"Round {r_idx} JSD={jsd_r:.4f} < floor (JSD0={jsd_0:.4f}).",
                )
                if self.on_collapse == "contradiction_prompt":
                    retried = self._run_contradiction_sync(snapshot, round0, revised)
                    jsd_retry = compute_multi_agent_jsd(retried, assets)
                    if not self._is_collapsed(jsd_retry, jsd_0):
                        current = retried
                        final_jsd = jsd_retry
                        rounds.append(
                            DebateRoundSummary(
                                round_index=r_idx,
                                jsd_value=jsd_retry,
                                initial_jsd=jsd_0,
                                sycophancy_triggered=True,
                                action_taken="contradiction_prompt_recovered",
                                proposals=retried,
                            )
                        )
                        continue
                # Revert cleanly to Round-0 independent priors
                current = round0
                reverted = True
                final_jsd = jsd_0
                rounds.append(
                    DebateRoundSummary(
                        round_index=r_idx,
                        jsd_value=jsd_r,
                        initial_jsd=jsd_0,
                        sycophancy_triggered=True,
                        action_taken="reverted_to_round0",
                        proposals=round0,
                    )
                )
                break

            current = revised
            final_jsd = jsd_r
            rounds.append(
                DebateRoundSummary(
                    round_index=r_idx,
                    jsd_value=jsd_r,
                    initial_jsd=jsd_0,
                    sycophancy_triggered=False,
                    action_taken="accepted",
                    proposals=revised,
                )
            )

        self.context.trace.record_debate(
            decision_time=snapshot.decision_time_utc,
            initial_jsd=jsd_0,
            final_jsd=final_jsd,
            round_jsds=tuple(r.jsd_value for r in rounds),
            rounds_run=len(rounds),
            sycophancy_collapsed=sycophancy,
            specialist_roles=tuple(s.role for s in self.specialists),
        )
        return DebateResult(
            final_proposals=tuple(current),
            round0_proposals=tuple(round0),
            rounds=tuple(rounds),
            initial_jsd=jsd_0,
            final_jsd=final_jsd,
            sycophancy_detected=sycophancy,
            reverted_to_round0=reverted,
            snapshot_hash=snapshot.snapshot_hash,
        )

    async def arun(self, data: MarketData) -> DebateResult:
        """Async counterpart to :meth:`run`."""
        gate = self.context.gate or PiTContextGate(clock=self.context.clock)
        snapshot = gate.freeze(data, strict=self.context.fallback.strict)
        assets = list(snapshot.active_assets)

        round0 = await self._arun_independent(snapshot)
        jsd_0 = compute_multi_agent_jsd(round0, assets)
        rounds: list[DebateRoundSummary] = [
            DebateRoundSummary(
                round_index=0,
                jsd_value=jsd_0,
                initial_jsd=jsd_0,
                sycophancy_triggered=False,
                action_taken="independent_round0",
                proposals=round0,
            )
        ]

        current = round0
        reverted = False
        sycophancy = False
        final_jsd = jsd_0

        for r_idx in range(1, self.max_rounds + 1):
            revised = await self._arun_critique_round(snapshot, current, r_idx)
            jsd_r = compute_multi_agent_jsd(revised, assets)
            if self._is_collapsed(jsd_r, jsd_0):
                sycophancy = True
                record_fallback(
                    context=self.context,
                    component="BoundedDebateGraph",
                    model_id="committee",
                    model_family="heterogeneous",
                    snapshot_hash=snapshot.snapshot_hash,
                    prompt_template=self.critique_prompt,
                    reason=FallbackReason.SYCOPHANCY_COLLAPSE,
                    detail=f"Round {r_idx} JSD={jsd_r:.4f} < floor (JSD0={jsd_0:.4f}).",
                )
                if self.on_collapse == "contradiction_prompt":
                    retried = await self._arun_contradiction(snapshot, round0, revised)
                    jsd_retry = compute_multi_agent_jsd(retried, assets)
                    if not self._is_collapsed(jsd_retry, jsd_0):
                        current = retried
                        final_jsd = jsd_retry
                        rounds.append(
                            DebateRoundSummary(
                                round_index=r_idx,
                                jsd_value=jsd_retry,
                                initial_jsd=jsd_0,
                                sycophancy_triggered=True,
                                action_taken="contradiction_prompt_recovered",
                                proposals=retried,
                            )
                        )
                        continue
                current = round0
                reverted = True
                final_jsd = jsd_0
                rounds.append(
                    DebateRoundSummary(
                        round_index=r_idx,
                        jsd_value=jsd_r,
                        initial_jsd=jsd_0,
                        sycophancy_triggered=True,
                        action_taken="reverted_to_round0",
                        proposals=round0,
                    )
                )
                break

            current = revised
            final_jsd = jsd_r
            rounds.append(
                DebateRoundSummary(
                    round_index=r_idx,
                    jsd_value=jsd_r,
                    initial_jsd=jsd_0,
                    sycophancy_triggered=False,
                    action_taken="accepted",
                    proposals=revised,
                )
            )

        self.context.trace.record_debate(
            decision_time=snapshot.decision_time_utc,
            initial_jsd=jsd_0,
            final_jsd=final_jsd,
            round_jsds=tuple(r.jsd_value for r in rounds),
            rounds_run=len(rounds),
            sycophancy_collapsed=sycophancy,
            specialist_roles=tuple(s.role for s in self.specialists),
        )
        return DebateResult(
            final_proposals=tuple(current),
            round0_proposals=tuple(round0),
            rounds=tuple(rounds),
            initial_jsd=jsd_0,
            final_jsd=final_jsd,
            sycophancy_detected=sycophancy,
            reverted_to_round0=reverted,
            snapshot_hash=snapshot.snapshot_hash,
        )


class DebateViewGenerator(BaseViewGenerator):
    """Bridges :class:`BoundedDebateGraph` directly into ``BlackLittermanEstimator``."""

    def __init__(
        self,
        debate_graph: BoundedDebateGraph,
        *,
        omega_floor: float = 1e-4,
        risk_aversion: float = 2.5,
    ) -> None:
        self.debate_graph = debate_graph
        self.omega_floor = float(max(1e-8, omega_floor))
        self.risk_aversion = float(max(0.1, risk_aversion))
        self.last_debate_result_: DebateResult | None = None

    def estimate_cost(self, data: MarketData, *, n_rebalances: int = 1) -> CostEstimate:
        """Delegate cost estimation to the underlying debate graph."""
        return self.debate_graph.estimate_cost(data, n_rebalances=n_rebalances)

    def reset(self) -> None:
        """Reset transient debate state."""
        self.last_debate_result_ = None
        self.debate_graph.reset()

    def _result_to_views(
        self, data: MarketData, res: DebateResult
    ) -> tuple[pd.DataFrame, pd.Series, pd.DataFrame]:
        assets = list(data.prices.columns)
        by_asset: dict[str, list[float]] = {a: [] for a in assets}
        for prop in res.final_proposals:
            if prop.abstain:
                continue
            for d in prop.distributions:
                if d.ticker in by_asset:
                    by_asset[d.ticker].append(float(d.expected_return))

        valid = [a for a in assets if by_asset[a]]
        if not valid:
            rets = data.prices.pct_change().dropna()
            cov = (
                rets.cov()
                .reindex(index=assets, columns=assets)
                .fillna(0.0)
                .to_numpy(dtype=np.float64)
                * 252.0
                if len(rets) >= 2
                else 0.04 * np.eye(len(assets))
            )
            w_eq = np.full(len(assets), 1.0 / max(1, len(assets)))
            pi = self.risk_aversion * (cov @ w_eq)
            return (
                pd.DataFrame(np.eye(len(assets)), index=assets, columns=assets),
                pd.Series(pi, index=assets, name="expected_returns"),
                pd.DataFrame(1e4 * np.eye(len(assets)), index=assets, columns=assets),
            )

        q_vals = [float(np.mean(by_asset[a])) for a in valid]
        om_diag = [
            max(self.omega_floor, float(np.var(by_asset[a], ddof=1)))
            if len(by_asset[a]) > 1
            else 0.02
            for a in valid
        ]
        p_arr = np.zeros((len(valid), len(assets)), dtype=np.float64)
        pos = {a: i for i, a in enumerate(assets)}
        for r_i, a in enumerate(valid):
            p_arr[r_i, pos[a]] = 1.0

        return (
            pd.DataFrame(p_arr, index=valid, columns=assets),
            pd.Series(q_vals, index=valid, name="expected_returns"),
            pd.DataFrame(np.diag(om_diag), index=valid, columns=valid),
        )

    def generate(
        self, data: MarketData, **kwargs: Any
    ) -> tuple[pd.DataFrame, pd.Series, pd.DataFrame]:
        """Synchronously run debate and emit ``(P, Q, Omega)`` views."""
        res = self.debate_graph.run(data)
        self.last_debate_result_ = res
        return self._result_to_views(data, res)

    async def agenerate(
        self, data: MarketData, **kwargs: Any
    ) -> tuple[pd.DataFrame, pd.Series, pd.DataFrame]:
        """Async counterpart to :meth:`generate`."""
        res = await self.debate_graph.arun(data)
        self.last_debate_result_ = res
        return self._result_to_views(data, res)


__all__ = [
    "BoundedDebateGraph",
    "DebateResult",
    "DebateViewGenerator",
    "SpecialistSpec",
    "compute_multi_agent_jsd",
]

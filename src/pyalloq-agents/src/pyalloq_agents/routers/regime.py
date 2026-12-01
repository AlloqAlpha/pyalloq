"""Tempered Bayesian Markov regime filter and Belief-at-Risk (Dixon, 2026)."""

from __future__ import annotations

import numpy as np
import pandas as pd
from pyalloq_core.data import MarketData
from pyalloq_core.interfaces import BaseRegimeDetector
from pyalloq_core.results import RegimeState

from pyalloq_agents.context import AgentRunContext
from pyalloq_agents.evaluation.costs import CostEstimate, build_cost_estimate
from pyalloq_agents.models._invoke import ainvoke_structured, invoke_structured_sync
from pyalloq_agents.models.base import BaseModelAdapter
from pyalloq_agents.models.coerce import ModelLike, as_model_adapter
from pyalloq_agents.pit.cache import ReplayCache
from pyalloq_agents.pit.gate import FrozenSnapshot, PiTContextGate
from pyalloq_agents.prompts.base import PromptTemplate
from pyalloq_agents.prompts.registry import REGIME_EVIDENCE
from pyalloq_agents.schemas.regime import RegimeEvidence


class BayesianLLMRegimeDetector(BaseRegimeDetector):
    """Tempered Bayesian Markov state filter with epistemic Belief-at-Risk.

    Implements Dixon (2026, arXiv:2606.15473):
      - Evolves a quantitative Markov transition prior across history (either via
        a plugged-in ``prior_detector: BaseRegimeDetector`` or a built-in pure-NumPy
        volatility/return regime filter).
      - Queries the LLM **sparsely** (only on the latest decision timestamp, and
        cached per snapshot/document hash) for noisy regime likelihoods.
      - Updates the latest posterior via ``p_post propto p_prior * p_llm^eta``
        where ``tempering_eta in [0, 1]`` (``eta = 0`` mathematically reverts to
        the pure quantitative Markov prior).
      - Computes epistemic ``belief_at_risk >= 0`` separating epistemic belief
        instability from realized market volatility.
    """

    def __init__(
        self,
        model: ModelLike,
        *,
        context: AgentRunContext | None = None,
        n_regimes: int = 3,
        tempering_eta: float = 0.35,
        prior_detector: BaseRegimeDetector | None = None,
        persistence: float = 0.92,
        prompt_template: PromptTemplate | None = None,
        base_seed: int = 42,
    ) -> None:
        if not (0.0 <= tempering_eta <= 1.0):
            raise ValueError("tempering_eta must be in [0.0, 1.0].")
        self.adapter: BaseModelAdapter = as_model_adapter(model)
        self.context = context or AgentRunContext()
        self.n_regimes = max(2, int(n_regimes))
        self.tempering_eta = float(tempering_eta)
        self.prior_detector = prior_detector
        self.persistence = float(np.clip(persistence, 0.50, 0.995))
        self.prompt_template = prompt_template or REGIME_EVIDENCE
        self.base_seed = int(base_seed)

        self.is_fitted: bool = False
        self._centroids_mu: np.ndarray | None = None
        self._centroids_vol: np.ndarray | None = None
        self._transition_mat: np.ndarray = self._build_transition_matrix()
        self._evidence_cache: dict[str, RegimeEvidence] = {}

    def _build_transition_matrix(self) -> np.ndarray:
        k = self.n_regimes
        off = (1.0 - self.persistence) / float(k - 1)
        mat = np.full((k, k), off, dtype=np.float64)
        np.fill_diagonal(mat, self.persistence)
        return mat

    def estimate_cost(
        self, data: MarketData | None = None, *, n_rebalances: int = 1
    ) -> CostEstimate:
        """Estimate pre-flight cost (at most 1 sparse LLM call per rebalance)."""
        calls = 0 if self.tempering_eta == 0.0 else max(1, int(n_rebalances))
        return build_cost_estimate(
            calls=calls,
            avg_input_tokens=340,
            avg_output_tokens=90,
            model_ids=[self.adapter.model_id],
            pricing=self.context.pricing,
            component="BayesianLLMRegimeDetector",
            notes="Sparse querying: at most 1 call at decision time, never T calls over history.",
        )

    def reset(self) -> None:
        """Reset fitted state and sparse evidence cache."""
        self.is_fitted = False
        self._centroids_mu = None
        self._centroids_vol = None
        self._evidence_cache.clear()

    def fit(self, data: MarketData) -> BayesianLLMRegimeDetector:
        """Fit the underlying quantitative Markov transition prior."""
        if self.prior_detector is not None:
            self.prior_detector.fit(data)
            self.is_fitted = True
            return self

        rets = data.prices.pct_change().dropna()
        port_r = (
            rets.mean(axis=1).to_numpy(dtype=np.float64)
            if not rets.empty
            else np.zeros(10)
        )
        roll_vol = (
            pd.Series(port_r)
            .rolling(10, min_periods=2)
            .std()
            .bfill()
            .fillna(0.01)
            .to_numpy(dtype=np.float64)
        )
        quantiles = np.linspace(0.15, 0.85, self.n_regimes)
        self._centroids_vol = np.quantile(roll_vol, quantiles)
        self._centroids_mu = np.linspace(
            float(np.quantile(port_r, 0.75)),
            float(np.quantile(port_r, 0.25)),
            self.n_regimes,
        )
        self._transition_mat = self._build_transition_matrix()
        self.is_fitted = True
        return self

    def _quantitative_prior_state(
        self, data: MarketData, *, refit: bool
    ) -> RegimeState:
        if self.prior_detector is not None:
            return self.prior_detector.detect(data, refit=refit)

        if (
            refit
            or not self.is_fitted
            or self._centroids_vol is None
            or self._centroids_mu is None
        ):
            self.fit(data)
        assert self._centroids_vol is not None and self._centroids_mu is not None

        rets = data.prices.pct_change().dropna()
        if rets.empty:
            idx = data.prices.index
            probs = np.full(
                (len(idx), self.n_regimes), 1.0 / self.n_regimes, dtype=np.float64
            )
            cols = [f"regime_{k}" for k in range(self.n_regimes)]
            return RegimeState(
                probs=pd.DataFrame(probs, index=idx, columns=cols),
                hard_state=pd.Series(0, index=idx, dtype=int),
                confidence=pd.Series(1.0 / self.n_regimes, index=idx, dtype=float),
            )

        port_r = rets.mean(axis=1).to_numpy(dtype=np.float64)
        roll_vol = (
            pd.Series(port_r)
            .rolling(10, min_periods=2)
            .std()
            .bfill()
            .fillna(0.01)
            .to_numpy(dtype=np.float64)
        )
        vol_scale = max(float(np.std(roll_vol)), 1e-4)
        mu_scale = max(float(np.std(port_r)), 1e-4)

        t_len = len(port_r)
        k = self.n_regimes
        probs = np.zeros((t_len, k), dtype=np.float64)
        p_curr = np.full(k, 1.0 / k, dtype=np.float64)
        for t in range(t_len):
            p_pred = p_curr @ self._transition_mat
            dist_sq = ((roll_vol[t] - self._centroids_vol) / vol_scale) ** 2 + 0.5 * (
                (port_r[t] - self._centroids_mu) / mu_scale
            ) ** 2
            lik = np.exp(-0.5 * np.clip(dist_sq, 0.0, 40.0))
            unnorm = p_pred * np.maximum(lik, 1e-12)
            p_curr = unnorm / np.sum(unnorm)
            probs[t] = p_curr

        cols = [f"regime_{i}" for i in range(k)]
        hard = np.argmax(probs, axis=1).astype(int)
        conf = np.max(probs, axis=1)
        return RegimeState(
            probs=pd.DataFrame(probs, index=rets.index, columns=cols),
            hard_state=pd.Series(hard, index=rets.index, name="hard_state"),
            confidence=pd.Series(conf, index=rets.index, name="confidence"),
        )

    def _get_cached_evidence(self, snapshot: FrozenSnapshot) -> RegimeEvidence | None:
        key = ReplayCache.build_document_key(
            doc_hash=snapshot.snapshot_hash,
            task=f"regime_k{self.n_regimes}",
            model_id=self.adapter.model_id,
            prompt_version=self.prompt_template.version,
        )
        if key in self._evidence_cache:
            return self._evidence_cache[key]
        if self.context.cache is not None:
            cached = self.context.cache.get_document_extraction(key, RegimeEvidence)
            if cached is not None:
                self._evidence_cache[key] = cached
                return cached
        return None

    def _put_cached_evidence(
        self, snapshot: FrozenSnapshot, ev: RegimeEvidence
    ) -> None:
        key = ReplayCache.build_document_key(
            doc_hash=snapshot.snapshot_hash,
            task=f"regime_k{self.n_regimes}",
            model_id=self.adapter.model_id,
            prompt_version=self.prompt_template.version,
        )
        self._evidence_cache[key] = ev
        if self.context.cache is not None:
            self.context.cache.put_document_extraction(
                doc_key=key,
                doc_hash=snapshot.snapshot_hash,
                task=f"regime_k{self.n_regimes}",
                model_id=self.adapter.model_id,
                prompt_version=self.prompt_template.version,
                output=ev,
            )

    @staticmethod
    def _compute_belief_at_risk(
        p_prior: np.ndarray, p_llm: np.ndarray, p_post: np.ndarray, eta: float
    ) -> float:
        """Compute epistemic Belief-at-Risk via symmetric divergence & spread."""
        if eta <= 0.0:
            return 0.0
        p1 = np.clip(p_prior, 1e-9, 1.0)
        p2 = np.clip(p_llm, 1e-9, 1.0)
        p1 /= np.sum(p1)
        p2 /= np.sum(p2)
        m = 0.5 * (p1 + p2)
        jsd = 0.5 * (
            float(np.sum(p1 * np.log(p1 / m))) + float(np.sum(p2 * np.log(p2 / m)))
        )
        entropy_post = -float(np.sum(p_post * np.log(np.clip(p_post, 1e-9, 1.0))))
        return float(max(0.0, eta * jsd + 0.25 * eta * entropy_post))

    def _fuse_posterior(
        self,
        prior_state: RegimeState,
        evidence: RegimeEvidence | None,
    ) -> RegimeState:
        probs_df = prior_state.probs.copy()
        if (
            probs_df.empty
            or self.tempering_eta == 0.0
            or evidence is None
            or evidence.abstain
        ):
            meta = dict(prior_state.metadata)
            meta.setdefault("belief_at_risk", 0.0)
            meta["tempering_eta"] = self.tempering_eta
            return RegimeState(
                probs=probs_df,
                hard_state=prior_state.hard_state,
                confidence=prior_state.confidence,
                feature_weights=prior_state.feature_weights,
                regime_centroids=prior_state.regime_centroids,
                metadata=meta,
            )

        p_prior = probs_df.iloc[-1].to_numpy(dtype=np.float64)
        k = len(p_prior)
        llm_raw = np.array(evidence.normalized_probs()[:k], dtype=np.float64)
        if len(llm_raw) < k:
            llm_raw = np.pad(llm_raw, (0, k - len(llm_raw)), constant_values=1e-3)
            llm_raw /= np.sum(llm_raw)

        # Tempered Bayesian update on latest decision step
        lik = np.power(np.maximum(llm_raw, 1e-8), self.tempering_eta)
        p_post = np.maximum(p_prior, 1e-8) * lik
        p_post /= np.sum(p_post)

        bar = self._compute_belief_at_risk(p_prior, llm_raw, p_post, self.tempering_eta)
        probs_df.iloc[-1] = p_post
        hard_ser = prior_state.hard_state.copy()
        hard_ser.iloc[-1] = int(np.argmax(p_post))
        conf_ser = prior_state.confidence.copy()
        conf_ser.iloc[-1] = float(np.max(p_post))

        meta = dict(prior_state.metadata)
        meta["belief_at_risk"] = bar
        meta["tempering_eta"] = self.tempering_eta
        meta["llm_regime_probs"] = [float(x) for x in llm_raw]
        dec_ts = probs_df.index[-1] if not probs_df.empty else None
        hard_val = int(np.argmax(p_post))
        self.context.trace.record_regime(
            decision_time=dec_ts,
            regime_probs=tuple(float(x) for x in p_post),
            prior_probs=tuple(float(x) for x in p_prior),
            belief_at_risk=bar,
            tempering_eta=self.tempering_eta,
            hard_state=hard_val,
        )
        return RegimeState(
            probs=probs_df,
            hard_state=hard_ser,
            confidence=conf_ser,
            feature_weights=prior_state.feature_weights,
            regime_centroids=prior_state.regime_centroids,
            metadata=meta,
        )

    def detect(self, data: MarketData, refit: bool = True) -> RegimeState:
        """Detect latent market regimes with sparse tempered LLM Bayesian fusion."""
        prior_state = self._quantitative_prior_state(data, refit=refit)
        if self.tempering_eta == 0.0:
            return self._fuse_posterior(prior_state, None)

        gate = self.context.gate or PiTContextGate(clock=self.context.clock)
        snapshot = gate.freeze(data, strict=self.context.fallback.strict)
        ev = self._get_cached_evidence(snapshot)
        if ev is None:
            prompt = self.prompt_template.render_user(
                n_regimes=self.n_regimes,
                last_regime=self.n_regimes - 1,
                context=snapshot.to_prompt_context(),
            )
            resp = invoke_structured_sync(
                adapter=self.adapter,
                context=self.context,
                prompt_template=self.prompt_template,
                user_prompt=prompt,
                output_schema=RegimeEvidence,
                snapshot=snapshot,
                component="BayesianLLMRegimeDetector",
                seed=self.base_seed,
                extra_metadata={"n_regimes": self.n_regimes},
            )
            if resp is not None:
                ev = resp.output
                self._put_cached_evidence(snapshot, ev)

        return self._fuse_posterior(prior_state, ev)

    async def adetect(self, data: MarketData, refit: bool = True) -> RegimeState:
        """Async counterpart to :meth:`detect`."""
        prior_state = self._quantitative_prior_state(data, refit=refit)
        if self.tempering_eta == 0.0:
            return self._fuse_posterior(prior_state, None)

        gate = self.context.gate or PiTContextGate(clock=self.context.clock)
        snapshot = gate.freeze(data, strict=self.context.fallback.strict)
        ev = self._get_cached_evidence(snapshot)
        if ev is None:
            prompt = self.prompt_template.render_user(
                n_regimes=self.n_regimes,
                last_regime=self.n_regimes - 1,
                context=snapshot.to_prompt_context(),
            )
            resp = await ainvoke_structured(
                adapter=self.adapter,
                context=self.context,
                prompt_template=self.prompt_template,
                user_prompt=prompt,
                output_schema=RegimeEvidence,
                snapshot=snapshot,
                component="BayesianLLMRegimeDetector",
                seed=self.base_seed,
                extra_metadata={"n_regimes": self.n_regimes},
            )
            if resp is not None:
                ev = resp.output
                self._put_cached_evidence(snapshot, ev)

        return self._fuse_posterior(prior_state, ev)


__all__ = ["BayesianLLMRegimeDetector"]

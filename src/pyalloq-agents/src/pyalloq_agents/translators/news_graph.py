"""News-derived dynamic covariance estimator (Chen, Chin & Fan, JFDS Fall 2026)."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from typing import Any

import numpy as np
import pandas as pd
from pyalloq_core.data import MarketData
from pyalloq_core.interfaces import BaseCovarianceEstimator

from pyalloq_agents._runtime import gather_bounded
from pyalloq_agents.context import AgentRunContext
from pyalloq_agents.errors import AgentError
from pyalloq_agents.evaluation.costs import CostEstimate, build_cost_estimate
from pyalloq_agents.evaluation.sanitizer import PromptInjectionSanitizer
from pyalloq_agents.models._invoke import record_fallback
from pyalloq_agents.models.base import BaseModelAdapter
from pyalloq_agents.models.coerce import ModelLike, as_model_adapter
from pyalloq_agents.pit.cache import ReplayCache
from pyalloq_agents.pit.documents import TextDocument
from pyalloq_agents.pit.gate import FrozenSnapshot, PiTContextGate
from pyalloq_agents.prompts.base import PromptTemplate
from pyalloq_agents.prompts.registry import NEWS_GRAPH_EDGES
from pyalloq_agents.schemas.graph import CompanyRelationGraph

GNNRefinerFn = Callable[[np.ndarray, np.ndarray], np.ndarray]


def _nearest_psd(mat: np.ndarray, *, min_eig: float = 1e-8) -> np.ndarray:
    """Symmetric Higham / spectral nearest-PSD projection."""
    sym = 0.5 * (mat + mat.T)
    eigvals, eigvecs = np.linalg.eigh(sym)
    clipped = np.maximum(eigvals, min_eig)
    psd: np.ndarray = (eigvecs * clipped[None, :]) @ eigvecs.T
    psd = 0.5 * (psd + psd.T)
    return psd


class NewsGraphCovarianceEstimator(BaseCovarianceEstimator):
    """Forward-looking relational covariance estimator from PiT news graphs.

    Implements Chen, Chin & Fan (*JFDS* Fall 2026):
      1. Extracts intercompany links (``supplier``, ``customer``, ``competitor``,
         ``shared_event``) from visible PiT documents with **document-level caching**
         (at most 1 LLM call per unique document hash across an entire backtest).
      2. Exposes :meth:`extract_adjacency` so NCO clustering or Set Transformer
         models can consume the dynamic adjacency matrix :math:`A^{(t)}`.
      3. Refines quantitative node features via normalized Laplacian graph diffusion
         ``(I - gamma * L_sym)^k X`` (pure NumPy/SciPy default; optional ``gnn_refiner``
         hook for PyTorch GNNs).
      4. Converts pairwise embedding cosine similarities into a volatility-scaled
         covariance matrix blended with empirical shrinkage and projected to PSD.
    """

    def __init__(
        self,
        model: ModelLike,
        *,
        context: AgentRunContext | None = None,
        diffusion_steps: int = 2,
        diffusion_gamma: float = 0.35,
        shrinkage_to_empirical: float = 0.35,
        annualization_factor: float = 252.0,
        gnn_refiner: GNNRefinerFn | None = None,
        prompt_template: PromptTemplate | None = None,
        base_seed: int = 42,
    ) -> None:
        self.adapter: BaseModelAdapter = as_model_adapter(model)
        self.context = context or AgentRunContext()
        self.diffusion_steps = max(1, int(diffusion_steps))
        self.diffusion_gamma = float(np.clip(diffusion_gamma, 0.0, 0.95))
        self.shrinkage_to_empirical = float(np.clip(shrinkage_to_empirical, 0.0, 1.0))
        self.annualization_factor = float(annualization_factor)
        self.gnn_refiner = gnn_refiner
        self.prompt_template = prompt_template or NEWS_GRAPH_EDGES
        self.base_seed = int(base_seed)
        self._in_memory_doc_cache: dict[str, CompanyRelationGraph] = {}
        self.last_adjacency_: pd.DataFrame | None = None

    def estimate_cost(self, data: MarketData, *, n_rebalances: int = 1) -> CostEstimate:
        """Estimate cost noting document-level cache limits calls to unique documents."""
        gate = self.context.gate or PiTContextGate(clock=self.context.clock)
        n_unique_docs = (
            max(1, len(gate.corpus)) if len(gate.corpus) > 0 else 20 * n_rebalances
        )
        return build_cost_estimate(
            calls=n_unique_docs,
            avg_input_tokens=240,
            avg_output_tokens=110,
            model_ids=[self.adapter.model_id],
            pricing=self.context.pricing,
            component="NewsGraphCovarianceEstimator",
            notes="Document-level cache extracts each unique document at most once.",
        )

    def reset(self) -> None:
        """Clear transient adjacency and in-memory document cache."""
        self._in_memory_doc_cache.clear()
        self.last_adjacency_ = None

    def _get_doc_cached(self, doc: TextDocument) -> CompanyRelationGraph | None:
        key = ReplayCache.build_document_key(
            doc_hash=doc.content_hash,
            task="news_graph_edges",
            model_id=self.adapter.model_id,
            prompt_version=self.prompt_template.version,
        )
        if key in self._in_memory_doc_cache:
            return self._in_memory_doc_cache[key]
        if self.context.cache is not None:
            cached = self.context.cache.get_document_extraction(
                key, CompanyRelationGraph
            )
            if cached is not None:
                self._in_memory_doc_cache[key] = cached
                return cached
        return None

    def _put_doc_cached(
        self, doc: TextDocument, graph: CompanyRelationGraph, usage: Any
    ) -> None:
        key = ReplayCache.build_document_key(
            doc_hash=doc.content_hash,
            task="news_graph_edges",
            model_id=self.adapter.model_id,
            prompt_version=self.prompt_template.version,
        )
        self._in_memory_doc_cache[key] = graph
        if self.context.cache is not None:
            self.context.cache.put_document_extraction(
                doc_key=key,
                doc_hash=doc.content_hash,
                task="news_graph_edges",
                model_id=self.adapter.model_id,
                prompt_version=self.prompt_template.version,
                output=graph,
                usage=usage,
            )

    def _extract_doc_sync(
        self, doc: TextDocument, assets: Sequence[str], snapshot: FrozenSnapshot
    ) -> CompanyRelationGraph:
        cached = self._get_doc_cached(doc)
        if cached is not None:
            return cached
        sanitizer = PromptInjectionSanitizer()
        framed, _ = sanitizer.frame_documents([doc])
        prompt = self.prompt_template.render_user(
            assets=", ".join(assets), document_xml=framed
        )
        try:
            self.context.check_before_request(component="NewsGraphCovarianceEstimator")
            resp = self.adapter.generate_structured(
                prompt,
                CompanyRelationGraph,
                system_prompt=self.prompt_template.system,
                temperature=0.0,
                seed=self.base_seed,
                metadata={"tickers": list(assets), "doc_id": doc.doc_id},
            )
            cost_usd = self.context.pricing.estimate_usd(
                resp.model_id, resp.usage.input_tokens, resp.usage.output_tokens
            )
            self.context.record_usage(
                input_tokens=resp.usage.input_tokens,
                output_tokens=resp.usage.output_tokens,
                cost_usd=cost_usd,
                component="NewsGraphCovarianceEstimator",
            )
            self.context.get_ledger().append(
                component="NewsGraphCovarianceEstimator",
                model_id=resp.model_id,
                model_family=resp.model_family,
                snapshot_hash=snapshot.snapshot_hash,
                prompt_name=self.prompt_template.name,
                prompt_version=self.prompt_template.version,
                prompt_hash=self.prompt_template.sha256,
                input_tokens=resp.usage.input_tokens,
                output_tokens=resp.usage.output_tokens,
                cost_usd=cost_usd,
            )
            self._put_doc_cached(doc, resp.output, resp.usage)
            return resp.output
        except AgentError as exc:
            record_fallback(
                context=self.context,
                component="NewsGraphCovarianceEstimator",
                model_id=self.adapter.model_id,
                model_family=self.adapter.model_family,
                snapshot_hash=snapshot.snapshot_hash,
                prompt_template=self.prompt_template,
                reason=exc.reason,
                detail=str(exc),
            )
            if self.context.fallback.strict:
                raise
            return CompanyRelationGraph(edges=[], abstain=True)

    async def _aextract_doc(
        self, doc: TextDocument, assets: Sequence[str], snapshot: FrozenSnapshot
    ) -> CompanyRelationGraph:
        cached = self._get_doc_cached(doc)
        if cached is not None:
            return cached
        sanitizer = PromptInjectionSanitizer()
        framed, _ = sanitizer.frame_documents([doc])
        prompt = self.prompt_template.render_user(
            assets=", ".join(assets), document_xml=framed
        )
        try:
            self.context.check_before_request(component="NewsGraphCovarianceEstimator")
            resp = await self.adapter.agenerate_structured(
                prompt,
                CompanyRelationGraph,
                system_prompt=self.prompt_template.system,
                temperature=0.0,
                seed=self.base_seed,
                metadata={"tickers": list(assets), "doc_id": doc.doc_id},
            )
            cost_usd = self.context.pricing.estimate_usd(
                resp.model_id, resp.usage.input_tokens, resp.usage.output_tokens
            )
            self.context.record_usage(
                input_tokens=resp.usage.input_tokens,
                output_tokens=resp.usage.output_tokens,
                cost_usd=cost_usd,
                component="NewsGraphCovarianceEstimator",
            )
            self.context.get_ledger().append(
                component="NewsGraphCovarianceEstimator",
                model_id=resp.model_id,
                model_family=resp.model_family,
                snapshot_hash=snapshot.snapshot_hash,
                prompt_name=self.prompt_template.name,
                prompt_version=self.prompt_template.version,
                prompt_hash=self.prompt_template.sha256,
                input_tokens=resp.usage.input_tokens,
                output_tokens=resp.usage.output_tokens,
                cost_usd=cost_usd,
            )
            self._put_doc_cached(doc, resp.output, resp.usage)
            return resp.output
        except AgentError as exc:
            record_fallback(
                context=self.context,
                component="NewsGraphCovarianceEstimator",
                model_id=self.adapter.model_id,
                model_family=self.adapter.model_family,
                snapshot_hash=snapshot.snapshot_hash,
                prompt_template=self.prompt_template,
                reason=exc.reason,
                detail=str(exc),
            )
            if self.context.fallback.strict:
                raise
            return CompanyRelationGraph(edges=[], abstain=True)

    @staticmethod
    def _assemble_adjacency(
        assets: Sequence[str], graphs: Sequence[CompanyRelationGraph]
    ) -> pd.DataFrame:
        n_assets = len(assets)
        pos = {t: i for i, t in enumerate(assets)}
        adj = np.zeros((n_assets, n_assets), dtype=np.float64)
        for g in graphs:
            if g.abstain:
                continue
            for edge in g.edges:
                i = pos.get(edge.source)
                j = pos.get(edge.target)
                if i is None or j is None or i == j:
                    continue
                w = float(edge.strength * edge.confidence)
                adj[i, j] += w
                adj[j, i] += w
        if np.max(adj) > 0.0:
            adj = adj / np.max(adj)
        np.fill_diagonal(adj, 0.0)
        return pd.DataFrame(adj, index=list(assets), columns=list(assets))

    def extract_adjacency(self, data: MarketData) -> pd.DataFrame:
        """Synchronously extract the symmetric ``N x N`` relational adjacency matrix ``A^(t)``."""
        gate = self.context.gate or PiTContextGate(clock=self.context.clock)
        snapshot = gate.freeze(data, strict=self.context.fallback.strict)
        assets = list(data.prices.columns)
        graphs = [
            self._extract_doc_sync(doc, assets, snapshot) for doc in snapshot.documents
        ]
        adj_df = self._assemble_adjacency(assets, graphs)
        self.last_adjacency_ = adj_df
        return adj_df

    async def aextract_adjacency(self, data: MarketData) -> pd.DataFrame:
        """Async counterpart to :meth:`extract_adjacency`."""
        gate = self.context.gate or PiTContextGate(clock=self.context.clock)
        snapshot = gate.freeze(data, strict=self.context.fallback.strict)
        assets = list(data.prices.columns)
        graphs = await gather_bounded(
            [self._aextract_doc(doc, assets, snapshot) for doc in snapshot.documents],
            max_concurrency=self.context.max_concurrency,
        )
        adj_df = self._assemble_adjacency(assets, graphs)
        self.last_adjacency_ = adj_df
        return adj_df

    def _covariance_from_adjacency(
        self, data: MarketData, adj_df: pd.DataFrame
    ) -> pd.DataFrame:
        assets = list(data.prices.columns)
        n_assets = len(assets)
        rets = data.prices.pct_change().dropna()
        if len(rets) >= 2:
            emp_cov = (
                rets.cov()
                .reindex(index=assets, columns=assets)
                .fillna(0.0)
                .to_numpy(dtype=np.float64)
                * self.annualization_factor
            )
            vols = np.sqrt(np.maximum(np.diag(emp_cov), 1e-6))
        else:
            emp_cov = 0.04 * np.eye(n_assets, dtype=np.float64)
            vols = np.full(n_assets, 0.20, dtype=np.float64)

        emp_cov = _nearest_psd(emp_cov)
        adj = (
            adj_df.reindex(index=assets, columns=assets)
            .fillna(0.0)
            .to_numpy(dtype=np.float64)
        )
        if float(np.sum(np.abs(adj))) <= 1e-12:
            return pd.DataFrame(emp_cov, index=assets, columns=assets)

        # Build quantitative node feature matrix X: (N, 4)
        ret_mat = rets.reindex(columns=assets).fillna(0.0).to_numpy(dtype=np.float64)
        mean_r = (
            np.mean(ret_mat, axis=0) * self.annualization_factor
            if len(ret_mat) > 0
            else np.zeros(n_assets)
        )
        mom_short = (
            np.mean(ret_mat[-21:], axis=0) * 21.0
            if len(ret_mat) >= 1
            else np.zeros(n_assets)
        )
        skew_proxy = (
            np.mean((ret_mat - np.mean(ret_mat, axis=0)) ** 3, axis=0)
            / np.maximum(np.std(ret_mat, axis=0) ** 3, 1e-6)
            if len(ret_mat) >= 4
            else np.zeros(n_assets)
        )
        x_raw = np.column_stack([vols, mean_r, mom_short, skew_proxy])
        col_std = np.maximum(np.std(x_raw, axis=0), 1e-6)
        x_norm = (x_raw - np.mean(x_raw, axis=0)) / col_std

        if self.gnn_refiner is not None:
            z = np.asarray(self.gnn_refiner(x_norm, adj), dtype=np.float64)
        else:
            # Normalized graph Laplacian diffusion: Z = (I - gamma * L_sym)^k X
            deg = np.sum(adj, axis=1)
            inv_sqrt = np.where(deg > 1e-12, 1.0 / np.sqrt(np.maximum(deg, 1e-12)), 0.0)
            d_inv = np.diag(inv_sqrt)
            l_sym = np.eye(n_assets, dtype=np.float64) - d_inv @ adj @ d_inv
            prop = np.eye(n_assets, dtype=np.float64) - self.diffusion_gamma * l_sym
            z = x_norm.copy()
            for _ in range(self.diffusion_steps):
                z = prop @ z

        norms = np.maximum(np.linalg.norm(z, axis=1, keepdims=True), 1e-8)
        z_unit = z / norms
        cos_sim = np.clip(z_unit @ z_unit.T, -0.99, 1.0)
        np.fill_diagonal(cos_sim, 1.0)

        graph_cov = np.outer(vols, vols) * cos_sim
        blended = (
            1.0 - self.shrinkage_to_empirical
        ) * graph_cov + self.shrinkage_to_empirical * emp_cov
        psd = _nearest_psd(blended)
        return pd.DataFrame(psd, index=assets, columns=assets)

    def estimate(self, data: MarketData, **kwargs: Any) -> pd.DataFrame:
        """Synchronously estimate the ``N x N`` relational PSD covariance matrix."""
        adj_df = self.extract_adjacency(data)
        return self._covariance_from_adjacency(data, adj_df)

    async def aestimate(self, data: MarketData, **kwargs: Any) -> pd.DataFrame:
        """Async counterpart to :meth:`estimate`."""
        adj_df = await self.aextract_adjacency(data)
        return self._covariance_from_adjacency(data, adj_df)


__all__ = ["GNNRefinerFn", "NewsGraphCovarianceEstimator"]

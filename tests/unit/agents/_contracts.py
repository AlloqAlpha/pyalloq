"""Reusable contract test mixins for BYOM model adapters and agent components."""

from __future__ import annotations

import asyncio
import pickle
from typing import Any

from pyalloq_agents.models.base import BaseModelAdapter
from pyalloq_agents.schemas.views import CalibratedViewSet
from pyalloq_core.data import MarketData


class ModelAdapterContractTests:
    """Shared invariant suite every :class:`BaseModelAdapter` must satisfy."""

    def make_adapter(self) -> BaseModelAdapter:
        raise NotImplementedError

    def test_contract_sync_and_async_structured(self) -> None:
        adapter = self.make_adapter()
        resp = adapter.generate_structured(
            '{"assets":["ALPHA","BETA"]}',
            CalibratedViewSet,
            metadata={"tickers": ["ALPHA", "BETA"]},
        )
        assert isinstance(resp.output, CalibratedViewSet)
        assert resp.model_id == adapter.model_id
        assert resp.provider == adapter.provider

        async_resp = asyncio.run(
            adapter.agenerate_structured(
                '{"assets":["ALPHA","BETA"]}',
                CalibratedViewSet,
                metadata={"tickers": ["ALPHA", "BETA"]},
            )
        )
        assert isinstance(async_resp.output, CalibratedViewSet)
        adapter.close()

    def test_contract_pickle_roundtrip(self) -> None:
        adapter = self.make_adapter()
        restored = pickle.loads(pickle.dumps(adapter))
        assert restored.model_id == adapter.model_id
        assert restored.provider == adapter.provider
        assert restored.model_family == adapter.model_family
        adapter.close()
        restored.close()


class AgentComponentContractTests:
    """Shared invariant suite for agentic translators, screeners, and routers."""

    def make_component(self) -> Any:
        raise NotImplementedError

    def make_market_data(self) -> MarketData:
        raise NotImplementedError

    def test_contract_estimate_cost_and_reset(self) -> None:
        comp = self.make_component()
        data = self.make_market_data()
        est = comp.estimate_cost(data, n_rebalances=2)
        assert est.calls >= 0
        assert est.input_tokens >= 0
        comp.reset()

    def test_contract_pickle_roundtrip(self) -> None:
        comp = self.make_component()
        restored = pickle.loads(pickle.dumps(comp))
        assert type(restored) is type(comp)

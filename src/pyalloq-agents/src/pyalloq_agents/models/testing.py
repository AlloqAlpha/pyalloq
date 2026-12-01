"""Deterministic, zero-network test adapters for offline testing and CI."""

from __future__ import annotations

import hashlib
import json
import time
from collections.abc import Callable
from typing import Any, TypeVar

import numpy as np
from pydantic import BaseModel

from pyalloq_agents.errors import FallbackReason, ProviderError, SchemaValidationError
from pyalloq_agents.models.base import (
    BaseModelAdapter,
    KnowledgeCutoff,
    ModelCapabilities,
    ModelResponse,
    TokenUsage,
)
from pyalloq_agents.schemas.debate import AnalystProposal, AssetDistribution
from pyalloq_agents.schemas.graph import CompanyRelationEdge, CompanyRelationGraph
from pyalloq_agents.schemas.ips import IPSConstraintPatch
from pyalloq_agents.schemas.regime import RegimeEvidence
from pyalloq_agents.schemas.screening import ScreeningDecision
from pyalloq_agents.schemas.views import AssetView, CalibratedViewSet, OrdinalRanking

T = TypeVar("T", bound=BaseModel)

HandlerFn = Callable[[str, type[BaseModel], dict[str, Any]], BaseModel]


def _extract_tickers_from_prompt(prompt: str) -> list[str]:
    """Extract sorted candidate ticker symbols mentioned in structured prompt JSON."""
    marker = '"assets"'
    idx = prompt.find(marker)
    if idx != -1:
        sub = prompt[idx : idx + 2000]
        lb = sub.find("[")
        rb = sub.find("]")
        if lb != -1 and rb > lb:
            try:
                parsed = json.loads(sub[lb : rb + 1])
                if isinstance(parsed, list) and all(isinstance(x, str) for x in parsed):
                    return [str(x) for x in parsed]
            except json.JSONDecodeError:
                pass
    # Fallback regex for uppercase ticker tokens in standard golden corpus
    import re

    tokens = re.findall(r"\b[A-Z]{2,5}\b", prompt)
    blacklist = {
        "JSON",
        "USD",
        "IPS",
        "UTC",
        "BL",
        "CAPM",
        "GMV",
        "JSD",
        "LLM",
        "SEC",
        "ETF",
        "GDP",
        "CPI",
        "FED",
    }
    seen: set[str] = set()
    out: list[str] = []
    for tok in tokens:
        if tok not in blacklist and tok not in seen:
            seen.add(tok)
            out.append(tok)
    return out[:25]


def _extract_doc_ids_from_prompt(prompt: str) -> list[str]:
    import re

    ids = re.findall(r'id="([^"]+)"', prompt)
    if ids:
        return list(dict.fromkeys(ids))
    ids_json = re.findall(r'"doc_id"\s*:\s*"([^"]+)"', prompt)
    return list(dict.fromkeys(ids_json))


def _sentiment_hint(prompt: str, ticker: str) -> float:
    """Compute a deterministic signal score from planted text markers for ``ticker``."""
    import re

    lower = prompt.lower()
    if "documents:" in lower:
        lower = lower.split("documents:", 1)[1]
    t_pat = re.compile(rf"\b{re.escape(ticker.lower())}\b")
    pos_words = (
        "beat",
        "upgrade",
        "surge",
        "strong",
        "growth",
        "bullish",
        "expand",
        "outperform",
    )
    neg_words = (
        "miss",
        "downgrade",
        "slump",
        "weak",
        "decline",
        "bearish",
        "cut",
        "underperform",
    )
    score = 0.0
    for clause in re.split(r"[.;\n]+", lower):
        if t_pat.search(clause):
            for pw in pos_words:
                if pw in clause:
                    score += 0.04
            for nw in neg_words:
                if nw in clause:
                    score -= 0.04
    return float(np.clip(score, -0.35, 0.35))


class DeterministicTestModel(BaseModelAdapter):
    """Seeded, zero-network adapter producing deterministic typed outputs.

    Automatically derives consistent signals from ``prompt`` text + ``seed`` +
    ``sample_index`` (via ``metadata``), supporting all PyAlloq schemas without
    requiring API keys or network access.
    """

    def __init__(
        self,
        *,
        model_id: str = "deterministic-test-v1",
        model_family: str = "synthetic",
        knowledge_cutoff: KnowledgeCutoff = None,
        seed: int = 42,
        bias: float = 0.0,
        noise_scale: float = 0.02,
        handler: HandlerFn | None = None,
        fail_with: FallbackReason | None = None,
        input_tokens_per_call: int = 120,
        output_tokens_per_call: int = 48,
    ) -> None:
        super().__init__(
            provider="deterministic_test",
            model_id=model_id,
            model_family=model_family,
            knowledge_cutoff=knowledge_cutoff,
            capabilities=ModelCapabilities(
                native_json_schema=True,
                json_object_mode=True,
                supports_seed=True,
                supports_logprobs=False,
            ),
        )
        self.default_seed = int(seed)
        self.bias = float(bias)
        self.noise_scale = float(noise_scale)
        self.handler = handler
        self.fail_with = fail_with
        self.input_tokens_per_call = int(input_tokens_per_call)
        self.output_tokens_per_call = int(output_tokens_per_call)
        self.call_count: int = 0

    def _synthesize(
        self,
        prompt: str,
        output_schema: type[T],
        *,
        seed: int | None,
        metadata: dict[str, Any] | None,
    ) -> T:
        meta = dict(metadata or {})
        if self.fail_with is not None:
            if self.fail_with == FallbackReason.TRUNCATED_OUTPUT:
                raise SchemaValidationError(
                    "Simulated truncation error.",
                    reason=FallbackReason.TRUNCATED_OUTPUT,
                    component=self.model_id,
                    retryable=True,
                )
            raise ProviderError(
                f"Simulated provider failure ({self.fail_with.value}).",
                reason=self.fail_with,
                component=self.model_id,
                retryable=True,
            )

        if self.handler is not None:
            res = self.handler(prompt, output_schema, meta)
            return output_schema.model_validate(res.model_dump())

        eff_seed = seed if seed is not None else self.default_seed
        sample_idx = int(meta.get("sample_index", 0))
        digest = hashlib.sha256(
            f"{eff_seed}:{sample_idx}:{self.model_id}:{prompt[:256]}".encode()
        ).digest()
        rng_seed = int.from_bytes(digest[:8], "big")
        rng = np.random.default_rng(rng_seed)

        tickers = meta.get("tickers") or _extract_tickers_from_prompt(prompt)
        if not tickers:
            tickers = ["ASSET_A", "ASSET_B", "ASSET_C"]
        cites = _extract_doc_ids_from_prompt(prompt)[:3]

        if output_schema is CalibratedViewSet:
            views: list[AssetView] = []
            for t in tickers:
                sig = _sentiment_hint(prompt, t) + self.bias
                noise = float(rng.normal(0.0, self.noise_scale))
                mu = float(np.clip(sig + noise, -0.50, 0.80))
                conf = float(np.clip(0.55 + abs(sig), 0.10, 0.95))
                views.append(
                    AssetView(
                        ticker=t,
                        expected_return=round(mu, 6),
                        confidence=round(conf, 4),
                        citation_ids=cites,
                        rationale=f"Deterministic signal {sig:+.3f} for {t}.",
                    )
                )
            return output_schema.model_validate({"views": views, "abstain": False})

        if output_schema is AssetView:
            t0 = str(tickers[0])
            sig = _sentiment_hint(prompt, t0) + self.bias
            mu = float(np.clip(sig + rng.normal(0.0, self.noise_scale), -0.50, 0.80))
            return output_schema.model_validate(
                {
                    "ticker": t0,
                    "expected_return": round(mu, 6),
                    "confidence": 0.65,
                    "citation_ids": cites,
                    "rationale": f"Deterministic view for {t0}.",
                }
            )

        if output_schema is OrdinalRanking:
            scored = [
                (
                    _sentiment_hint(prompt, t)
                    + self.bias
                    + float(rng.normal(0.0, self.noise_scale * 0.2)),
                    t,
                )
                for t in tickers
            ]
            scored.sort(key=lambda x: x[0], reverse=True)
            return output_schema.model_validate(
                {
                    "ranked_tickers": [t for _, t in scored],
                    "confidence": 0.70,
                    "citation_ids": cites,
                    "abstain": False,
                    "rationale": "Deterministic ordinal ranking.",
                }
            )

        if output_schema is ScreeningDecision:
            scored = [(_sentiment_hint(prompt, t) + self.bias, t) for t in tickers]
            scored.sort(key=lambda x: x[0], reverse=True)
            k = max(2, min(len(scored), max(2, len(scored) // 2)))
            selected = [t for _, t in scored[:k]]
            return output_schema.model_validate(
                {
                    "selected_tickers": selected,
                    "excluded_tickers": [t for _, t in scored[k:]],
                    "citation_ids": cites,
                    "abstain": False,
                    "rationale": "Deterministic rational-inattention screen.",
                }
            )

        if output_schema is CompanyRelationGraph:
            edges: list[CompanyRelationEdge] = []
            if len(tickers) >= 2:
                for i in range(len(tickers) - 1):
                    src, dst = tickers[i], tickers[i + 1]
                    edges.append(
                        CompanyRelationEdge(
                            source=src,
                            target=dst,
                            relation_type="competitor" if i % 2 == 0 else "supplier",
                            strength=0.65,
                            confidence=0.75,
                            citation_ids=cites,
                        )
                    )
            return output_schema.model_validate({"edges": edges, "abstain": False})

        if output_schema is AnalystProposal:
            role = str(meta.get("role", "analyst"))
            dists: list[AssetDistribution] = []
            for t in tickers:
                sig = _sentiment_hint(prompt, t) + self.bias
                if "bear" in role.lower() or "adversarial" in role.lower():
                    sig -= 0.05
                elif "bull" in role.lower():
                    sig += 0.05
                bull = float(
                    np.clip(
                        0.34 + 1.2 * sig + rng.normal(0.0, self.noise_scale), 0.05, 0.85
                    )
                )
                bear = float(
                    np.clip(
                        0.33 - 1.2 * sig + rng.normal(0.0, self.noise_scale), 0.05, 0.85
                    )
                )
                if bull + bear > 0.95:
                    scale = 0.95 / (bull + bear)
                    bull *= scale
                    bear *= scale
                neut = max(0.01, 1.0 - bull - bear)
                tot = bull + neut + bear
                dists.append(
                    AssetDistribution(
                        ticker=t,
                        bearish=round(bear / tot, 6),
                        neutral=round(neut / tot, 6),
                        bullish=round(bull / tot, 6),
                        expected_return=round(float(np.clip(sig, -0.4, 0.6)), 6),
                    )
                )
            return output_schema.model_validate(
                {
                    "role": role,
                    "distributions": dists,
                    "confidence": 0.72,
                    "abstain": False,
                    "citation_ids": cites,
                    "contradictory_evidence": [
                        "Macro rate uncertainty remains elevated."
                    ],
                    "rationale": f"Deterministic proposal from {role}.",
                }
            )

        if output_schema is RegimeEvidence:
            n_regimes = int(meta.get("n_regimes", 3))
            base = np.ones(n_regimes, dtype=np.float64)
            if (
                "bear" in prompt.lower()
                or "crisis" in prompt.lower()
                or "recession" in prompt.lower()
            ):
                base[-1] += 2.0
            elif "bull" in prompt.lower() or "expansion" in prompt.lower():
                base[0] += 2.0
            noise_vec = rng.uniform(0.0, 0.25, size=n_regimes)
            probs = (base + noise_vec) / np.sum(base + noise_vec)
            return output_schema.model_validate(
                {
                    "regime_probs": [round(float(p), 6) for p in probs],
                    "confidence": 0.70,
                    "abstain": False,
                    "citation_ids": cites,
                    "rationale": "Deterministic regime likelihood.",
                }
            )

        if output_schema is IPSConstraintPatch:
            return output_schema.model_validate(
                {
                    "max_annual_volatility": 0.25,
                    "max_asset_weight": 0.35,
                    "citation_ids": cites,
                    "rationale": "Deterministic defensive IPS tightening.",
                }
            )

        if output_schema.__name__ == "CodeCandidateProposal":
            target_track = str(meta.get("target_track", "alpha"))
            generation = int(meta.get("generation", 0))
            variant = (sample_idx + eff_seed) % 3
            lb = 5 + ((sample_idx * 7 + eff_seed) % 21)
            if target_track == "weights":
                if variant == 0:
                    src = (
                        "import numpy as np\n"
                        "import pandas as pd\n\n"
                        "def compute_weights(prices, cov, mu, features):\n"
                        f"    mom = prices.pct_change({lb}).iloc[-1].fillna(0.0)\n"
                        "    vol = cov.to_numpy(dtype=np.float64).diagonal()\n"
                        "    inv_vol = 1.0 / np.sqrt(np.maximum(vol, 1e-6))\n"
                        "    score = np.maximum(mom.to_numpy(dtype=np.float64), 0.0) * inv_vol\n"
                        "    total = float(np.sum(score))\n"
                        "    if total <= 1e-12:\n"
                        "        return pd.Series(1.0 / len(prices.columns), index=prices.columns)\n"
                        "    return pd.Series(score / total, index=prices.columns)\n"
                    )
                elif variant == 1:
                    src = (
                        "import numpy as np\n"
                        "import pandas as pd\n\n"
                        "def compute_weights(prices, cov, mu, features):\n"
                        f"    ema = prices.pct_change().ewm(span={lb}).mean().iloc[-1].fillna(0.0)\n"
                        "    mu_arr = mu.to_numpy(dtype=np.float64)\n"
                        "    blend = 0.6 * np.maximum(mu_arr, 0.0) + 0.4 * np.maximum(ema.to_numpy(), 0.0)\n"
                        "    s = float(np.sum(blend))\n"
                        "    w = blend / s if s > 1e-12 else np.full(len(mu_arr), 1.0 / len(mu_arr))\n"
                        "    return pd.Series(w, index=prices.columns)\n"
                    )
                else:
                    src = (
                        "import numpy as np\n"
                        "import pandas as pd\n\n"
                        "def compute_weights(prices, cov, mu, features):\n"
                        f"    vol = prices.pct_change().rolling({lb}).std().iloc[-1].fillna(0.02)\n"
                        "    rp = 1.0 / np.maximum(vol.to_numpy(dtype=np.float64), 1e-4)\n"
                        "    tilt = np.exp(np.clip(mu.to_numpy(dtype=np.float64), -0.5, 0.5))\n"
                        "    raw = rp * tilt\n"
                        "    return pd.Series(raw / float(np.sum(raw)), index=prices.columns)\n"
                    )
                name = f"evolved_weights_g{generation}_v{variant}_{lb}"
                hyp = f"Deterministic risk-adjusted weights variant {variant} with window {lb}."
            else:
                if variant == 0:
                    src = (
                        "import numpy as np\n"
                        "import pandas as pd\n\n"
                        "def compute_alpha(prices, features):\n"
                        f"    rets = prices.pct_change({lb}).iloc[-1].fillna(0.0)\n"
                        f"    vol = prices.pct_change().rolling({max(4, lb // 2 + 2)}).std().iloc[-1].replace(0.0, 1e-4).fillna(1e-4)\n"
                        "    score = (rets / vol) * 0.05\n"
                        "    return pd.Series(np.clip(score, -0.5, 0.5), index=prices.columns)\n"
                    )
                elif variant == 1:
                    src = (
                        "import numpy as np\n"
                        "import pandas as pd\n\n"
                        "def compute_alpha(prices, features):\n"
                        f"    fast = prices.pct_change().ewm(span={max(3, lb // 2)}).mean().iloc[-1]\n"
                        f"    slow = prices.pct_change().rolling({lb + 4}).mean().iloc[-1]\n"
                        "    diff = (fast - slow).fillna(0.0)\n"
                        "    return pd.Series(np.tanh(diff.to_numpy() * 10.0) * 0.15, index=prices.columns)\n"
                    )
                else:
                    src = (
                        "import numpy as np\n"
                        "import pandas as pd\n\n"
                        "def compute_alpha(prices, features):\n"
                        f"    mean_ret = prices.pct_change().rolling({lb}).mean().iloc[-1].fillna(0.0)\n"
                        "    ranked = mean_ret.rank(pct=True) - 0.5\n"
                        "    return pd.Series(ranked * 0.25, index=prices.columns)\n"
                    )
                name = f"evolved_alpha_g{generation}_v{variant}_{lb}"
                hyp = f"Deterministic momentum/volatility alpha variant {variant} with window {lb}."
            return output_schema.model_validate(
                {
                    "name": name,
                    "target_track": target_track,
                    "hypothesis": hyp,
                    "python_source": src,
                    "expected_turnover_regime": "medium",
                }
            )

        raise SchemaValidationError(
            f"DeterministicTestModel has no default generator for {output_schema.__name__}.",
            component=self.model_id,
            retryable=False,
        )

    def generate_structured(
        self,
        prompt: str,
        output_schema: type[T],
        *,
        system_prompt: str = "",
        temperature: float = 0.0,
        seed: int | None = None,
        max_tokens: int | None = None,
        metadata: dict[str, Any] | None = None,
    ) -> ModelResponse[T]:
        t0 = time.perf_counter()
        self.call_count += 1
        parsed = self._synthesize(prompt, output_schema, seed=seed, metadata=metadata)
        latency_ms = (time.perf_counter() - t0) * 1000.0
        return ModelResponse(
            output=parsed,
            model_id=self.model_id,
            provider=self.provider,
            model_family=self.model_family,
            usage=TokenUsage(
                input_tokens=self.input_tokens_per_call,
                output_tokens=self.output_tokens_per_call,
            ),
            latency_ms=latency_ms,
            decode_tier="native_schema",
            raw_text=parsed.model_dump_json(),
        )

    async def agenerate_structured(
        self,
        prompt: str,
        output_schema: type[T],
        *,
        system_prompt: str = "",
        temperature: float = 0.0,
        seed: int | None = None,
        max_tokens: int | None = None,
        metadata: dict[str, Any] | None = None,
    ) -> ModelResponse[T]:
        return self.generate_structured(
            prompt,
            output_schema,
            system_prompt=system_prompt,
            temperature=temperature,
            seed=seed,
            max_tokens=max_tokens,
            metadata=metadata,
        )


class ScriptedModel(BaseModelAdapter):
    """Adapter replaying a fixed sequence of pre-built Pydantic responses or errors."""

    def __init__(
        self,
        responses: list[BaseModel | Exception],
        *,
        model_id: str = "scripted-test-v1",
        model_family: str = "synthetic",
        knowledge_cutoff: KnowledgeCutoff = None,
        loop: bool = False,
    ) -> None:
        super().__init__(
            provider="scripted_test",
            model_id=model_id,
            model_family=model_family,
            knowledge_cutoff=knowledge_cutoff,
        )
        self.responses = list(responses)
        self.loop = bool(loop)
        self._cursor: int = 0

    def _next_item(self) -> BaseModel | Exception:
        if not self.responses:
            raise ProviderError(
                "ScriptedModel has no scripted responses.", component=self.model_id
            )
        if self._cursor >= len(self.responses):
            if self.loop:
                self._cursor = 0
            else:
                return self.responses[-1]
        item = self.responses[self._cursor]
        self._cursor += 1
        return item

    def generate_structured(
        self,
        prompt: str,
        output_schema: type[T],
        *,
        system_prompt: str = "",
        temperature: float = 0.0,
        seed: int | None = None,
        max_tokens: int | None = None,
        metadata: dict[str, Any] | None = None,
    ) -> ModelResponse[T]:
        item = self._next_item()
        if isinstance(item, Exception):
            raise item
        validated = output_schema.model_validate(item.model_dump())
        return ModelResponse(
            output=validated,
            model_id=self.model_id,
            provider=self.provider,
            model_family=self.model_family,
            usage=TokenUsage(input_tokens=50, output_tokens=20),
            raw_text=validated.model_dump_json(),
        )

    async def agenerate_structured(
        self,
        prompt: str,
        output_schema: type[T],
        *,
        system_prompt: str = "",
        temperature: float = 0.0,
        seed: int | None = None,
        max_tokens: int | None = None,
        metadata: dict[str, Any] | None = None,
    ) -> ModelResponse[T]:
        return self.generate_structured(
            prompt,
            output_schema,
            system_prompt=system_prompt,
            temperature=temperature,
            seed=seed,
            max_tokens=max_tokens,
            metadata=metadata,
        )


__all__ = ["DeterministicTestModel", "ScriptedModel"]

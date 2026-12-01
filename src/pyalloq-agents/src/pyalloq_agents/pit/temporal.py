"""Three-tier parametric leakage control: post-cutoff audit, vintage swapping, FinCAD."""

from __future__ import annotations

import datetime as dt
import math
import warnings
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from enum import Enum
from typing import Any, TypeVar

import numpy as np
import pandas as pd
from pydantic import BaseModel

from pyalloq_agents.errors import ContaminationError, LeakageViolationError
from pyalloq_agents.models.base import (
    BaseModelAdapter,
    LogitProvider,
    ModelResponse,
    TokenUsage,
)

T = TypeVar("T", bound=BaseModel)


class TemporalValidityMode(str, Enum):
    """Parametric look-ahead bias classification for an agentic backtest."""

    STRICT_POST_CUTOFF = "strict_post_cutoff"
    VINTAGE_MATCHED = "vintage_matched"
    FINCAD_CONTRAST = "fincad_contrast"
    CONTAMINATED_IN_SAMPLE = "contaminated_in_sample"


@dataclass(frozen=True, slots=True)
class ContaminationReport:
    """Audit report measuring overlap between backtest dates and model cutoffs."""

    mode: TemporalValidityMode
    window_start: dt.date
    window_end: dt.date
    effective_cutoff: dt.date | None
    pre_cutoff_fraction: float
    post_cutoff_start: dt.date | None
    unknown_cutoff_models: tuple[str, ...] = ()
    notes: str = ""

    @property
    def is_clean(self) -> bool:
        """Return ``True`` when the window has zero pre-cutoff overlap."""
        return (
            self.mode
            in (
                TemporalValidityMode.STRICT_POST_CUTOFF,
                TemporalValidityMode.VINTAGE_MATCHED,
                TemporalValidityMode.FINCAD_CONTRAST,
            )
            and self.pre_cutoff_fraction == 0.0
        )

    @classmethod
    def evaluate(
        cls,
        dates: pd.DatetimeIndex,
        adapters: Sequence[BaseModelAdapter],
        *,
        strict: bool = False,
        mode_override: TemporalValidityMode | None = None,
    ) -> ContaminationReport:
        """Evaluate pre-training contamination across ``dates`` and ``adapters``."""
        if len(dates) == 0:
            today = dt.datetime.now(dt.UTC).date()
            return cls(
                mode=mode_override or TemporalValidityMode.STRICT_POST_CUTOFF,
                window_start=today,
                window_end=today,
                effective_cutoff=None,
                pre_cutoff_fraction=0.0,
                post_cutoff_start=today,
            )

        sorted_dates = pd.DatetimeIndex(dates).sort_values()
        start_d = sorted_dates[0].date()
        end_d = sorted_dates[-1].date()

        if mode_override in (
            TemporalValidityMode.VINTAGE_MATCHED,
            TemporalValidityMode.FINCAD_CONTRAST,
        ):
            return cls(
                mode=mode_override,
                window_start=start_d,
                window_end=end_d,
                effective_cutoff=None,
                pre_cutoff_fraction=0.0,
                post_cutoff_start=start_d,
                notes=f"Temporal leakage mitigated via {mode_override.value}.",
            )

        unknown_models: list[str] = []
        known_cutoffs: list[dt.date] = []
        for adapter in adapters:
            kc = adapter.knowledge_cutoff
            if kc == "unknown":
                unknown_models.append(adapter.model_id)
            elif isinstance(kc, dt.date):
                known_cutoffs.append(kc)

        if unknown_models:
            msg = (
                f"Model(s) {unknown_models} declare knowledge_cutoff='unknown'; "
                "treating full window as contaminated in-sample upper bound."
            )
            if strict:
                raise ContaminationError(msg, component="contamination_report")
            warnings.warn(msg, UserWarning, stacklevel=2)
            return cls(
                mode=TemporalValidityMode.CONTAMINATED_IN_SAMPLE,
                window_start=start_d,
                window_end=end_d,
                effective_cutoff=None,
                pre_cutoff_fraction=1.0,
                post_cutoff_start=None,
                unknown_cutoff_models=tuple(unknown_models),
                notes=msg,
            )

        if not known_cutoffs:
            return cls(
                mode=TemporalValidityMode.STRICT_POST_CUTOFF,
                window_start=start_d,
                window_end=end_d,
                effective_cutoff=None,
                pre_cutoff_fraction=0.0,
                post_cutoff_start=start_d,
                notes="No finite knowledge_cutoff declared (test/synthetic mode).",
            )

        max_cutoff = max(known_cutoffs)
        pre_count = sum(1 for ts in sorted_dates if ts.date() <= max_cutoff)
        pre_frac = float(pre_count) / float(len(sorted_dates))
        post_dates = [ts.date() for ts in sorted_dates if ts.date() > max_cutoff]
        post_start = post_dates[0] if post_dates else None

        if pre_frac > 0.0:
            msg = (
                f"Backtest window [{start_d}, {end_d}] overlaps model cutoff "
                f"{max_cutoff} ({pre_frac:.1%} pre-cutoff). Results before {max_cutoff} "
                "reflect parametric memorization upper bounds."
            )
            if strict:
                raise ContaminationError(msg, component="contamination_report")
            warnings.warn(msg, UserWarning, stacklevel=2)
            mode = TemporalValidityMode.CONTAMINATED_IN_SAMPLE
        else:
            mode = TemporalValidityMode.STRICT_POST_CUTOFF
            msg = f"All backtest dates strictly follow cutoff {max_cutoff}."

        return cls(
            mode=mode,
            window_start=start_d,
            window_end=end_d,
            effective_cutoff=max_cutoff,
            pre_cutoff_fraction=pre_frac,
            post_cutoff_start=post_start,
            notes=msg,
        )


class VintageModelRouter(BaseModelAdapter):
    """Tier-2 leakage control: swaps chronologically matched open-weight vintages.

    Routes each simulation date ``t`` (e.g., via ``ChronoBERT`` / ``ChronoGPT`` /
    ``DatedGPT`` annual checkpoints) strictly to a vintage adapter whose
    ``knowledge_cutoff < t``.
    """

    def __init__(
        self,
        vintage_adapters: Mapping[int, BaseModelAdapter],
        *,
        default_decision_date: dt.date | None = None,
    ) -> None:
        if not vintage_adapters:
            raise ValueError(
                "VintageModelRouter requires at least one vintage adapter."
            )
        self.vintage_adapters = dict(sorted(vintage_adapters.items()))
        self.default_decision_date = default_decision_date
        latest = self.vintage_adapters[max(self.vintage_adapters)]
        super().__init__(
            provider="vintage_router",
            model_id=f"vintage({min(self.vintage_adapters)}-{max(self.vintage_adapters)})",
            model_family=latest.model_family,
            knowledge_cutoff=latest.knowledge_cutoff,
            capabilities=latest.capabilities,
        )

    def resolve_adapter(self, decision_date: dt.date) -> BaseModelAdapter:
        """Select the newest vintage adapter whose ``knowledge_cutoff < decision_date``."""
        candidates: list[tuple[dt.date, BaseModelAdapter]] = []
        for year, adapter in self.vintage_adapters.items():
            cutoff = (
                adapter.knowledge_cutoff
                if isinstance(adapter.knowledge_cutoff, dt.date)
                else dt.date(year, 12, 31)
            )
            if cutoff < decision_date:
                candidates.append((cutoff, adapter))
        if not candidates:
            raise LeakageViolationError(
                f"No chronological vintage model has cutoff < {decision_date.isoformat()}.",
                component="vintage_router",
            )
        candidates.sort(key=lambda pair: pair[0])
        return candidates[-1][1]

    @staticmethod
    def _extract_date(
        metadata: dict[str, Any] | None, fallback: dt.date | None
    ) -> dt.date:
        if metadata and "decision_time" in metadata:
            val = metadata["decision_time"]
            if isinstance(val, dt.datetime):
                return val.date()
            if isinstance(val, dt.date):
                return val
            return pd.Timestamp(val).date()
        if fallback is not None:
            return fallback
        raise LeakageViolationError(
            "VintageModelRouter requires `decision_time` in metadata or `default_decision_date`.",
            component="vintage_router",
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
        d = self._extract_date(metadata, self.default_decision_date)
        adapter = self.resolve_adapter(d)
        return adapter.generate_structured(
            prompt,
            output_schema,
            system_prompt=system_prompt,
            temperature=temperature,
            seed=seed,
            max_tokens=max_tokens,
            metadata=metadata,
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
        d = self._extract_date(metadata, self.default_decision_date)
        adapter = self.resolve_adapter(d)
        return await adapter.agenerate_structured(
            prompt,
            output_schema,
            system_prompt=system_prompt,
            temperature=temperature,
            seed=seed,
            max_tokens=max_tokens,
            metadata=metadata,
        )


class FinCADLogitAdapter:
    """Tier-3 leakage control: FinCAD inference-time logit subtraction (EMNLP 2026).

    Computes context-aware contrastive label probabilities over any local
    :class:`LogitProvider` (e.g., local vLLM/Ollama/HuggingFace):

    .. math::
        \\tilde{y}_{s,t} = \\operatorname{softmax}\\bigl((1 + \\alpha(s, t)) M(x_{\\text{ctx}})
        - \\alpha(s, t) M(x_{\\text{prior}})\\bigr)
    """

    def __init__(
        self,
        logit_provider: LogitProvider,
        *,
        base_alpha: float = 1.0,
        max_alpha: float = 2.5,
    ) -> None:
        self.logit_provider = logit_provider
        self.base_alpha = float(max(0.0, base_alpha))
        self.max_alpha = float(max(self.base_alpha, max_alpha))

    @staticmethod
    def _softmax(logits: np.ndarray) -> np.ndarray:
        shifted = logits - np.max(logits)
        exp_v = np.exp(np.clip(shifted, -50.0, 50.0))
        out: np.ndarray = np.asarray(exp_v / np.sum(exp_v), dtype=np.float64)
        return out

    def estimate_adaptive_alpha(
        self, prior_logits_samples: Sequence[dict[str, float]]
    ) -> float:
        """Scale ``alpha(s, t)`` from date-specific prior entropy dispersion."""
        if len(prior_logits_samples) <= 1:
            return self.base_alpha
        entropies: list[float] = []
        for sample in prior_logits_samples:
            arr = np.array(list(sample.values()), dtype=np.float64)
            probs = self._softmax(arr)
            ent = -float(np.sum(np.where(probs > 1e-12, probs * np.log(probs), 0.0)))
            entropies.append(ent)
        disp = float(np.std(entropies))
        return float(np.clip(self.base_alpha * (1.0 + disp), 0.0, self.max_alpha))

    def score_contrastive(
        self,
        *,
        context_prompt: str,
        prior_prompt: str,
        candidate_labels: list[str],
        alpha: float | None = None,
        system_prompt: str = "",
    ) -> tuple[dict[str, float], TokenUsage]:
        """Compute FinCAD debiased label probabilities."""
        if not candidate_labels:
            raise ValueError("candidate_labels must be non-empty.")
        m_ctx = self.logit_provider.get_label_logprobs(
            context_prompt, candidate_labels, system_prompt=system_prompt
        )
        m_prior = self.logit_provider.get_label_logprobs(
            prior_prompt, candidate_labels, system_prompt=system_prompt
        )
        vec_ctx = np.array(
            [float(m_ctx[k]) for k in candidate_labels], dtype=np.float64
        )
        vec_prior = np.array(
            [float(m_prior[k]) for k in candidate_labels], dtype=np.float64
        )

        alpha_eff = (
            self.base_alpha
            if alpha is None
            else float(np.clip(alpha, 0.0, self.max_alpha))
        )
        combined = (1.0 + alpha_eff) * vec_ctx - alpha_eff * vec_prior
        probs = self._softmax(combined)
        out = {
            label: float(p) if math.isfinite(float(p)) else 1.0 / len(candidate_labels)
            for label, p in zip(candidate_labels, probs, strict=True)
        }
        return out, TokenUsage()


__all__ = [
    "ContaminationReport",
    "FinCADLogitAdapter",
    "TemporalValidityMode",
    "VintageModelRouter",
]

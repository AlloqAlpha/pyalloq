"""Pydantic V2 IPS schemas and deterministic Python computability validator."""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
import pandas as pd
from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator


class IPSConstraintPatch(BaseModel):
    """Qualitative-to-quantitative IPS constraint patch emitted by an agent.

    Monotonic safety rule: patches may only **tighten** risk caps relative to
    the base :class:`IPSConstraintSchema`, never relax immutable fiduciary bounds.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    max_annual_volatility: float | None = Field(default=None, gt=0.0, le=2.0)
    min_annual_volatility: float | None = Field(default=None, ge=0.0, le=1.0)
    max_tracking_error: float | None = Field(default=None, gt=0.0, le=2.0)
    max_asset_weight: float | None = Field(default=None, gt=0.0, le=1.0)
    max_turnover: float | None = Field(default=None, gt=0.0, le=2.0)
    max_gross_leverage: float | None = Field(default=None, gt=0.0, le=3.0)
    min_cash_buffer: float | None = Field(default=None, ge=0.0, le=1.0)
    restricted_assets: list[str] = Field(default_factory=list)
    citation_ids: list[str] = Field(default_factory=list)
    rationale: str = Field(default="", max_length=500)

    @field_validator(
        "max_annual_volatility",
        "min_annual_volatility",
        "max_tracking_error",
        "max_asset_weight",
        "max_turnover",
        "max_gross_leverage",
        "min_cash_buffer",
    )
    @classmethod
    def _check_finite(cls, v: float | None) -> float | None:
        if v is not None and not math.isfinite(v):
            raise ValueError("IPS numeric patch values must be finite.")
        return v


class IPSConstraintSchema(BaseModel):
    """Immutable deterministic Investment Policy Statement (IPS) mandate."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    min_annual_volatility: float = Field(default=0.0, ge=0.0, le=1.0)
    max_annual_volatility: float | None = Field(default=0.35, gt=0.0, le=2.0)
    max_tracking_error: float | None = Field(default=None, gt=0.0, le=2.0)
    min_asset_weight: float = Field(default=0.0, ge=-1.0, le=1.0)
    max_asset_weight: float = Field(default=0.40, gt=0.0, le=1.0)
    max_turnover: float | None = Field(default=0.60, gt=0.0, le=2.0)
    max_gross_leverage: float = Field(default=1.0, gt=0.0, le=3.0)
    min_cash_buffer: float = Field(default=0.0, ge=0.0, le=1.0)
    restricted_assets: tuple[str, ...] = ()
    rationale: str = "IPSConstraintSchema_Default"

    @model_validator(mode="after")
    def _check_ordering(self) -> IPSConstraintSchema:
        if (
            self.max_annual_volatility is not None
            and self.min_annual_volatility > self.max_annual_volatility
        ):
            raise ValueError(
                "min_annual_volatility cannot exceed max_annual_volatility."
            )
        if self.min_asset_weight > self.max_asset_weight:
            raise ValueError("min_asset_weight cannot exceed max_asset_weight.")
        return self

    def tighten_with(self, patch: IPSConstraintPatch) -> IPSConstraintSchema:
        """Apply ``patch`` monotonically (tightening-only, never loosening)."""

        def _min_opt(a: float | None, b: float | None) -> float | None:
            if a is None:
                return b
            if b is None:
                return a
            return min(a, b)

        new_max_vol = _min_opt(self.max_annual_volatility, patch.max_annual_volatility)
        new_min_vol = max(
            self.min_annual_volatility,
            patch.min_annual_volatility
            if patch.min_annual_volatility is not None
            else 0.0,
        )
        if new_max_vol is not None and new_min_vol > new_max_vol:
            new_min_vol = new_max_vol

        new_max_w = min(
            self.max_asset_weight,
            patch.max_asset_weight
            if patch.max_asset_weight is not None
            else self.max_asset_weight,
        )
        new_max_w = max(new_max_w, self.min_asset_weight)

        new_cash = max(
            self.min_cash_buffer,
            patch.min_cash_buffer if patch.min_cash_buffer is not None else 0.0,
        )
        restricted = tuple(
            sorted(set(self.restricted_assets) | set(patch.restricted_assets))
        )
        return IPSConstraintSchema(
            min_annual_volatility=new_min_vol,
            max_annual_volatility=new_max_vol,
            max_tracking_error=_min_opt(
                self.max_tracking_error, patch.max_tracking_error
            ),
            min_asset_weight=self.min_asset_weight,
            max_asset_weight=new_max_w,
            max_turnover=_min_opt(self.max_turnover, patch.max_turnover),
            max_gross_leverage=min(
                self.max_gross_leverage,
                patch.max_gross_leverage
                if patch.max_gross_leverage is not None
                else self.max_gross_leverage,
            ),
            min_cash_buffer=new_cash,
            restricted_assets=restricted,
            rationale=patch.rationale or self.rationale,
        )


@dataclass(frozen=True, slots=True)
class IPSValidationResult:
    """Audit result of deterministic IPS computability checks."""

    is_valid: bool
    violations: tuple[str, ...]
    portfolio_volatility: float
    tracking_error: float | None
    turnover: float | None
    gross_leverage: float


class IPSComputabilityValidator:
    """Pure-Python deterministic IPS computability validator and projector.

    Follows *The Self-Driving Portfolio* (Ang et al., 2026) and FARSIGHT
    guardrails by enforcing volatility bands, tracking error, box bounds,
    restricted assets, cash buffers, and turnover strictly outside any LLM.
    """

    def __init__(self, schema: IPSConstraintSchema) -> None:
        self.schema = schema

    def validate(
        self,
        weights: pd.Series,
        cov_matrix: pd.DataFrame,
        *,
        benchmark_weights: pd.Series | None = None,
        prev_weights: pd.Series | None = None,
    ) -> IPSValidationResult:
        """Check ``weights`` against every constraint in ``self.schema``."""
        assets = list(cov_matrix.columns)
        w = weights.reindex(assets).fillna(0.0).to_numpy(dtype=np.float64)
        cov = (
            cov_matrix.reindex(index=assets, columns=assets)
            .fillna(0.0)
            .to_numpy(dtype=np.float64)
        )
        cov = 0.5 * (cov + cov.T)

        violations: list[str] = []
        if not np.all(np.isfinite(w)):
            violations.append("non_finite_weights")
            w = np.nan_to_num(w, nan=0.0, posinf=0.0, neginf=0.0)

        port_var = max(0.0, float(w @ cov @ w))
        port_vol = float(math.sqrt(port_var))
        gross_lev = float(np.sum(np.abs(w)))

        if port_vol < self.schema.min_annual_volatility - 1e-6:
            violations.append(
                f"vol_below_min({port_vol:.4f}<{self.schema.min_annual_volatility:.4f})"
            )
        if (
            self.schema.max_annual_volatility is not None
            and port_vol > self.schema.max_annual_volatility + 1e-6
        ):
            violations.append(
                f"vol_above_max({port_vol:.4f}>{self.schema.max_annual_volatility:.4f})"
            )

        te_val: float | None = None
        if benchmark_weights is not None:
            wb = (
                benchmark_weights.reindex(assets).fillna(0.0).to_numpy(dtype=np.float64)
            )
            diff = w - wb
            te_val = float(math.sqrt(max(0.0, float(diff @ cov @ diff))))
            if (
                self.schema.max_tracking_error is not None
                and te_val > self.schema.max_tracking_error + 1e-6
            ):
                violations.append(
                    f"te_above_max({te_val:.4f}>{self.schema.max_tracking_error:.4f})"
                )

        if np.any(w < self.schema.min_asset_weight - 1e-6):
            violations.append("below_min_asset_weight")
        if np.any(w > self.schema.max_asset_weight + 1e-6):
            violations.append("above_max_asset_weight")
        if gross_lev > self.schema.max_gross_leverage + 1e-6:
            violations.append(
                f"leverage_above_max({gross_lev:.4f}>{self.schema.max_gross_leverage:.4f})"
            )
        if 1.0 - float(np.sum(w)) < self.schema.min_cash_buffer - 1e-6:
            violations.append("below_min_cash_buffer")

        for idx, name in enumerate(assets):
            if name in self.schema.restricted_assets and abs(w[idx]) > 1e-6:
                violations.append(f"restricted_asset_exposed:{name}")

        turn_val: float | None = None
        if prev_weights is not None:
            wp = prev_weights.reindex(assets).fillna(0.0).to_numpy(dtype=np.float64)
            turn_val = float(np.sum(np.abs(w - wp)))
            if (
                self.schema.max_turnover is not None
                and turn_val > self.schema.max_turnover + 1e-6
            ):
                violations.append(
                    f"turnover_above_max({turn_val:.4f}>{self.schema.max_turnover:.4f})"
                )

        return IPSValidationResult(
            is_valid=len(violations) == 0,
            violations=tuple(violations),
            portfolio_volatility=port_vol,
            tracking_error=te_val,
            turnover=turn_val,
            gross_leverage=gross_lev,
        )

    def project(
        self,
        weights: pd.Series,
        cov_matrix: pd.DataFrame,
        *,
        benchmark_weights: pd.Series | None = None,
        prev_weights: pd.Series | None = None,
    ) -> pd.Series:
        """Deterministically project ``weights`` into the feasible IPS region."""
        assets = list(cov_matrix.columns)
        w = weights.reindex(assets).fillna(0.0).to_numpy(dtype=np.float64)
        w = np.nan_to_num(w, nan=0.0, posinf=0.0, neginf=0.0)
        cov = (
            cov_matrix.reindex(index=assets, columns=assets)
            .fillna(0.0)
            .to_numpy(dtype=np.float64)
        )
        cov = 0.5 * (cov + cov.T)

        # 1. Zero restricted assets & apply box caps
        restricted = set(self.schema.restricted_assets)
        for idx, name in enumerate(assets):
            if name in restricted:
                w[idx] = 0.0
        w = np.clip(w, self.schema.min_asset_weight, self.schema.max_asset_weight)

        # 2. Target invested mass respecting cash buffer & gross leverage
        target_invested = max(0.0, 1.0 - self.schema.min_cash_buffer)
        if self.schema.min_asset_weight >= 0.0:
            allowed = np.array([name not in restricted for name in assets], dtype=bool)
            s_w = float(np.sum(w))
            if s_w > 1e-12:
                w = w * (target_invested / s_w)
            elif np.any(allowed):
                w[allowed] = target_invested / float(np.sum(allowed))
            w = np.clip(w, self.schema.min_asset_weight, self.schema.max_asset_weight)
            # Re-balance remaining mass onto uncapped eligible assets
            for _ in range(5):
                diff = target_invested - float(np.sum(w))
                if abs(diff) <= 1e-8:
                    break
                if diff > 0:
                    room = np.where(
                        allowed & (w < self.schema.max_asset_weight - 1e-9),
                        self.schema.max_asset_weight - w,
                        0.0,
                    )
                    tot_room = float(np.sum(room))
                    if tot_room <= 1e-12:
                        break
                    w += room * min(1.0, diff / tot_room)
                else:
                    excess = np.where(
                        w > self.schema.min_asset_weight + 1e-9,
                        w - self.schema.min_asset_weight,
                        0.0,
                    )
                    tot_exc = float(np.sum(excess))
                    if tot_exc <= 1e-12:
                        break
                    w -= excess * min(1.0, (-diff) / tot_exc)

        gross = float(np.sum(np.abs(w)))
        if gross > self.schema.max_gross_leverage and gross > 1e-12:
            w = w * (self.schema.max_gross_leverage / gross)

        # 3. Turnover cap via convex interpolation toward prev_weights
        if prev_weights is not None and self.schema.max_turnover is not None:
            wp = prev_weights.reindex(assets).fillna(0.0).to_numpy(dtype=np.float64)
            turn = float(np.sum(np.abs(w - wp)))
            if turn > self.schema.max_turnover and turn > 1e-12:
                alpha = self.schema.max_turnover / turn
                w = wp + alpha * (w - wp)

        # 4. Tracking error cap via convex interpolation toward benchmark
        if benchmark_weights is not None and self.schema.max_tracking_error is not None:
            wb = (
                benchmark_weights.reindex(assets).fillna(0.0).to_numpy(dtype=np.float64)
            )
            diff = w - wb
            te = float(math.sqrt(max(0.0, float(diff @ cov @ diff))))
            if te > self.schema.max_tracking_error and te > 1e-12:
                alpha = self.schema.max_tracking_error / te
                w = wb + alpha * (w - wb)

        # 5. Upper volatility cap by scaling risky exposure toward cash/equal-weight
        if self.schema.max_annual_volatility is not None:
            vol = float(math.sqrt(max(0.0, float(w @ cov @ w))))
            if vol > self.schema.max_annual_volatility and vol > 1e-12:
                scale = self.schema.max_annual_volatility / vol
                w = w * scale

        return pd.Series(w, index=assets, name=weights.name or "weights")


__all__ = [
    "IPSComputabilityValidator",
    "IPSConstraintPatch",
    "IPSConstraintSchema",
    "IPSValidationResult",
]

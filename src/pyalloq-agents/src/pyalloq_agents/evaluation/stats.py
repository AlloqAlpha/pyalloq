"""Ledoit-Wolf (2008) HAC Sharpe-difference hypothesis test & Holm correction."""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy.stats import norm


@dataclass(frozen=True, slots=True)
class SharpeDifferenceResult:
    """Result of paired Ledoit-Wolf (2008) HAC Sharpe-ratio difference test."""

    sharpe_a: float
    sharpe_b: float
    diff: float
    se_hac: float
    z_stat: float
    p_value: float
    holm_adjusted_p_value: float | None = None
    significant: bool = False


def _newey_west_cov(mat: np.ndarray, n_lags: int) -> np.ndarray:
    """Compute Newey-West HAC covariance matrix of sample means for ``(T, D)`` data."""
    t_len, _dim = mat.shape
    centered = mat - np.mean(mat, axis=0, keepdims=True)
    gamma0 = (centered.T @ centered) / float(t_len)
    psi = gamma0.copy()
    for lag in range(1, min(n_lags, t_len - 1) + 1):
        weight = 1.0 - float(lag) / float(n_lags + 1)
        gamma_l = (centered[lag:].T @ centered[:-lag]) / float(t_len)
        psi += weight * (gamma_l + gamma_l.T)
    psi = 0.5 * (psi + psi.T)
    return np.asarray(psi, dtype=np.float64)


def ledoit_wolf_sharpe_diff(
    returns_a: pd.Series | np.ndarray,
    returns_b: pd.Series | np.ndarray,
    *,
    risk_free_rate: float = 0.0,
    ann_factor: float = 252.0,
    n_lags: int | None = None,
    alpha: float = 0.05,
) -> SharpeDifferenceResult:
    """Two-sided Ledoit-Wolf (2008) HAC test for ``H0: SR_A == SR_B``."""
    if isinstance(returns_a, pd.Series) and isinstance(returns_b, pd.Series):
        aligned = pd.concat([returns_a, returns_b], axis=1, join="inner").dropna()
        ra = aligned.iloc[:, 0].to_numpy(dtype=np.float64)
        rb = aligned.iloc[:, 1].to_numpy(dtype=np.float64)
    else:
        ra = np.asarray(returns_a, dtype=np.float64).reshape(-1)
        rb = np.asarray(returns_b, dtype=np.float64).reshape(-1)
        n_common = min(len(ra), len(rb))
        ra, rb = ra[:n_common], rb[:n_common]
        mask = np.isfinite(ra) & np.isfinite(rb)
        ra, rb = ra[mask], rb[mask]

    t_len = len(ra)
    rf_daily = float(risk_free_rate) / float(ann_factor)
    exa = ra - rf_daily
    exb = rb - rf_daily

    if t_len < 5:
        return SharpeDifferenceResult(
            sharpe_a=0.0,
            sharpe_b=0.0,
            diff=0.0,
            se_hac=0.0,
            z_stat=0.0,
            p_value=1.0,
            significant=False,
        )

    mu_a = float(np.mean(exa))
    mu_b = float(np.mean(exb))
    gam_a = float(np.mean(exa**2))
    gam_b = float(np.mean(exb**2))

    var_a = max(gam_a - mu_a**2, 1e-12)
    var_b = max(gam_b - mu_b**2, 1e-12)
    sd_a = math.sqrt(var_a)
    sd_b = math.sqrt(var_b)

    sr_a_daily = mu_a / sd_a
    sr_b_daily = mu_b / sd_b
    scale = math.sqrt(float(ann_factor))
    sr_a = sr_a_daily * scale
    sr_b = sr_b_daily * scale
    diff = sr_a - sr_b

    # Delta-method gradient of f(mu_a, mu_b, gam_a, gam_b) = mu_a/sqrt(gam_a-mu_a^2) - mu_b/sqrt(gam_b-mu_b^2)
    grad = np.array(
        [
            gam_a / (var_a**1.5),
            -gam_b / (var_b**1.5),
            -0.5 * mu_a / (var_a**1.5),
            0.5 * mu_b / (var_b**1.5),
        ],
        dtype=np.float64,
    )
    moments = np.column_stack([exa, exb, exa**2, exb**2])
    eff_lags = (
        int(n_lags)
        if n_lags is not None
        else max(1, round(4.0 * (t_len / 100.0) ** (2.0 / 9.0)))
    )
    psi = _newey_west_cov(moments, eff_lags)
    se_daily = math.sqrt(max(float(grad @ psi @ grad) / float(t_len), 0.0))
    se_ann = se_daily * scale

    if se_ann <= 1e-12:
        z_stat = 0.0
        p_val = 1.0
    else:
        z_stat = diff / se_ann
        p_val = float(2.0 * norm.sf(abs(z_stat)))

    return SharpeDifferenceResult(
        sharpe_a=sr_a,
        sharpe_b=sr_b,
        diff=diff,
        se_hac=se_ann,
        z_stat=z_stat,
        p_value=p_val,
        significant=(p_val < alpha),
    )


def apply_holm_bonferroni(
    results: Mapping[str, SharpeDifferenceResult],
    *,
    alpha: float = 0.05,
) -> dict[str, SharpeDifferenceResult]:
    """Apply Holm-Bonferroni step-down family-wise error correction."""
    if not results:
        return {}
    m = len(results)
    ordered = sorted(results.items(), key=lambda kv: kv[1].p_value)
    adjusted: dict[str, float] = {}
    running_max = 0.0
    for rank_idx, (name, res) in enumerate(ordered):
        adj = min(1.0, (m - rank_idx) * res.p_value)
        running_max = max(running_max, adj)
        adjusted[name] = running_max

    out: dict[str, SharpeDifferenceResult] = {}
    for name, res in results.items():
        adj_p = adjusted[name]
        out[name] = SharpeDifferenceResult(
            sharpe_a=res.sharpe_a,
            sharpe_b=res.sharpe_b,
            diff=res.diff,
            se_hac=res.se_hac,
            z_stat=res.z_stat,
            p_value=res.p_value,
            holm_adjusted_p_value=adj_p,
            significant=(adj_p < alpha),
        )
    return out


__all__ = [
    "SharpeDifferenceResult",
    "apply_holm_bonferroni",
    "ledoit_wolf_sharpe_diff",
]

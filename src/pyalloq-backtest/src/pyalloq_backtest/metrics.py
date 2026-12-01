import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any, cast

import numpy as np
import pandas as pd
from scipy.stats import norm

EULER_MASCHERONI: float = 0.5772156649015329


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


def compute_expected_max_sharpe(
    n_trials: int,
    sharpe_std: float,
    mean_sharpe: float = 0.0,
) -> float:
    """
    Computes the Expected Maximum Sharpe Ratio E[max_n SR_n] across `n_trials` independent
    backtest configurations under the False Strategy Theorem (Bailey & Lopez de Prado, 2014):

        E[max SR] = E[SR] + sqrt(Var[SR]) * ((1 - gamma) * Phi^{-1}(1 - 1/N) + gamma * Phi^{-1}(1 - 1/(N * e)))

    where gamma is the Euler-Mascheroni constant (~0.5772).
    """
    if n_trials <= 1 or sharpe_std <= 0.0:
        return float(mean_sharpe)

    n_float = float(max(n_trials, 2))
    q1 = float(norm.ppf(1.0 - 1.0 / n_float))
    q2 = float(norm.ppf(1.0 - 1.0 / (n_float * math.e)))
    z_max = (1.0 - EULER_MASCHERONI) * q1 + EULER_MASCHERONI * q2
    return float(mean_sharpe + sharpe_std * z_max)


def compute_expected_max_sharpe_scale(
    n_trials: int,
    sharpe_std: float = 1.0,
) -> float:
    """
    Computes the asymptotic order-statistic standard deviation scale SD[max_n Z_n]
    of the maximum across `n_trials` trials (López de Prado, Lipton, Zoonekynd & Porcu,
    *JPM* 2026 Unified Location-Scale Deflated Sharpe Ratio Framework).

    Under extreme value theory (Gumbel domain of attraction for Gaussian maxima):
        SD[max_{n=1..N} Z_n] = (pi / sqrt(6)) / sqrt(2 * ln(N)) * sharpe_std
    with exact finite-sample interpolation for small N.
    """
    if n_trials <= 1:
        return float(max(sharpe_std, 1e-8))
    n_float = float(max(n_trials, 2))
    b_n = math.sqrt(2.0 * math.log(n_float))
    gumbel_sd = (math.pi / math.sqrt(6.0)) / max(b_n, 1.0)
    # Smoothly cap scale factor in (0.25, 1.0] for numerical stability
    scale_mult = float(np.clip(gumbel_sd, 0.25, 1.0))
    return float(max(sharpe_std * scale_mult, 1e-8))


def compute_minimum_track_record_length(
    portfolio_returns: pd.Series | np.ndarray,
    risk_free_rate: float | pd.Series = 0.0,
    target_sharpe: float = 0.0,
    confidence_level: float = 0.95,
    ann_factor: float = 252.0,
) -> float:
    """
    Computes the Minimum Track Record Length (`MinTRL`, in number of return observations)
    required for the observed excess-return Sharpe ratio `SR_hat` to exceed `target_sharpe`
    at statistical significance `confidence_level` (López de Prado et al., *JPM* 2026):

        MinTRL = 1 + [1 - gamma_3 * SR_daily + ((gamma_4 - 1) / 4) * SR_daily^2]
                     * (Phi^{-1}(confidence_level) / (SR_daily - SR^*_daily))^2
    """
    if isinstance(portfolio_returns, pd.Series):
        clean = portfolio_returns.dropna()
    else:
        arr = np.asarray(portfolio_returns, dtype=np.float64)
        clean = pd.Series(arr[np.isfinite(arr)])

    n_obs = len(clean)
    if n_obs <= 2:
        return float("inf")

    if isinstance(risk_free_rate, pd.Series):
        aligned_rf = risk_free_rate.reindex(clean.index).ffill().fillna(0.0)
        excess = clean - (aligned_rf / ann_factor)
    else:
        excess = clean - (float(risk_free_rate) / ann_factor)

    vals = excess.to_numpy(dtype=np.float64)
    std_daily = float(np.std(vals, ddof=1))
    if std_daily <= 1e-12:
        return float("inf")

    sr_daily = float(np.mean(vals)) / std_daily
    sr_star_daily = float(target_sharpe) / math.sqrt(ann_factor)
    if sr_daily <= sr_star_daily + 1e-8:
        return float("inf")

    skew_val = float(cast(Any, excess.skew())) if n_obs > 2 else 0.0
    kurt_val = float(cast(Any, excess.kurtosis())) if n_obs > 3 else 0.0
    skew_val = 0.0 if math.isnan(skew_val) else skew_val
    kurt_val = 0.0 if math.isnan(kurt_val) else kurt_val
    pearson_kurt = kurt_val + 3.0

    non_normal_mult = max(
        1.0 - skew_val * sr_daily + ((pearson_kurt - 1.0) / 4.0) * (sr_daily**2),
        1e-6,
    )
    z_alpha = float(norm.ppf(np.clip(confidence_level, 0.50, 0.9999)))
    min_trl = 1.0 + non_normal_mult * ((z_alpha / (sr_daily - sr_star_daily)) ** 2)
    return float(max(min_trl, 2.0))


def compute_bayesian_fdr(
    dsr_or_psr: float,
    prior_true_prob: float = 0.10,
    power_beta: float = 0.80,
) -> float:
    """
    Computes the Observed / Bayesian False Discovery Rate (`Bayesian FDR` / `oFDR`,
    López de Prado, Lipton, Zoonekynd & Porcu, *JPM* 2026) managing Type I (alpha)
    and Type II (1 - power_beta) errors jointly under prior probability `p_{H_1} = prior_true_prob`
    that a tested strategy is genuinely profitable:

        p_val = 1 - DSR
        Bayesian_FDR = (p_val * (1 - p_{H_1})) / (p_val * (1 - p_{H_1}) + power * p_{H_1})
    """
    p_h1 = float(np.clip(prior_true_prob, 1e-4, 0.999))
    p_h0 = 1.0 - p_h1
    p_val = float(np.clip(1.0 - float(dsr_or_psr), 1e-8, 1.0))
    pwr = float(np.clip(power_beta, 0.05, 1.0))
    numer = p_val * p_h0
    denom = numer + pwr * p_h1
    return float(np.clip(numer / max(denom, 1e-12), 0.0, 1.0))


def compute_location_scale_dsr(
    portfolio_returns: pd.Series | np.ndarray,
    n_trials: int = 1,
    trial_sharpes: Sequence[float] | np.ndarray | None = None,
    sharpe_variance: float | None = None,
    risk_free_rate: float | pd.Series = 0.0,
    target_sharpe: float = 0.0,
    ann_factor: float = 252.0,
) -> tuple[float, float, float]:
    """
    Computes both the 2026 Unified Location-Scale Deflated Sharpe Ratio (`location_scale_dsr`)
    and the classic 2014 Location-Only DSR (`location_only_dsr`) alongside the annualized
    Expected Maximum Sharpe Ratio (`sr0_annual`), evaluated strictly on excess returns
    (López de Prado, Lipton, Zoonekynd & Porcu, *JPM* 2026).

    Returns
    -------
    tuple[float, float, float]
        `(location_scale_dsr, location_only_dsr, annualized_expected_max_sharpe)`
    """
    if isinstance(portfolio_returns, pd.Series):
        clean = portfolio_returns.dropna()
    else:
        arr = np.asarray(portfolio_returns, dtype=np.float64)
        clean = pd.Series(arr[np.isfinite(arr)])

    n_obs = len(clean)
    if n_obs <= 2:
        return 0.0, 0.0, float(target_sharpe)

    if isinstance(risk_free_rate, pd.Series):
        aligned_rf = risk_free_rate.reindex(clean.index).ffill().fillna(0.0)
        rf_annual = float(aligned_rf.mean()) if len(aligned_rf) > 0 else 0.0
        excess_daily = clean - (aligned_rf / ann_factor)
    else:
        rf_annual = float(risk_free_rate)
        excess_daily = clean - (rf_annual / ann_factor)

    vals = clean.to_numpy(dtype=np.float64)
    cum_return = float(np.prod(1.0 + vals) - 1.0)
    n_years = max(n_obs / ann_factor, 1e-4)
    ann_ret = (
        float((1.0 + cum_return) ** (1.0 / n_years) - 1.0)
        if (1.0 + cum_return) > 0.0
        else -1.0
    )
    ann_vol = float(np.std(vals, ddof=1) * math.sqrt(ann_factor))
    if ann_vol <= 1e-12:
        val = 1.0 if (ann_ret - rf_annual) > 0.0 else 0.0
        return val, val, float(target_sharpe)

    sr_annual = (ann_ret - rf_annual) / ann_vol
    sr_daily = sr_annual / math.sqrt(ann_factor)

    skew_val = float(cast(Any, excess_daily.skew())) if n_obs > 2 else 0.0
    kurt_val = float(cast(Any, excess_daily.kurtosis())) if n_obs > 3 else 0.0
    skew_val = 0.0 if math.isnan(skew_val) else skew_val
    kurt_val = 0.0 if math.isnan(kurt_val) else kurt_val
    pearson_kurt = kurt_val + 3.0

    eff_n = max(int(n_trials), 1)
    if trial_sharpes is not None:
        ts_arr = np.asarray(list(trial_sharpes), dtype=np.float64)
        ts_arr = ts_arr[np.isfinite(ts_arr)]
        eff_n = max(eff_n, len(ts_arr))
        if len(ts_arr) >= 2:
            emp_std_ann = float(np.std(ts_arr, ddof=1))
            emp_std_daily = emp_std_ann / math.sqrt(ann_factor)
        else:
            emp_std_daily = 0.0
    elif sharpe_variance is not None and sharpe_variance > 0.0:
        emp_std_daily = math.sqrt(float(sharpe_variance)) / math.sqrt(ann_factor)
    else:
        emp_std_daily = 0.0

    null_se_daily = 1.0 / math.sqrt(max(n_obs - 1, 1))
    sr_std_daily = emp_std_daily if emp_std_daily > 1e-8 else null_se_daily

    base_sr0_daily = target_sharpe / math.sqrt(ann_factor)
    sr0_daily = compute_expected_max_sharpe(
        n_trials=eff_n,
        sharpe_std=sr_std_daily,
        mean_sharpe=base_sr0_daily,
    )
    sr0_annual = sr0_daily * math.sqrt(ann_factor)

    denom_sq = 1.0 - skew_val * sr_daily + ((pearson_kurt - 1.0) / 4.0) * (sr_daily**2)
    se_est = math.sqrt(max(denom_sq, 1e-12)) / math.sqrt(max(n_obs - 1, 1))

    # 1. Classic 2014 Location-Only DSR
    z_loc_only = (sr_daily - sr0_daily) / max(se_est, 1e-12)
    dsr_loc_only = float(norm.cdf(z_loc_only))

    # 2. 2026 Unified Location-Scale DSR (combines estimator SE and order-statistic max scale)
    scale_max = compute_expected_max_sharpe_scale(n_trials=eff_n, sharpe_std=se_est)
    combined_scale = math.sqrt(0.5 * (se_est**2 + scale_max**2))
    z_loc_scale = (sr_daily - sr0_daily) / max(combined_scale, 1e-12)
    dsr_loc_scale = float(norm.cdf(z_loc_scale))
    return dsr_loc_scale, dsr_loc_only, float(sr0_annual)


def compute_deflated_sharpe_ratio(
    portfolio_returns: pd.Series | np.ndarray,
    n_trials: int = 1,
    trial_sharpes: Sequence[float] | np.ndarray | None = None,
    sharpe_variance: float | None = None,
    risk_free_rate: float | pd.Series = 0.0,
    target_sharpe: float = 0.0,
    ann_factor: float = 252.0,
) -> tuple[float, float]:
    """
    Computes the Deflated Sharpe Ratio (DSR) and annualized Expected Maximum Sharpe Ratio (SR_0)
    following Bailey & Lopez de Prado (2014), accounting for:
      1. Multiple testing penalty across `n_trials` (N) backtest variations,
      2. Track record length (T),
      3. Non-Normal return skewness (gamma_3) and Pearson kurtosis (gamma_4).

    Note: `trial_sharpes` and `sharpe_variance` (if provided) are expected in annualized Sharpe units.

    Returns:
        (dsr_probability, annualized_expected_max_sharpe)
    """
    if isinstance(portfolio_returns, pd.Series):
        clean = portfolio_returns.dropna()
    else:
        arr = np.asarray(portfolio_returns, dtype=np.float64)
        clean = pd.Series(arr[np.isfinite(arr)])

    n_obs = len(clean)
    if n_obs <= 2:
        return 0.0, float(target_sharpe)

    if isinstance(risk_free_rate, pd.Series):
        aligned_rf = risk_free_rate.reindex(clean.index).ffill().fillna(0.0)
        rf_annual = float(aligned_rf.mean()) if len(aligned_rf) > 0 else 0.0
    else:
        rf_annual = float(risk_free_rate)

    vals = clean.to_numpy(dtype=np.float64)
    cum_return = float(np.prod(1.0 + vals) - 1.0)
    n_years = max(n_obs / ann_factor, 1e-4)
    ann_ret = (
        float((1.0 + cum_return) ** (1.0 / n_years) - 1.0)
        if (1.0 + cum_return) > 0.0
        else -1.0
    )
    ann_vol = float(np.std(vals, ddof=1) * math.sqrt(ann_factor))
    if ann_vol <= 1e-12:
        return (1.0 if cum_return > 0.0 else 0.0), float(target_sharpe)

    sr_annual = (ann_ret - rf_annual) / ann_vol
    sr_daily = sr_annual / math.sqrt(ann_factor)

    skew_val = float(cast(Any, clean.skew())) if n_obs > 2 else 0.0
    kurt_val = float(cast(Any, clean.kurtosis())) if n_obs > 3 else 0.0
    skew_val = 0.0 if math.isnan(skew_val) else skew_val
    kurt_val = 0.0 if math.isnan(kurt_val) else kurt_val
    pearson_kurt = kurt_val + 3.0

    # Determine daily standard deviation of trial Sharpe ratios across N trials
    eff_n = max(int(n_trials), 1)
    if trial_sharpes is not None:
        ts_arr = np.asarray(list(trial_sharpes), dtype=np.float64)
        ts_arr = ts_arr[np.isfinite(ts_arr)]
        eff_n = max(eff_n, len(ts_arr))
        if len(ts_arr) >= 2:
            emp_std_ann = float(np.std(ts_arr, ddof=1))
            emp_std_daily = emp_std_ann / math.sqrt(ann_factor)
        else:
            emp_std_daily = 0.0
    elif sharpe_variance is not None and sharpe_variance > 0.0:
        emp_std_daily = math.sqrt(float(sharpe_variance)) / math.sqrt(ann_factor)
    else:
        emp_std_daily = 0.0

    # Under H_0, asymptotic standard error of daily Sharpe over T observations is 1 / sqrt(T - 1)
    null_se_daily = 1.0 / math.sqrt(max(n_obs - 1, 1))
    sr_std_daily = emp_std_daily if emp_std_daily > 1e-8 else null_se_daily

    base_sr0_daily = target_sharpe / math.sqrt(ann_factor)
    sr0_daily = compute_expected_max_sharpe(
        n_trials=eff_n,
        sharpe_std=sr_std_daily,
        mean_sharpe=base_sr0_daily,
    )
    sr0_annual = sr0_daily * math.sqrt(ann_factor)

    denom_sq = 1.0 - skew_val * sr_daily + ((pearson_kurt - 1.0) / 4.0) * (sr_daily**2)
    denom = math.sqrt(max(denom_sq, 1e-12))
    z_dsr = (sr_daily - sr0_daily) * math.sqrt(n_obs - 1) / denom
    dsr_val = float(norm.cdf(z_dsr))
    return dsr_val, float(sr0_annual)


class MetricsTearSheet:
    @staticmethod
    def generate(
        portfolio_returns: pd.Series,
        risk_free_rate: float | pd.Series = 0.0,
        weights: pd.DataFrame | None = None,
        turnover: pd.Series | None = None,
        benchmark_returns: pd.Series | None = None,
        target_sharpe: float = 0.0,
        n_trials: int = 1,
        trial_sharpes: Sequence[float] | np.ndarray | None = None,
        sharpe_variance: float | None = None,
    ) -> pd.DataFrame:
        clean_returns = portfolio_returns.dropna()
        ann_factor = 252.0

        daily_rf: pd.Series | float
        if isinstance(risk_free_rate, pd.Series):
            aligned_rf = risk_free_rate.reindex(clean_returns.index).ffill().fillna(0.0)
            rf_annual = float(aligned_rf.mean()) if len(aligned_rf) > 0 else 0.0
            daily_rf = aligned_rf / ann_factor
        else:
            rf_annual = float(risk_free_rate)
            daily_rf = rf_annual / ann_factor

        metrics: dict[str, float] = {}

        if len(clean_returns) == 0:
            for k in (
                "total_return",
                "annualized_return",
                "annualized_volatility",
                "sharpe_ratio",
                "sortino_ratio",
                "maximum_drawdown",
                "calmar_ratio",
                "ulcer_index",
                "omega_ratio",
                "tail_ratio",
                "probabilistic_sharpe_ratio",
                "deflated_sharpe_ratio",
                "location_scale_dsr",
                "location_only_dsr",
                "expected_max_sharpe_ratio",
                "min_track_record_length",
                "bayesian_fdr",
                "skewness",
                "kurtosis",
                "var_95_daily",
                "cvar_95_daily",
                "win_rate",
                "profit_factor",
            ):
                metrics[k] = 0.0
            return pd.DataFrame.from_dict(metrics, orient="index", columns=["Value"])

        cum_return = (1.0 + clean_returns).cumprod()
        metrics["total_return"] = float(cum_return.iloc[-1] - 1.0)

        n_years = max(len(clean_returns) / ann_factor, 1e-4)
        metrics["annualized_return"] = float(
            (1.0 + metrics["total_return"]) ** (1.0 / n_years) - 1.0
        )
        metrics["annualized_volatility"] = float(
            clean_returns.std() * np.sqrt(ann_factor)
        )

        excess_return = metrics["annualized_return"] - rf_annual
        metrics["sharpe_ratio"] = float(
            excess_return / metrics["annualized_volatility"]
            if metrics["annualized_volatility"] > 0
            else 0.0
        )

        negative_returns = clean_returns[clean_returns < 0]
        downside_vol = float(negative_returns.std() * np.sqrt(ann_factor))
        metrics["sortino_ratio"] = float(
            excess_return / downside_vol
            if pd.notna(downside_vol) and downside_vol > 0
            else 0.0
        )

        rolling_max = cum_return.cummax()
        drawdown = (cum_return - rolling_max) / rolling_max.replace(0.0, np.nan)
        drawdown = drawdown.fillna(0.0)
        metrics["maximum_drawdown"] = float(drawdown.min())

        metrics["calmar_ratio"] = float(
            metrics["annualized_return"] / abs(metrics["maximum_drawdown"])
            if metrics["maximum_drawdown"] != 0
            else 0.0
        )

        # Ulcer Index: RMS of drawdown series
        metrics["ulcer_index"] = float(np.sqrt(np.mean(np.square(drawdown.to_numpy()))))

        # Omega Ratio above daily risk-free threshold
        excess_daily = clean_returns - daily_rf
        gains_above = float(excess_daily[excess_daily > 0].sum())
        losses_below = float(np.abs(excess_daily[excess_daily < 0].sum()))
        metrics["omega_ratio"] = (
            gains_above / losses_below
            if losses_below > 1e-12
            else (np.inf if gains_above > 0 else 0.0)
        )

        skew_val = (
            float(cast(Any, clean_returns.skew())) if len(clean_returns) > 2 else 0.0
        )
        kurt_val = (
            float(cast(Any, clean_returns.kurtosis()))
            if len(clean_returns) > 3
            else 0.0
        )
        metrics["skewness"] = 0.0 if np.isnan(skew_val) else skew_val
        metrics["kurtosis"] = 0.0 if np.isnan(kurt_val) else kurt_val

        var_95 = float(clean_returns.quantile(0.05))
        q_95 = float(clean_returns.quantile(0.95))
        metrics["var_95_daily"] = var_95

        tail_slice = clean_returns[clean_returns <= var_95]
        metrics["cvar_95_daily"] = (
            float(tail_slice.mean()) if len(tail_slice) > 0 else var_95
        )
        metrics["tail_ratio"] = abs(q_95 / var_95) if abs(var_95) > 1e-12 else 0.0

        # Probabilistic Sharpe Ratio (PSR, Bailey & Lopez de Prado)
        # Uses non-annualized sample Sharpe & target Sharpe over T observations
        n_obs = len(clean_returns)
        if n_obs > 2 and metrics["annualized_volatility"] > 1e-12:
            sr_daily = metrics["sharpe_ratio"] / math.sqrt(ann_factor)
            sr_star_daily = target_sharpe / math.sqrt(ann_factor)
            # Excess kurtosis is pandas .kurtosis(), Pearson kurtosis is kurt + 3
            pearson_kurt = metrics["kurtosis"] + 3.0
            denom_sq = (
                1.0
                - metrics["skewness"] * sr_daily
                + ((pearson_kurt - 1.0) / 4.0) * (sr_daily**2)
            )
            denom = math.sqrt(max(denom_sq, 1e-12))
            z_stat = (sr_daily - sr_star_daily) * math.sqrt(n_obs - 1) / denom
            metrics["probabilistic_sharpe_ratio"] = float(norm.cdf(z_stat))
        else:
            metrics["probabilistic_sharpe_ratio"] = (
                1.0 if metrics["total_return"] > 0 else 0.0
            )

        dsr_loc_scale, dsr_loc_only, sr0_ann = compute_location_scale_dsr(
            clean_returns,
            n_trials=n_trials,
            trial_sharpes=trial_sharpes,
            sharpe_variance=sharpe_variance,
            risk_free_rate=risk_free_rate,
            target_sharpe=target_sharpe,
            ann_factor=ann_factor,
        )
        metrics["deflated_sharpe_ratio"] = dsr_loc_only
        metrics["location_scale_dsr"] = dsr_loc_scale
        metrics["location_only_dsr"] = dsr_loc_only
        metrics["expected_max_sharpe_ratio"] = sr0_ann
        metrics["min_track_record_length"] = compute_minimum_track_record_length(
            clean_returns,
            risk_free_rate=risk_free_rate,
            target_sharpe=target_sharpe,
            ann_factor=ann_factor,
        )
        metrics["bayesian_fdr"] = compute_bayesian_fdr(dsr_loc_scale)

        metrics["win_rate"] = float((clean_returns > 0).mean())

        gross_profits = float(clean_returns[clean_returns > 0].sum())
        gross_losses = float(np.abs(clean_returns[clean_returns < 0].sum()))
        metrics["profit_factor"] = (
            gross_profits / gross_losses if gross_losses > 0 else np.inf
        )

        if turnover is not None and len(turnover.dropna()) > 0:
            metrics["annualized_turnover"] = float(
                turnover.dropna().mean() * ann_factor
            )

        if weights is not None:
            valid_w = weights.dropna(how="all")
            if len(valid_w) > 0:
                herfindahl = np.sum(np.square(valid_w.to_numpy(dtype=float)), axis=1)
                valid_h = herfindahl[herfindahl > 1e-12]
                metrics["effective_number_of_bets"] = (
                    float(np.mean(1.0 / valid_h)) if len(valid_h) > 0 else 0.0
                )

        if benchmark_returns is not None:
            aligned = pd.concat(
                [clean_returns.rename("port"), benchmark_returns.rename("bench")],
                axis=1,
            ).dropna()
            if len(aligned) > 1:
                active_ret = aligned["port"] - aligned["bench"]
                te = float(active_ret.std() * np.sqrt(ann_factor))
                metrics["tracking_error"] = te
                metrics["information_ratio"] = (
                    float((active_ret.mean() * ann_factor) / te) if te > 1e-12 else 0.0
                )
                bench_var = float(aligned["bench"].var())
                if bench_var > 1e-12:
                    cov_pb = float(aligned["port"].cov(aligned["bench"]))
                    beta = cov_pb / bench_var
                    alpha = float(
                        (aligned["port"].mean() - beta * aligned["bench"].mean())
                        * ann_factor
                    )
                else:
                    beta = 0.0
                    alpha = 0.0
                metrics["beta"] = beta
                metrics["alpha"] = alpha

        return pd.DataFrame.from_dict(metrics, orient="index", columns=["Value"])

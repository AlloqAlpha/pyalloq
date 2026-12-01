"""Empirical leakage, randomization, calibration, and NNLS attribution diagnostics."""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence
from dataclasses import dataclass

import numpy as np
import pandas as pd
from pyalloq_core.data import MarketData
from scipy.optimize import nnls
from scipy.stats import spearmanr

from pyalloq_agents.pit.documents import DocumentCorpus, TextDocument


@dataclass(frozen=True, slots=True)
class CounterfactualFlipReport:
    """Measures prediction sensitivity under counterfactual headline perturbation."""

    n_assets: int
    n_flipped_signs: int
    flip_rate: float
    mean_abs_shift: float


class CounterfactualPerturbationTester:
    """Detects parametric memorization via counterfactual input perturbation (*Profit Mirage*).

    Swaps positive/negative financial polarity words inside a frozen
    :class:`DocumentCorpus` and measures how strongly the agentic translator's
    outputs respond. A model relying purely on memorized pre-training weights
    exhibits near-zero flip rate even when headlines invert polarity.
    """

    _SWAP_PAIRS: tuple[tuple[str, str], ...] = (
        ("beat", "miss"),
        ("upgrade", "downgrade"),
        ("surge", "slump"),
        ("strong", "weak"),
        ("growth", "decline"),
        ("bullish", "bearish"),
        ("outperform", "underperform"),
    )

    @classmethod
    def invert_text(cls, text: str) -> str:
        """Invert financial polarity keywords deterministically."""
        tokens = text.split()
        mapping: dict[str, str] = {}
        for a, b in cls._SWAP_PAIRS:
            mapping[a] = b
            mapping[b] = a
            mapping[a.capitalize()] = b.capitalize()
            mapping[b.capitalize()] = a.capitalize()
        out = [mapping.get(tok, tok) for tok in tokens]
        return " ".join(out)

    @classmethod
    def perturb_corpus(cls, corpus: DocumentCorpus) -> DocumentCorpus:
        """Create a counterfactually polarity-flipped copy of ``corpus``."""
        flipped = [
            TextDocument(
                doc_id=f"{d.doc_id}_CF",
                published_at=d.published_at,
                source=d.source,
                title=cls.invert_text(d.title),
                body=cls.invert_text(d.body),
                tickers=d.tickers,
                metadata=dict(d.metadata),
            )
            for d in corpus
        ]
        return DocumentCorpus(flipped)

    @staticmethod
    def compare_series(
        original: pd.Series, perturbed: pd.Series
    ) -> CounterfactualFlipReport:
        """Compare original vs perturbed asset view/score series."""
        aligned = pd.concat([original, perturbed], axis=1, join="inner").dropna()
        if aligned.empty:
            return CounterfactualFlipReport(
                n_assets=0, n_flipped_signs=0, flip_rate=0.0, mean_abs_shift=0.0
            )
        v1 = aligned.iloc[:, 0].to_numpy(dtype=np.float64)
        v2 = aligned.iloc[:, 1].to_numpy(dtype=np.float64)
        flipped = int(np.sum((v1 * v2) < 0.0))
        return CounterfactualFlipReport(
            n_assets=len(v1),
            n_flipped_signs=flipped,
            flip_rate=float(flipped) / float(len(v1)),
            mean_abs_shift=float(np.mean(np.abs(v1 - v2))),
        )


@dataclass(frozen=True, slots=True)
class MonteCarloNullResult:
    """Empirical p-value and percentile rank against random portfolio draws."""

    observed_sharpe: float
    null_mean_sharpe: float
    null_std_sharpe: float
    percentile_rank: float
    empirical_p_value: float
    n_draws: int


class MonteCarloNullEvaluator:
    """Monte Carlo random-selection & same-sector null test (Fatouros & Metaxas, 2026)."""

    def __init__(self, *, n_draws: int = 1000, seed: int = 42) -> None:
        self.n_draws = max(50, int(n_draws))
        self.seed = int(seed)

    def evaluate(
        self,
        data: MarketData,
        *,
        observed_returns: pd.Series,
        n_picks: int | None = None,
        ann_factor: float = 252.0,
    ) -> MonteCarloNullResult:
        """Compare ``observed_returns`` Sharpe against ``n_draws`` random equal-weight portfolios."""
        rets_df = data.prices.pct_change().dropna()
        common_idx = rets_df.index.intersection(observed_returns.dropna().index)
        if len(common_idx) < 5:
            return MonteCarloNullResult(
                observed_sharpe=0.0,
                null_mean_sharpe=0.0,
                null_std_sharpe=0.0,
                percentile_rank=0.5,
                empirical_p_value=1.0,
                n_draws=self.n_draws,
            )

        sub_rets = rets_df.loc[common_idx].to_numpy(dtype=np.float64)
        obs = observed_returns.loc[common_idx].to_numpy(dtype=np.float64)
        obs_sd = float(np.std(obs, ddof=1))
        obs_sr = (
            (float(np.mean(obs)) / obs_sd * math.sqrt(ann_factor))
            if obs_sd > 1e-12
            else 0.0
        )

        n_assets = sub_rets.shape[1]
        k = max(
            1, min(n_assets, n_picks if n_picks is not None else max(1, n_assets // 2))
        )
        rng = np.random.default_rng(self.seed)

        null_sharpes = np.zeros(self.n_draws, dtype=np.float64)
        scale = math.sqrt(ann_factor)
        for d in range(self.n_draws):
            idx = rng.choice(n_assets, size=k, replace=False)
            p_r = np.mean(sub_rets[:, idx], axis=1)
            sd = float(np.std(p_r, ddof=1))
            null_sharpes[d] = (float(np.mean(p_r)) / sd * scale) if sd > 1e-12 else 0.0

        pct = float(np.mean(null_sharpes <= obs_sr))
        p_val = float(np.mean(null_sharpes >= obs_sr))
        return MonteCarloNullResult(
            observed_sharpe=obs_sr,
            null_mean_sharpe=float(np.mean(null_sharpes)),
            null_std_sharpe=float(np.std(null_sharpes, ddof=1)),
            percentile_rank=pct,
            empirical_p_value=p_val,
            n_draws=self.n_draws,
        )


def compute_cross_sectional_icir(
    predicted_scores: pd.DataFrame,
    forward_returns: pd.DataFrame,
) -> tuple[pd.Series, float, float]:
    """Compute per-date Spearman rank IC series, mean IC, and ICIR."""
    common_dates = predicted_scores.index.intersection(forward_returns.index)
    common_cols = predicted_scores.columns.intersection(forward_returns.columns)
    if len(common_dates) == 0 or len(common_cols) < 3:
        return pd.Series(dtype=float), 0.0, 0.0

    ics: list[float] = []
    valid_dates: list[pd.Timestamp] = []
    for dt_idx in common_dates:
        s1 = predicted_scores.loc[dt_idx, common_cols]
        s2 = forward_returns.loc[dt_idx, common_cols]
        pair = pd.concat([s1, s2], axis=1).dropna()
        if len(pair) < 3:
            continue
        corr, _ = spearmanr(pair.iloc[:, 0].to_numpy(), pair.iloc[:, 1].to_numpy())
        if math.isfinite(float(corr)):
            ics.append(float(corr))
            valid_dates.append(pd.Timestamp(dt_idx))

    if not ics:
        return pd.Series(dtype=float), 0.0, 0.0
    ic_ser = pd.Series(ics, index=pd.DatetimeIndex(valid_dates), name="rank_ic")
    mean_ic = float(ic_ser.mean())
    std_ic = float(ic_ser.std(ddof=1)) if len(ic_ser) > 1 else 0.0
    icir = mean_ic / std_ic if std_ic > 1e-12 else 0.0
    return ic_ser, mean_ic, icir


def compute_nnls_specialist_attribution(
    specialist_returns: pd.DataFrame,
    target_returns: pd.Series,
    *,
    regimes: pd.Series | None = None,
) -> pd.DataFrame:
    """Decompose aggregate signal returns across specialist agents via NNLS by regime."""
    common = specialist_returns.index.intersection(target_returns.dropna().index)
    if len(common) < 3 or specialist_returns.empty:
        return pd.DataFrame(
            columns=["regime", *list(specialist_returns.columns), "residual_norm"]
        )

    x_full = specialist_returns.loc[common].fillna(0.0)
    y_full = target_returns.loc[common].fillna(0.0)
    regime_labels = (
        regimes.reindex(common).fillna("all")
        if regimes is not None
        else pd.Series("all", index=common)
    )

    rows: list[dict[str, float | str]] = []
    for reg_val in regime_labels.unique():
        mask = regime_labels == reg_val
        x_mat = x_full.loc[mask].to_numpy(dtype=np.float64)
        y_vec = y_full.loc[mask].to_numpy(dtype=np.float64)
        if len(y_vec) < 2:
            continue
        coefs, rnorm = nnls(x_mat, y_vec)
        tot = float(np.sum(coefs))
        norm_coefs = coefs / tot if tot > 1e-12 else coefs
        row: dict[str, float | str] = {"regime": str(reg_val)}
        for col, c_val in zip(specialist_returns.columns, norm_coefs, strict=True):
            row[str(col)] = float(c_val)
        row["residual_norm"] = float(rnorm)
        rows.append(row)
    return pd.DataFrame(rows)


def compute_expected_calibration_error(
    confidences: Sequence[float],
    outcomes: Sequence[bool],
    *,
    n_bins: int = 10,
) -> float:
    """Compute binned Expected Calibration Error (ECE) for verbal LLM confidence."""
    if not confidences or len(confidences) != len(outcomes):
        return 0.0
    confs = np.clip(np.asarray(confidences, dtype=np.float64), 0.0, 1.0)
    accs = np.asarray(outcomes, dtype=np.float64)
    n = len(confs)
    bins = np.linspace(0.0, 1.0, max(2, int(n_bins)) + 1)
    ece = 0.0
    for b_idx in range(len(bins) - 1):
        low, high = bins[b_idx], bins[b_idx + 1]
        if b_idx == len(bins) - 2:
            in_bin = (confs >= low) & (confs <= high)
        else:
            in_bin = (confs >= low) & (confs < high)
        cnt = int(np.sum(in_bin))
        if cnt == 0:
            continue
        avg_conf = float(np.mean(confs[in_bin]))
        avg_acc = float(np.mean(accs[in_bin]))
        ece += (float(cnt) / float(n)) * abs(avg_acc - avg_conf)
    return float(ece)


PerturbFn = Callable[[DocumentCorpus], DocumentCorpus]

__all__ = [
    "CounterfactualFlipReport",
    "CounterfactualPerturbationTester",
    "MonteCarloNullEvaluator",
    "MonteCarloNullResult",
    "PerturbFn",
    "compute_cross_sectional_icir",
    "compute_expected_calibration_error",
    "compute_nnls_specialist_attribution",
]

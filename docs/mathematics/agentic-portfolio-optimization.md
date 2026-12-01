# Agentic Portfolio Optimization Mathematics

This page documents the mathematical formulations bridging qualitative `pyalloq-agents` outputs to deterministic `pyalloq-core` solvers.

## 1. Multi-Sample Black-Litterman View Calibration

For asset universe \(i \in \{1, \dots, N\}\) and \(S \ge 1\) independent stochastic samples across heterogeneous model adapters \(\{m_s\}_{s=1}^S\), `LLMBlackLittermanViews` records annualized expected return views \(q_{i,s} \in [-0.80, +0.80]\) and confidence scores \(c_{i,s} \in [0, 1]\).

Cross-sample calibrated mean and disagreement-inflated uncertainty follow Lee et al. (2025):

$$
\bar{q}_i = \frac{1}{S} \sum_{s=1}^S q_{i,s}, \qquad
\bar{c}_i = \frac{1}{S} \sum_{s=1}^S c_{i,s}
$$

$$
\Omega_{ii} = \max\!\left(\Omega_{\text{floor}},\; \frac{1}{\max(\bar{c}_i, 0.05)} \cdot \widehat{\operatorname{Var}}_s(q_{i,\cdot}) + \sigma_{\text{base}}^2 (1 - \bar{c}_i)\right)
$$

When historical view and asset covariance matrices \(\{\Omega_t, \Sigma_t\}\) are available, the adaptive prior-scaling hyperparameter is calibrated as:

$$
\tau_{\text{init}} = \operatorname{clip}\!\left(\frac{1}{T} \sum_{t=1}^T \frac{\operatorname{mean}(\operatorname{diag}(\Omega_t))}{\operatorname{mean}(|\Sigma_t|)},\; 10^{-4},\; 1.0\right)
$$

When all assets abstain or upstream adapters fail under fail-safe mode, `LLMBlackLittermanViews` degrades cleanly to the CAPM implied equilibrium prior \(\Pi = \delta \Sigma w_{\text{eq}}\).

## 2. Ordinal Entropy Pooling

To avoid unstable LLM cardinal return forecasts, `OrdinalEntropyRankingViews` aggregates heterogeneous asset rankings via **Borda scoring**:

$$
B_i = \sum_{s=1}^S \left(N - \operatorname{rank}_s(i)\right)
$$

Ordered rankings emit pairwise **Meucci relative views** \(X_{\text{win}} \succ X_{\text{lose}} + \delta_{\text{min}}\) solved via minimum relative entropy (Kullback-Leibler divergence):

$$
\mathbf{p}^* = \arg\min_{\mathbf{p} \in \Delta^M} \sum_{m=1}^M p_m \ln\!\left(\frac{p_m}{q_m}\right)
\quad \text{s.t.} \quad \mathbb{E}_{\mathbf{p}}[V(X)] \ge \mathbf{v}_{\text{target}}
$$

If solver divergence exceeds `max_kl_divergence` or optimization is infeasible, probability weights revert safely to the uniform prior \(\mathbf{q}\).

## 3. News-Graph Covariance Shrinkage

Given causal documents visible at time \(t\), `NewsGraphCovarianceEstimator` extracts signed relational edges \(e_{ij} \in \{\text{supplier}, \text{customer}, \text{competitor}, \text{shared\_event}\}\) into a symmetric normalized adjacency matrix \(A^{(t)} \in [-1, 1]^{N \times N}\) with zero diagonal. Cross-sectional node features (mean return, volatility, momentum, degree) undergo optional graph diffusion (or custom `gnn_refiner`) into structural correlation \(R_{\text{news}}^{(t)}\) blended with empirical Ledoit-Wolf volatility and covariance \(\Sigma_{\text{emp}}^{(t)}\):

$$
\Sigma_{\text{graph}}^{(t)} = \operatorname{diag}(\hat{\sigma})\, R_{\text{news}}^{(t)} \operatorname{diag}(\hat{\sigma}), \qquad
\Sigma_{\text{out}}^{(t)} = \Pi_{\mathcal{S}_+^N}\!\left((1 - \alpha)\,\Sigma_{\text{graph}}^{(t)} + \alpha\,\Sigma_{\text{emp}}^{(t)}\right)
$$

where \(\Pi_{\mathcal{S}_+^N}(\cdot)\) projects onto the positive semidefinite cone via eigenvalue floor clipping.

## 4. Anti-Sycophancy Bounded Debate

`BoundedDebateGraph` bounds multi-round specialist deliberation using cross-agent **Jensen-Shannon Divergence**:

$$
\operatorname{JSD}\!\left(P_1, \dots, P_K\right) = H\!\left(\frac{1}{K}\sum_{k=1}^K P_k\right) - \frac{1}{K}\sum_{k=1}^K H(P_k)
$$

where \(P_k\) is each analyst's `(bearish, neutral, bullish)` distribution vector. Consensus collapse below `min_jsd_floor` triggers explicit `sycophancy_collapse` diagnostics (`CRITDiagnostic`), preserving contradictory evidence retention rather than premature averaging.

## 5. Tempered Bayesian LLM Regime Detection

Given quantitative Markov-filter state prediction \(\mathbf{p}_{\text{quant}, t}\) and sparse decision-time qualitative regime likelihood \(\mathbf{p}_{\text{llm}, t}\) with tempering exponent \(\eta \in [0, 1]\), `BayesianLLMRegimeDetector` computes the Bayes-tempered posterior on \(\Delta^K\):

$$
p_{\text{post}, t}(k) \propto p_{\text{quant}, t}(k) \cdot \left(p_{\text{llm}, t}(k)\right)^\eta, \qquad k \in \{0, \dots, K-1\}
$$

setting \(\eta = 0\) strictly recovers the pure quantitative Markov filter, while **Belief-at-Risk** quantifies epistemic divergence between prior and posterior regime beliefs.

## 6. Signed-Trust Aggregation & IPS Convex Projection

- **Signed-Trust Three-Sleeve Safety (`SignedTrustSafetyWrapper`)**: Guards against silent regime polarity flips by maintaining three causal shadow sleeves—**Follow** (\(w_{\text{follow}}\)), **Reverse** (\(\Pi_{\Delta}(2/N - w_{\text{follow}})\)), and **Safe** (`InverseVolSafeAllocator`)—combined online via `FixedShareStrategy` with one-sided evidence gating and delayed collateral decay toward the safe anchor.
- **IPS Feasibility Projection (`IPSComputabilityValidator`)**: Guarantees mandate compliance inside the convex feasible polytope \(\mathcal{C}_{\text{IPS}}\) (min/max volatility, tracking error, asset bounds, turnover, leverage, cash buffer, restricted list) via exact Euclidean projection (solved by SLSQP with deterministic box-simplex fallback):

$$
w^* = \arg\min_{w \in \mathcal{C}_{\text{IPS}}} \frac{1}{2} \| w - \tilde{w} \|_2^2
$$

## 7. TradeLens, CBS, Ledoit-Wolf & DSR Evaluation

- **TradeLens Decomposed Return**: Gross portfolio return \(R_p\) is partitioned into systemic benchmark return \(R_{\text{sys}}\), asset selection alpha \(R_{\text{asset}}\), and tactical timing alpha \(R_{\text{timing}}\) so that \(R_{\text{sys}} + R_{\text{asset}} + R_{\text{timing}} = R_p\), adjusted across AUM tiers \(A \in \{\$1\text{M}, \$10\text{M}, \$50\text{M}, \$250\text{M}\}\) by LLM dollar cost \(\text{bps}(A) = 10^4 \cdot \frac{\text{USD}_{\text{llm}}}{A}\).
- **Coordination Benefit-to-Spread (CBS)**: Coordination overhead is viable only when expected gross alpha gain exceeds trading friction threshold multiples relative to half-spread `half_spread_bps`.
- **Ledoit-Wolf (2008) HAC Sharpe Difference**: Studentized asymptotic variance accounting for return autocorrelation tests \(H_0: \text{SR}_A = \text{SR}_B\), with family-wise Holm-Bonferroni correction across ablation panels.

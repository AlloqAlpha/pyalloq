# Optimizers API Reference

---

## Classical Allocators

### EqualWeightAllocator

::: pyalloq.classical.optimizers.naive.EqualWeightAllocator

---

### InverseVolatilityAllocator

::: pyalloq.classical.optimizers.naive.InverseVolatilityAllocator

---

### MarketCapWeightAllocator

::: pyalloq.classical.optimizers.naive.MarketCapWeightAllocator

---

### RandomAllocator

::: pyalloq.classical.optimizers.naive.RandomAllocator

---

### MarkowitzAllocator

::: pyalloq.classical.optimizers.markowitz.MarkowitzAllocator

---

### MeanCVaRAllocator

::: pyalloq.classical.optimizers.cvar.MeanCVaRAllocator

---

### CDaRAllocator

::: pyalloq.classical.optimizers.cvar.CDaRAllocator

---

### WassersteinDROAllocator

::: pyalloq.classical.optimizers.wasserstein_dro.WassersteinDROAllocator

---

### RiskParityAllocator

::: pyalloq.classical.optimizers.risk_parity.RiskParityAllocator

---

### RiskBudgetingAllocator

::: pyalloq.classical.optimizers.risk_budgeting.RiskBudgetingAllocator

---

### MaxDiversificationAllocator

::: pyalloq.classical.optimizers.max_diversification.MaxDiversificationAllocator

---

## Multi-Period & Scenario Allocators

### MultiPeriodMPCAllocator

::: pyalloq.classical.optimizers.multi_period.MultiPeriodMPCAllocator

---

### StochasticScenarioMPCAllocator

::: pyalloq.classical.optimizers.stochastic_mpc.StochasticScenarioMPCAllocator

---

## Machine Learning Allocators

### HRPAllocator

::: pyalloq.ml.optimizers.hrp.HRPAllocator

---

### HERCAllocator

::: pyalloq.ml.optimizers.herc.HERCAllocator

---

### NCOAllocator

::: pyalloq.ml.optimizers.nco.NCOAllocator

---

### BayesianHRPAllocator

::: pyalloq.ml.optimizers.bhrp.BayesianHRPAllocator

---

### SpectralLaplacianHRPAllocator

::: pyalloq.ml.optimizers.hrp.SpectralLaplacianHRPAllocator

---

## Differentiable Deep Learning KKT Layers

### DifferentiableRiskParityLayer

::: pyalloq.dl.layers.fragility_kkt.DifferentiableRiskParityLayer

---

### DifferentiableCVaRLayer

::: pyalloq.dl.layers.fragility_kkt.DifferentiableCVaRLayer

---

### MDFPOptimizationLayer

::: pyalloq.dl.layers.mdfp.MDFPOptimizationLayer

---

### DifferentiableKKTAllocatorModule

::: pyalloq.dl.layers.fragility_kkt.DifferentiableKKTAllocatorModule

---

### BasePolicyNetwork

::: pyalloq.dl.layers.fragility_kkt.BasePolicyNetwork

---

### UnifiedE2EPolicyNetwork

::: pyalloq.dl.policy.UnifiedE2EPolicyNetwork

---

### SetTransformerPolicyNet

Documented in [Deep Learning API Reference](dl.md#pyalloq.dl.estimators.e2e.models.set_policy.SetTransformerPolicyNet).

---

### CappedSimplexProjection

::: pyalloq.dl.estimators.e2e.models.set_policy.CappedSimplexProjection

---

### MaskedDirichletCashHead

::: pyalloq.dl.estimators.e2e.models.set_policy.MaskedDirichletCashHead

---

### DollarNeutralStatArbHead

::: pyalloq.dl.estimators.e2e.models.set_policy.DollarNeutralStatArbHead

---

### VolTargetedContinuousRiskHead

::: pyalloq.dl.estimators.e2e.models.set_policy.VolTargetedContinuousRiskHead

---

### ConvTransformerAllocator

::: pyalloq.dl.estimators.e2e.models.c_stan.ConvTransformerAllocator

---

### SignatureMMDRegimeGate

::: pyalloq.rl.thermodynamics.SignatureMMDRegimeGate

---

### ExploratoryRegimeMVAllocator

::: pyalloq.rl.exploratory_mv.ExploratoryRegimeMVAllocator

---

### WonhamRegimeFilter

::: pyalloq.rl.exploratory_mv.WonhamRegimeFilter

---

## Conformal, Meta-Ensemble & Regime-Switching Allocators

::: pyalloq.classical.optimizers.conformal.RiskCertificate

::: pyalloq.classical.optimizers.conformal.CPPSAllocator

::: pyalloq.classical.optimizers.conformal.ConformalKellyOverlay

::: pyalloq.classical.optimizers.conformal.ConformalSafetyGateAllocator

::: pyalloq.classical.optimizers.ensemble.EnsembleAllocator

::: pyalloq.classical.optimizers.regime_switching.RollingGaussianHMMDetector

::: pyalloq.classical.optimizers.regime_switching.RegimeSwitchingAllocator

# Core API Reference

This page auto-generates documentation from the `pyalloq-core` package docstrings.

---

## MarketData & ScenarioMarketData

::: pyalloq_core.data.MarketData

::: pyalloq_core.data.ScenarioMarketData

---

## Documents & Agent Telemetry Contracts

::: pyalloq_core.documents.CausalityClock

::: pyalloq_core.documents.TextDocument

::: pyalloq_core.documents.DocumentCorpus

::: pyalloq_core.telemetry.AgentTrace

::: pyalloq_core.telemetry.DebateTraceEntry

::: pyalloq_core.telemetry.RegimeTraceEntry

::: pyalloq_core.telemetry.SafetyInterventionEntry

::: pyalloq_core.telemetry.AuditBurnEntry

---

## Results

::: pyalloq_core.results.OptimizationResult

::: pyalloq_core.results.MultiPeriodOptimizationResult

::: pyalloq_core.results.BacktestResult

::: pyalloq_core.results.MonteCarloResult

::: pyalloq_core.results.RegimeState

---

## Discrete Share Allocation

::: pyalloq_core.discrete.DiscreteShareAllocator

::: pyalloq_core.discrete.DiscreteAllocationResult

---

## StrategyPipeline & Execution Engines

::: pyalloq_core.pipeline.StrategyPipeline

::: pyalloq_core.engines.ParallelMonteCarloEngine

::: pyalloq_core.engines.MonteCarloEngine

---

## Interfaces

### BaseAllocator

::: pyalloq_core.interfaces.BaseAllocator

### BaseReturnEstimator

::: pyalloq_core.interfaces.BaseReturnEstimator

### BaseCovarianceEstimator

::: pyalloq_core.interfaces.BaseCovarianceEstimator

### BaseViewGenerator

::: pyalloq_core.interfaces.BaseViewGenerator

### BaseScenarioGenerator

::: pyalloq_core.interfaces.BaseScenarioGenerator

### BaseScenarioEstimator

::: pyalloq_core.interfaces.BaseScenarioEstimator

### BaseRegimeDetector

::: pyalloq_core.interfaces.BaseRegimeDetector

---

## Conformal Risk & Calibration

::: pyalloq_core.conformal.ConformalPIDCalibrator

::: pyalloq_core.conformal.ConformalRiskController

---

## Online Meta-Weighting Strategies

::: pyalloq_core.meta.BaseMetaWeightingStrategy

::: pyalloq_core.meta.AdaHedgeStrategy

::: pyalloq_core.meta.FixedShareStrategy

::: pyalloq_core.meta.CBCEStrategy

::: pyalloq_core.meta.AdaNormalHedgeStrategy

::: pyalloq_core.meta.DualScaledSwitchingCostStrategy

::: pyalloq_core.meta.CADTSBanditStrategy

::: pyalloq_core.meta.BPDSMetaStrategy

::: pyalloq_core.meta.EllipticalShrinkageStrategy

---

## Enums & Utilities

::: pyalloq_core.enums

::: pyalloq_core.utils

"""Evaluation, TradeLens cost accounting, statistical tests, controls, and stress suite."""

from pyalloq_agents.evaluation.baselines import (
    EqualWeightBaseline,
    InverseVolBaseline,
    SimpleEmpiricalCovEstimator,
    SimpleMeanReturnEstimator,
)
from pyalloq_agents.evaluation.benchmark import (
    AgentBenchmarkReport,
    AgentBenchmarkSuite,
    StrategyFactory,
    run_agent_backtest,
)
from pyalloq_agents.evaluation.controls import (
    LeaveOneOutAblator,
    NoNewsCorpus,
    ShuffledNewsCorpus,
)
from pyalloq_agents.evaluation.costs import (
    CBSDiagnostic,
    CBSThresholdEvaluator,
    CostEstimate,
    TradeLensCostAccountant,
    TradeLensReport,
    build_cost_estimate,
)
from pyalloq_agents.evaluation.diagnostics import (
    CounterfactualFlipReport,
    CounterfactualPerturbationTester,
    MonteCarloNullEvaluator,
    MonteCarloNullResult,
    compute_cross_sectional_icir,
    compute_expected_calibration_error,
    compute_nnls_specialist_attribution,
)
from pyalloq_agents.evaluation.ledger import AgentAuditRecord, AuditLedger
from pyalloq_agents.evaluation.sanitizer import (
    CatalystCorroborator,
    PromptInjectionSanitizer,
    SanitizedTextResult,
)
from pyalloq_agents.evaluation.stats import (
    SharpeDifferenceResult,
    apply_holm_bonferroni,
    ledoit_wolf_sharpe_diff,
)
from pyalloq_agents.evaluation.stress import AdversarialStressRunner, StressTestReport

__all__ = [
    "AdversarialStressRunner",
    "AgentAuditRecord",
    "AgentBenchmarkReport",
    "AgentBenchmarkSuite",
    "AuditLedger",
    "CBSDiagnostic",
    "CBSThresholdEvaluator",
    "CatalystCorroborator",
    "CostEstimate",
    "CounterfactualFlipReport",
    "CounterfactualPerturbationTester",
    "EqualWeightBaseline",
    "InverseVolBaseline",
    "LeaveOneOutAblator",
    "MonteCarloNullEvaluator",
    "MonteCarloNullResult",
    "NoNewsCorpus",
    "PromptInjectionSanitizer",
    "SanitizedTextResult",
    "SharpeDifferenceResult",
    "ShuffledNewsCorpus",
    "SimpleEmpiricalCovEstimator",
    "SimpleMeanReturnEstimator",
    "StrategyFactory",
    "StressTestReport",
    "TradeLensCostAccountant",
    "TradeLensReport",
    "apply_holm_bonferroni",
    "build_cost_estimate",
    "compute_cross_sectional_icir",
    "compute_expected_calibration_error",
    "compute_nnls_specialist_attribution",
    "ledoit_wolf_sharpe_diff",
    "run_agent_backtest",
]

"""PyAlloq agentic portfolio optimization (BYOM orchestration & leakage-audited backtesting)."""

from __future__ import annotations

import logging
import os
import warnings
from importlib.metadata import PackageNotFoundError, version

from pyalloq_agents.committees import (
    BoundedDebateGraph,
    DebateViewGenerator,
    HeterogeneousSensibleScreener,
    ScreenedPipeline,
    SpecialistSpec,
)
from pyalloq_agents.config import DecisionClock, FallbackPolicy, UsageLimits
from pyalloq_agents.context import AgentRunContext
from pyalloq_agents.errors import AgentError, FallbackReason
from pyalloq_agents.evaluation import (
    AdversarialStressRunner,
    AgentBenchmarkSuite,
    run_agent_backtest,
)
from pyalloq_agents.evolution import (
    ASTSafetyValidator,
    DockerSandbox,
    EvolutionEngine,
    EvolutionReport,
    PromotionPolicy,
    SandboxedAllocator,
    SandboxedReturnEstimator,
    SubprocessSandbox,
)
from pyalloq_agents.models import (
    BaseModelAdapter,
    DeterministicTestModel,
    ModelFallbackRouter,
    OpenAICompatibleAdapter,
    as_model_adapter,
    openrouter_adapter,
)
from pyalloq_agents.pit import (
    AgentMarketData,
    DocumentCorpus,
    PiTContextGate,
    ReplayCache,
    TextDocument,
)
from pyalloq_agents.routers import (
    BayesianLLMRegimeDetector,
    ContestWeightingMetaStrategy,
    DrawdownCircuitBreakerAllocator,
    RegimeStateActionController,
    RetrievalLLMMetaStrategy,
    SignedTrustSafetyWrapper,
)
from pyalloq_agents.translators import (
    LLMBlackLittermanViews,
    NewsGraphCovarianceEstimator,
    OrdinalEntropyRankingViews,
)

logging.getLogger("pyalloq_agents").addHandler(logging.NullHandler())

try:
    __version__ = version("pyalloq-agents")
except PackageNotFoundError:  # pragma: no cover
    __version__ = "0.1.26"


class ExperimentalWarning(UserWarning):
    """Warning emitted on import while ``pyalloq-agents`` API stabilizes toward 0.3.0."""


if os.environ.get("PYALLOQ_AGENTS_SILENCE_EXPERIMENTAL", "").strip() not in (
    "1",
    "true",
    "TRUE",
):
    warnings.warn(
        "pyalloq-agents is experimental prior to 0.3.0; APIs may evolve. "
        "Set PYALLOQ_AGENTS_SILENCE_EXPERIMENTAL=1 to silence this warning.",
        ExperimentalWarning,
        stacklevel=2,
    )

__all__ = [
    "ASTSafetyValidator",
    "AdversarialStressRunner",
    "AgentBenchmarkSuite",
    "AgentError",
    "AgentMarketData",
    "AgentRunContext",
    "BaseModelAdapter",
    "BayesianLLMRegimeDetector",
    "BoundedDebateGraph",
    "ContestWeightingMetaStrategy",
    "DebateViewGenerator",
    "DecisionClock",
    "DeterministicTestModel",
    "DockerSandbox",
    "DocumentCorpus",
    "DrawdownCircuitBreakerAllocator",
    "EvolutionEngine",
    "EvolutionReport",
    "ExperimentalWarning",
    "FallbackPolicy",
    "FallbackReason",
    "HeterogeneousSensibleScreener",
    "LLMBlackLittermanViews",
    "ModelFallbackRouter",
    "NewsGraphCovarianceEstimator",
    "OpenAICompatibleAdapter",
    "OrdinalEntropyRankingViews",
    "PiTContextGate",
    "PromotionPolicy",
    "RegimeStateActionController",
    "ReplayCache",
    "RetrievalLLMMetaStrategy",
    "SandboxedAllocator",
    "SandboxedReturnEstimator",
    "ScreenedPipeline",
    "SignedTrustSafetyWrapper",
    "SpecialistSpec",
    "SubprocessSandbox",
    "TextDocument",
    "UsageLimits",
    "__version__",
    "as_model_adapter",
    "openrouter_adapter",
    "run_agent_backtest",
]

"""Phase 4 autonomous code evolution sandbox, wrappers, schemas & engine."""

from pyalloq_agents.evolution.ast_guard import (
    ASTSafetyReport,
    ASTSafetyValidator,
    ast_structural_similarity,
)
from pyalloq_agents.evolution.engine import (
    CandidateEvaluation,
    EvolutionEngine,
    EvolutionReport,
    PromotionPolicy,
)
from pyalloq_agents.evolution.sandbox import (
    BaseCodeSandbox,
    DockerSandbox,
    SandboxExecutionResult,
    SubprocessSandbox,
)
from pyalloq_agents.evolution.schemas import (
    CodeCandidateProposal,
    EvolutionReflection,
)
from pyalloq_agents.evolution.wrappers import (
    SandboxedAllocator,
    SandboxedReturnEstimator,
)

__all__ = [
    "ASTSafetyReport",
    "ASTSafetyValidator",
    "BaseCodeSandbox",
    "CandidateEvaluation",
    "CodeCandidateProposal",
    "DockerSandbox",
    "EvolutionEngine",
    "EvolutionReflection",
    "EvolutionReport",
    "PromotionPolicy",
    "SandboxExecutionResult",
    "SandboxedAllocator",
    "SandboxedReturnEstimator",
    "SubprocessSandbox",
    "ast_structural_similarity",
]

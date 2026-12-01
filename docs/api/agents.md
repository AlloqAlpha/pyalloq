# `pyalloq-agents` API Reference

## Configuration, Context & Errors

::: pyalloq_agents.config.DecisionClock
::: pyalloq_agents.config.FallbackPolicy
::: pyalloq_agents.config.UsageLimits
::: pyalloq_agents.config.PricingTable
::: pyalloq_agents.context.AgentRunContext
::: pyalloq_agents.errors.FallbackReason
::: pyalloq_agents.errors.AgentError
::: pyalloq_agents.errors.ProviderError
::: pyalloq_agents.errors.UsageLimitExceededError
::: pyalloq_agents.errors.LeakageViolationError
::: pyalloq_agents.errors.ContaminationError

## Bring-Your-Own-Model (BYOM) & Providers

::: pyalloq_agents.models.base.BaseModelAdapter
::: pyalloq_agents.models.base.ModelResponse
::: pyalloq_agents.models.base.TokenUsage
::: pyalloq_agents.models.coerce.as_model_adapter
::: pyalloq_agents.models.providers.openai_compat.OpenAICompatibleAdapter
::: pyalloq_agents.models.providers.openai_compat.openrouter_adapter
::: pyalloq_agents.models.providers.openai_compat.ollama_adapter
::: pyalloq_agents.models.providers.openai_compat.vllm_adapter
::: pyalloq_agents.models.providers.openai_compat.lmstudio_adapter
::: pyalloq_agents.models.providers.openai.OpenAIAdapter
::: pyalloq_agents.models.providers.gemini.GeminiAdapter
::: pyalloq_agents.models.providers.mistral.MistralAdapter
::: pyalloq_agents.models.providers.langchain.LangChainAdapter
::: pyalloq_agents.models.providers.pydantic_ai.PydanticAIAdapter
::: pyalloq_agents.models.providers.callable.CallableModelAdapter
::: pyalloq_agents.models.fallback.ModelFallbackRouter
::: pyalloq_agents.models.testing.DeterministicTestModel
::: pyalloq_agents.models.testing.ScriptedModel

## Point-in-Time Gate, Temporal Leakage & Replay Cache

> **Note:** `TextDocument` and `DocumentCorpus` are canonical in [`pyalloq_core.documents`](core.md#documents-agent-telemetry-contracts) and re-exported from `pyalloq_agents.pit.documents`.

::: pyalloq_agents.pit.documents.AgentMarketData
::: pyalloq_agents.pit.gate.PiTContextGate
::: pyalloq_agents.pit.gate.FrozenSnapshot
::: pyalloq_agents.pit.temporal.ContaminationReport
::: pyalloq_agents.pit.temporal.VintageModelRouter
::: pyalloq_agents.pit.temporal.FinCADLogitAdapter
::: pyalloq_agents.pit.cache.ReplayCache
::: pyalloq_agents.pit.cache.ReplayCacheModel

## Quantitative Translators

::: pyalloq_agents.translators.black_litterman.LLMBlackLittermanViews
::: pyalloq_agents.translators.entropy.OrdinalEntropyRankingViews
::: pyalloq_agents.translators.entropy.OrdinalEntropyReturnEstimator
::: pyalloq_agents.translators.news_graph.NewsGraphCovarianceEstimator
::: pyalloq_agents.translators.ips.IPSConstraintTranslator
::: pyalloq_agents.translators.features.SemanticFeaturePublisher

## Committees, Screening & Bounded Debate

::: pyalloq_agents.committees.screener.HeterogeneousSensibleScreener
::: pyalloq_agents.committees.screener.QuantMomentumScorer
::: pyalloq_agents.committees.screener.LLMSecondaryScorer
::: pyalloq_agents.committees.screener.OptionalFinBERTScorer
::: pyalloq_agents.committees.screener.ScreenedPipeline
::: pyalloq_agents.committees.debate.SpecialistSpec
::: pyalloq_agents.committees.debate.BoundedDebateGraph
::: pyalloq_agents.committees.debate.DebateViewGenerator

## Routers, Safety Wrappers & Memory

::: pyalloq_agents.routers.regime.BayesianLLMRegimeDetector
::: pyalloq_agents.routers.controller.RegimeStateActionController
::: pyalloq_agents.routers.contest_meta.ContestWeightingMetaStrategy
::: pyalloq_agents.routers.retrieval_meta.RetrievalLLMMetaStrategy
::: pyalloq_agents.routers.safety.SignedTrustSafetyWrapper
::: pyalloq_agents.routers.safety.DrawdownCircuitBreakerAllocator
::: pyalloq_agents.routers.safety.InverseVolSafeAllocator
::: pyalloq_agents.memory.episodic.LayeredEpisodicMemory
::: pyalloq_agents.memory.beliefs.VersionedBeliefStore
::: pyalloq_agents.memory.embedders.HashingTfidfEmbedder

## Evaluation, Cost Accounting & Stress Testing

::: pyalloq_agents.evaluation.benchmark.AgentBenchmarkSuite
::: pyalloq_agents.evaluation.benchmark.AgentBenchmarkReport
::: pyalloq_agents.evaluation.benchmark.run_agent_backtest
::: pyalloq_agents.evaluation.costs.TradeLensCostAccountant
::: pyalloq_agents.evaluation.costs.CBSThresholdEvaluator
::: pyalloq_agents.evaluation.controls.NoNewsCorpus
::: pyalloq_agents.evaluation.controls.ShuffledNewsCorpus
::: pyalloq_agents.evaluation.controls.LeaveOneOutAblator
::: pyalloq_agents.evaluation.diagnostics.MonteCarloNullEvaluator
::: pyalloq_agents.evaluation.diagnostics.CounterfactualPerturbationTester
::: pyalloq_agents.evaluation.stress.AdversarialStressRunner
::: pyalloq_agents.evaluation.ledger.AuditLedger
::: pyalloq_agents.evaluation.sanitizer.PromptInjectionSanitizer
::: pyalloq_agents.testing.golden_corpus.build_golden_corpus

## Phase 4: Autonomous Code Evolution Sandbox

::: pyalloq_agents.evolution.ast_guard.ASTSafetyValidator
::: pyalloq_agents.evolution.ast_guard.ASTSafetyReport
::: pyalloq_agents.evolution.ast_guard.ast_structural_similarity
::: pyalloq_agents.evolution.sandbox.BaseCodeSandbox
::: pyalloq_agents.evolution.sandbox.SubprocessSandbox
::: pyalloq_agents.evolution.sandbox.DockerSandbox
::: pyalloq_agents.evolution.wrappers.SandboxedReturnEstimator
::: pyalloq_agents.evolution.wrappers.SandboxedAllocator
::: pyalloq_agents.evolution.engine.PromotionPolicy
::: pyalloq_agents.evolution.engine.CandidateEvaluation
::: pyalloq_agents.evolution.engine.EvolutionReport
::: pyalloq_agents.evolution.engine.EvolutionEngine

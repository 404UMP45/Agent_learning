from __future__ import annotations

import json
from typing import TypeVar

from pydantic import BaseModel

from .config import get_settings
from .state import (
    ClarificationDecision,
    DraftReport,
    EvidenceItem,
    QualityReview,
    ResearchBrief,
    ResearchGap,
    ResearchPlan,
    ResearchSubtask,
    ResearchSynthesis,
    VerifiedEvidence,
)

T = TypeVar("T", bound=BaseModel)


def get_chat_model():
    settings = get_settings()

    try:
        from langchain_openai import ChatOpenAI
    except ImportError as exc:
        raise RuntimeError(
            "Missing langchain-openai. Run: pip install -U langchain-openai"
        ) from exc

    kwargs = {
        "model": settings.model_name,
        "temperature": 0,
    }

    if settings.openai_api_key:
        kwargs["api_key"] = settings.openai_api_key

    if settings.openai_base_url:
        kwargs["base_url"] = settings.openai_base_url

    return ChatOpenAI(**kwargs)


def call_structured(prompt: str, schema: type[T]) -> T:
    settings = get_settings()
    if settings.mock_llm:
        return _mock_structured(prompt, schema)

    model = get_chat_model()
    mode = settings.structured_output_mode

    if mode == "json":
        return _call_structured_json(model, prompt, schema)

    if mode == "native":
        return model.with_structured_output(schema).invoke(prompt)

    if mode != "auto":
        raise ValueError("STRUCTURED_OUTPUT_MODE must be one of: auto, native, json")

    try:
        return model.with_structured_output(schema).invoke(prompt)
    except Exception as exc:
        if not _should_fallback_to_json(exc):
            raise
        return _call_structured_json(model, prompt, schema)


def call_text(prompt: str) -> str:
    settings = get_settings()
    if settings.mock_llm:
        return _mock_text(prompt)

    response = get_chat_model().invoke(prompt)
    return str(getattr(response, "content", response))


def _call_structured_json(model, prompt: str, schema: type[T]) -> T:
    response = model.invoke(_json_fallback_prompt(prompt, schema))
    return _parse_json_response(str(getattr(response, "content", response)), schema)


def _should_fallback_to_json(exc: Exception) -> bool:
    message = str(exc).lower()
    capability_terms = (
        "response_format",
        "json_schema",
        "structured output",
        "tool_choice",
        "function_calling",
        "tool calling",
    )
    rejection_terms = (
        "unavailable",
        "unsupported",
        "not support",
        "does not support",
        "invalid_request_error",
    )

    return any(term in message for term in capability_terms) and any(
        term in message for term in rejection_terms
    )


def _json_fallback_prompt(prompt: str, schema: type[T]) -> str:
    return (
        f"{prompt}\n\n"
        "Return only valid JSON matching this JSON schema. "
        "Do not include markdown fences or explanatory text.\n\n"
        f"{json.dumps(schema.model_json_schema(), ensure_ascii=False)}"
    )


def _parse_json_response(content: str, schema: type[T]) -> T:
    decoder = json.JSONDecoder()
    start = content.find("{")
    if start == -1:
        raise ValueError(f"Model did not return a JSON object: {content}")

    data, _ = decoder.raw_decode(content[start:])
    return schema.model_validate(data)


def _mock_structured(prompt: str, schema: type[T]) -> T:
    from .agents.evidence import EvidenceExtractionResult
    from .agents.verifier import VerificationResult

    if schema is ClarificationDecision:
        return schema(
            needs_clarification=False,
            questions=[],
            assumptions=[
                "The user wants an engineering design and implementation plan.",
                "The first implementation should remain synchronous but modular.",
            ],
        )

    if schema is ResearchBrief:
        return schema(
            objective="Design and implement a modular, synchronous research-writing assistant inspired by open_deep_research.",
            scope="In scope: agent responsibilities, schema-based state flow, reliability controls, extensibility, and implementation phases. Out of scope: async execution, deployment, MCP, and full supervisor/researcher concurrency.",
            output_requirements=[
                "Agent-by-agent architecture",
                "Concrete Python module structure",
                "Clear extension points",
                "Reliability and quality-control mechanisms",
            ],
            success_criteria=[
                "Each agent has a single responsibility.",
                "Intermediate outputs are structured and inspectable.",
                "Search, evidence extraction, verification, synthesis, and writing are decoupled.",
                "The design can later migrate to LangGraph nodes.",
            ],
        )

    if schema is ResearchPlan:
        subtasks = [
            ResearchSubtask(
                id="S1",
                question="What agent roles are needed for a reliable research-writing assistant?",
                search_queries=[
                    "research agent architecture planning evidence synthesis writing",
                    "LangGraph multi agent research workflow state graph",
                ],
                priority="high",
                evidence_type="architecture references and implementation patterns",
            ),
            ResearchSubtask(
                id="S2",
                question="How should evidence be extracted and verified before writing?",
                search_queries=[
                    "LLM research assistant evidence extraction verification citation reliability",
                    "RAG citation verification source quality agent",
                ],
                priority="high",
                evidence_type="method and reliability controls",
            ),
            ResearchSubtask(
                id="S3",
                question="How can the system remain extensible while staying synchronous?",
                search_queries=[
                    "modular agent design extensible pipeline synchronous orchestration",
                    "Pydantic schema structured output LLM agents",
                ],
                priority="medium",
                evidence_type="software architecture patterns",
            ),
        ]
        return schema(
            strategy="Decompose the assistant into narrow agents connected by a shared typed state. Keep execution synchronous but make each agent replaceable.",
            subtasks=subtasks,
            risks=[
                "Over-fragmentation can make the system verbose without improving quality.",
                "Weak sources may be passed into the writer if verification is shallow.",
                "The writer may hallucinate references unless citations are constrained.",
            ],
        )

    if schema is EvidenceExtractionResult:
        return schema(
            items=[
                EvidenceItem(
                    id="E1",
                    subtask_id="S1",
                    claim="A research assistant benefits from separating planning, retrieval, evidence extraction, synthesis, and writing.",
                    evidence="Mock sources describe explicit state, workflow nodes, and predictable control flow as useful for agent systems.",
                    source_id="D1",
                    source_url="https://example.com/agent-architecture",
                    confidence="medium",
                    relevance="Supports modular agent decomposition.",
                ),
                EvidenceItem(
                    id="E2",
                    subtask_id="S2",
                    claim="Structured schemas improve reliability by making intermediate outputs easier to validate.",
                    evidence="Mock sources discuss Pydantic schemas for search plans, verification decisions, and compressed research packets.",
                    source_id="D2",
                    source_url="https://example.com/structured-output",
                    confidence="medium",
                    relevance="Supports the decision to use Pydantic for every agent output.",
                ),
            ]
        )

    if schema is VerificationResult:
        return schema(
            verified=[
                VerifiedEvidence(
                    evidence_id="E1",
                    status="accepted",
                    reason="The claim is consistent with the provided mock source content.",
                    source_quality="medium",
                    needs_followup=False,
                ),
                VerifiedEvidence(
                    evidence_id="E2",
                    status="accepted",
                    reason="The claim is consistent with the provided mock source content.",
                    source_quality="medium",
                    needs_followup=False,
                ),
            ],
            gaps=[
                ResearchGap(
                    description="Mock sources are not enough to evaluate real-world reliability.",
                    severity="medium",
                    suggested_query="real research agent citation verification benchmark",
                )
            ],
        )

    if schema is ResearchSynthesis:
        return schema(
            thesis="A reliable research-writing assistant should be implemented as a typed, inspectable pipeline of specialized agents before adding async multi-agent orchestration.",
            key_findings=[
                "Clarification and brief generation prevent vague user requests from contaminating downstream research.",
                "Planner and Searcher should be decoupled so retrieval providers can be replaced.",
                "Evidence and Verifier agents should gate what the Writer is allowed to use.",
                "Critic review creates a lightweight quality loop before final output.",
            ],
            tradeoffs=[
                "More agents increase observability but add interface overhead.",
                "Synchronous execution is slower but easier to debug and migrate to LangGraph later.",
            ],
            open_questions=[
                "Which real search provider should be used first?",
                "How strict should citation verification be before writing?",
            ],
            recommended_answer_structure=[
                "Explain each agent role.",
                "Define schemas and state transitions.",
                "List reliability controls.",
                "Give implementation milestones.",
            ],
            source_urls=[
                "https://example.com/agent-architecture",
                "https://example.com/structured-output",
            ],
        )

    if schema is DraftReport:
        return schema(markdown=_mock_text(prompt))

    if schema is QualityReview:
        return schema(
            passed=True,
            score=86,
            issues=[
                "Mock evidence cannot validate real source quality.",
                "The current design still needs a real search provider.",
            ],
            revision_instructions=[
                "Add real retrieval in the next stage.",
                "Add source ranking and citation checking before production use.",
            ],
        )

    raise ValueError(f"No mock response implemented for schema: {schema.__name__}")


def _mock_text(prompt: str) -> str:
    return """# Modular Synchronous Research-Writing Assistant

## Executive Summary

This design implements a research-writing assistant as a synchronous pipeline of specialized agents. The goal is not to maximize complexity, but to make each stage inspectable, replaceable, and reliable enough to support later migration to LangGraph, real search tools, and multi-agent supervision.

## Architecture

The system uses a shared `ResearchState` object. Each agent reads the current state, produces a typed Pydantic output, and writes its result back into the state. The pipeline remains synchronous, which makes control flow easy to debug.

## Agent-by-Agent Design

1. `ClarifierAgent` checks whether the user request is clear enough and records assumptions.
2. `BriefAgent` converts the request into a precise research brief.
3. `PlannerAgent` decomposes the brief into subtasks and search queries.
4. `SearchAgent` executes queries through a replaceable search provider.
5. `EvidenceAgent` extracts atomic evidence from retrieved sources.
6. `VerifierAgent` decides which evidence is accepted, weak, or rejected.
7. `SynthesizerAgent` builds the answer thesis, findings, tradeoffs, and open questions.
8. `WriterAgent` writes the Markdown report from synthesis only.
9. `CriticAgent` reviews the report and can trigger one revision round.

## Reliability Controls

The main reliability mechanism is separation of concerns. The writer is not allowed to freely search or invent evidence. It receives only the synthesis and source URLs. Evidence must pass through extraction and verification before being used in the final answer.

## Extension Points

The `SearchAgent` can be replaced with Tavily, DuckDuckGo, Exa, arxiv, or MCP tools. The sequential orchestrator can later be migrated to LangGraph by converting each agent's `run()` method into a graph node.

## Implementation Plan

The current stage validates modular synchronous execution with mock LLM and mock search. The next stage should add real retrieval, source deduplication, source ranking, and citation validation.

## Limitations

The current system does not yet evaluate real source quality, does not perform async parallel search, and does not support supervisor-managed multiple researcher agents.

## References

- https://example.com/agent-architecture
- https://example.com/structured-output
"""

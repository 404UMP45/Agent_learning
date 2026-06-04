from __future__ import annotations

from .state import ResearchState


def state_snapshot(state: ResearchState) -> str:
    return state.model_dump_json(indent=2, exclude_none=True)


def clarification_prompt(state: ResearchState) -> str:
    return f"""
You are the ClarifierAgent.

Task:
Determine whether the user's request is sufficiently clear for research.

User question:
{state.user_question}

Return:
- needs_clarification
- questions
- assumptions

Rules:
- If the request is answerable with reasonable assumptions, set needs_clarification=false.
- If continuing, list explicit assumptions.
- Do not answer the research question.
""".strip()


def brief_prompt(state: ResearchState) -> str:
    return f"""
You are the BriefAgent.

Convert the user's request and assumptions into a precise research brief.

State:
{state_snapshot(state)}

Return:
- objective
- scope
- output_requirements
- success_criteria

Rules:
- Be specific.
- State what is in scope and out of scope.
- Do not perform research yet.
""".strip()


def planner_prompt(state: ResearchState, max_queries: int) -> str:
    return f"""
You are the PlannerAgent.

Create a research plan from the brief.

State:
{state_snapshot(state)}

Return:
- strategy
- subtasks

Rules:
- Generate 3 to 5 subtasks.
- Each subtask should have at most {max_queries} search queries.
- Subtasks should cover architecture, implementation, reliability, evaluation, and limitations when relevant.
- Avoid duplicate queries.
""".strip()


def evidence_prompt(state: ResearchState) -> str:
    return f"""
You are the EvidenceAgent.

Extract atomic evidence items from sources.

State:
{state_snapshot(state)}

Return a list of evidence items.

Rules:
- Only use provided sources.
- Every evidence item must cite source_id and source_url.
- Prefer concrete claims over vague summaries.
- Mark confidence honestly.
""".strip()


def verifier_prompt(state: ResearchState) -> str:
    return f"""
You are the VerifierAgent.

Review extracted evidence for reliability.

State:
{state_snapshot(state)}

Return verified evidence decisions and gaps.

Rules:
- Reject evidence that is unsupported by source content.
- Mark weak evidence when source quality is low or content is vague.
- Identify gaps that need more research.
- Do not invent new evidence.
""".strip()


def synthesis_prompt(state: ResearchState) -> str:
    return f"""
You are the SynthesizerAgent.

Synthesize verified evidence into a coherent answer plan.

State:
{state_snapshot(state)}

Return:
- thesis
- key_findings
- tradeoffs
- open_questions
- recommended_answer_structure
- source_urls

Rules:
- Use accepted and weak evidence carefully.
- Preserve uncertainty.
- Do not cite sources that are not in state.sources.
""".strip()


def writer_prompt(state: ResearchState) -> str:
    return f"""
You are the WriterAgent.

Write the final Markdown report from the synthesis.

State:
{state_snapshot(state)}

Required structure:
# Title
## Executive Summary
## Architecture
## Agent-by-Agent Design
## Reliability Controls
## Extension Points
## Implementation Plan
## Limitations
## References

Rules:
- Do not invent references.
- References must use source URLs in the synthesis.
- Be concrete and engineering-oriented.
""".strip()


def critic_prompt(state: ResearchState) -> str:
    return f"""
You are the CriticAgent.

Review the draft report for quality.

State:
{state_snapshot(state)}

Check:
- Does it answer the user question?
- Are agent responsibilities clear?
- Are reliability controls concrete?
- Are extension points clear?
- Are unsupported claims avoided?
- Are references valid?

Return:
- passed
- score
- issues
- revision_instructions
""".strip()


def revision_prompt(state: ResearchState) -> str:
    return f"""
You are the WriterAgent revising the report.

State:
{state_snapshot(state)}

Revise the draft according to the quality review.

Rules:
- Keep valid content.
- Fix issues from the CriticAgent.
- Do not invent sources.
- Return only the revised Markdown report.
""".strip()

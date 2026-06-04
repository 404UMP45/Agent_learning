from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field


class ClarificationDecision(BaseModel):
    needs_clarification: bool = Field(description="Whether the user's request is too vague.")
    questions: list[str] = Field(default_factory=list, description="Questions to ask the user.")
    assumptions: list[str] = Field(default_factory=list, description="Assumptions used if continuing.")


class ResearchBrief(BaseModel):
    objective: str = Field(description="Precise research objective.")
    scope: str = Field(description="Included and excluded scope.")
    output_requirements: list[str] = Field(description="Expected output requirements.")
    success_criteria: list[str] = Field(description="What a good answer must satisfy.")


class ResearchSubtask(BaseModel):
    id: str = Field(description="Stable subtask id, for example S1.")
    question: str = Field(description="Specific research question for this subtask.")
    search_queries: list[str] = Field(description="Queries to collect evidence for this subtask.")
    priority: Literal["high", "medium", "low"] = Field(description="Subtask priority.")
    evidence_type: str = Field(description="Expected evidence type, e.g. docs, benchmark, paper, code.")


class ResearchPlan(BaseModel):
    strategy: str = Field(description="Overall research strategy.")
    subtasks: list[ResearchSubtask] = Field(description="Ordered subtasks.")
    risks: list[str] = Field(description="Likely research risks or failure modes.")


class SourceDoc(BaseModel):
    id: str = Field(description="Internal source id.")
    query: str = Field(description="Search query that produced this source.")
    title: str
    url: str
    content: str
    rank: int = Field(description="Rank within the search result list.")


class EvidenceItem(BaseModel):
    id: str
    subtask_id: str
    claim: str
    evidence: str
    source_id: str
    source_url: str
    confidence: Literal["high", "medium", "low"]
    relevance: str


class VerifiedEvidence(BaseModel):
    evidence_id: str
    status: Literal["accepted", "weak", "rejected"]
    reason: str
    source_quality: Literal["high", "medium", "low", "unknown"]
    needs_followup: bool = False


class ResearchGap(BaseModel):
    description: str
    severity: Literal["high", "medium", "low"]
    suggested_query: str | None = None


class ResearchSynthesis(BaseModel):
    thesis: str
    key_findings: list[str]
    tradeoffs: list[str]
    open_questions: list[str]
    recommended_answer_structure: list[str]
    source_urls: list[str]


class DraftReport(BaseModel):
    markdown: str


class QualityReview(BaseModel):
    passed: bool
    score: int = Field(ge=0, le=100)
    issues: list[str]
    revision_instructions: list[str]


class ResearchState(BaseModel):
    user_question: str

    clarification: ClarificationDecision | None = None
    brief: ResearchBrief | None = None
    plan: ResearchPlan | None = None

    sources: list[SourceDoc] = Field(default_factory=list)
    evidence: list[EvidenceItem] = Field(default_factory=list)
    verified_evidence: list[VerifiedEvidence] = Field(default_factory=list)
    gaps: list[ResearchGap] = Field(default_factory=list)

    synthesis: ResearchSynthesis | None = None
    draft_report: DraftReport | None = None
    quality_review: QualityReview | None = None
    final_report: str = ""

    revision_round: int = 0
    logs: list[str] = Field(default_factory=list)


def init_state(question: str) -> ResearchState:
    return ResearchState(user_question=question)

from __future__ import annotations

from pydantic import BaseModel, Field

from research_agent.agents.base import BaseAgent
from research_agent.llm import call_structured
from research_agent.prompts import evidence_prompt
from research_agent.state import EvidenceItem, ResearchState


class EvidenceExtractionResult(BaseModel):
    items: list[EvidenceItem] = Field(default_factory=list)


class EvidenceAgent(BaseAgent):
    name = "EvidenceAgent"

    def run(self, state: ResearchState) -> ResearchState:
        if not state.sources:
            raise ValueError("EvidenceAgent requires sources")

        self.log(state, "extracting atomic evidence from sources")
        result = call_structured(evidence_prompt(state), EvidenceExtractionResult)
        state.evidence = result.items
        self.log(state, f"extracted {len(state.evidence)} evidence items")
        return state

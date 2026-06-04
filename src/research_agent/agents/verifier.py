from __future__ import annotations

from pydantic import BaseModel, Field

from research_agent.agents.base import BaseAgent
from research_agent.llm import call_structured
from research_agent.prompts import verifier_prompt
from research_agent.state import ResearchGap, ResearchState, VerifiedEvidence


class VerificationResult(BaseModel):
    verified: list[VerifiedEvidence] = Field(default_factory=list)
    gaps: list[ResearchGap] = Field(default_factory=list)


class VerifierAgent(BaseAgent):
    name = "VerifierAgent"

    def run(self, state: ResearchState) -> ResearchState:
        if not state.evidence:
            raise ValueError("VerifierAgent requires evidence")

        self.log(state, "verifying evidence quality and identifying gaps")
        result = call_structured(verifier_prompt(state), VerificationResult)
        state.verified_evidence = result.verified
        state.gaps = result.gaps
        accepted = sum(1 for item in state.verified_evidence if item.status == "accepted")
        self.log(state, f"accepted {accepted}/{len(state.verified_evidence)} evidence items")
        return state

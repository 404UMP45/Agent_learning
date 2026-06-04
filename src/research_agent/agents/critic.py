from __future__ import annotations

from research_agent.agents.base import BaseAgent
from research_agent.llm import call_structured
from research_agent.prompts import critic_prompt
from research_agent.state import QualityReview, ResearchState


class CriticAgent(BaseAgent):
    name = "CriticAgent"

    def run(self, state: ResearchState) -> ResearchState:
        if state.draft_report is None:
            raise ValueError("CriticAgent requires draft_report")

        self.log(state, "reviewing draft quality")
        state.quality_review = call_structured(critic_prompt(state), QualityReview)
        self.log(state, f"quality score: {state.quality_review.score}, passed={state.quality_review.passed}")
        return state

from __future__ import annotations

from research_agent.agents.base import BaseAgent
from research_agent.llm import call_structured
from research_agent.prompts import clarification_prompt
from research_agent.state import ClarificationDecision, ResearchState


class ClarifierAgent(BaseAgent):
    name = "ClarifierAgent"

    def run(self, state: ResearchState) -> ResearchState:
        self.log(state, "checking whether the request needs clarification")
        state.clarification = call_structured(clarification_prompt(state), ClarificationDecision)
        return state

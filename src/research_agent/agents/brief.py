from __future__ import annotations

from research_agent.agents.base import BaseAgent
from research_agent.llm import call_structured
from research_agent.prompts import brief_prompt
from research_agent.state import ResearchBrief, ResearchState


class BriefAgent(BaseAgent):
    name = "BriefAgent"

    def run(self, state: ResearchState) -> ResearchState:
        self.log(state, "writing structured research brief")
        state.brief = call_structured(brief_prompt(state), ResearchBrief)
        return state

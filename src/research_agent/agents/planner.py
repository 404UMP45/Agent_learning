from __future__ import annotations

from research_agent.agents.base import BaseAgent
from research_agent.config import get_settings
from research_agent.llm import call_structured
from research_agent.prompts import planner_prompt
from research_agent.state import ResearchPlan, ResearchState


class PlannerAgent(BaseAgent):
    name = "PlannerAgent"

    def run(self, state: ResearchState) -> ResearchState:
        self.log(state, "creating research subtasks and search queries")
        settings = get_settings()
        state.plan = call_structured(planner_prompt(state, settings.max_initial_queries), ResearchPlan)
        return state

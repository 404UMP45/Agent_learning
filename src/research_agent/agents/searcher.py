from __future__ import annotations

from research_agent.agents.base import BaseAgent
from research_agent.config import get_settings
from research_agent.state import ResearchState, SourceDoc
from research_agent.tools import deduplicate_sources, get_search_provider


class SearchAgent(BaseAgent):
    name = "SearchAgent"

    def run(self, state: ResearchState) -> ResearchState:
        if state.plan is None:
            raise ValueError("SearchAgent requires state.plan")

        self.log(state, "running planned searches through search provider")
        settings = get_settings()
        provider = get_search_provider()

        collected: list[SourceDoc] = []
        for subtask in state.plan.subtasks:
            for query in subtask.search_queries:
                docs = provider.search(query, max_results=settings.max_results_per_query)
                collected.extend(docs)

        state.sources = deduplicate_sources(state.sources + collected)
        self.log(state, f"collected {len(state.sources)} unique sources")
        return state

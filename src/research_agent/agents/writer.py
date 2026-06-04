from __future__ import annotations

from research_agent.agents.base import BaseAgent
from research_agent.llm import call_structured, call_text
from research_agent.prompts import revision_prompt, writer_prompt
from research_agent.state import DraftReport, ResearchState


class WriterAgent(BaseAgent):
    name = "WriterAgent"

    def run(self, state: ResearchState) -> ResearchState:
        if state.synthesis is None:
            raise ValueError("WriterAgent requires synthesis")

        self.log(state, "writing draft report")
        state.draft_report = call_structured(writer_prompt(state), DraftReport)
        state.final_report = state.draft_report.markdown
        return state

    def revise(self, state: ResearchState) -> ResearchState:
        if state.draft_report is None or state.quality_review is None:
            raise ValueError("WriterAgent.revise requires draft_report and quality_review")

        self.log(state, "revising draft according to critic feedback")
        revised = call_text(revision_prompt(state))
        state.draft_report = DraftReport(markdown=revised)
        state.final_report = revised
        state.revision_round += 1
        return state

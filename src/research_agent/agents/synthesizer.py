from __future__ import annotations

from research_agent.agents.base import BaseAgent
from research_agent.llm import call_structured
from research_agent.prompts import synthesis_prompt
from research_agent.state import ResearchState, ResearchSynthesis


class SynthesizerAgent(BaseAgent):
    name = "SynthesizerAgent"

    def run(self, state: ResearchState) -> ResearchState:
        if not state.verified_evidence:
            raise ValueError("SynthesizerAgent requires verified evidence")

        self.log(state, "synthesizing verified evidence into answer plan")
        state.synthesis = call_structured(synthesis_prompt(state), ResearchSynthesis)
        return state

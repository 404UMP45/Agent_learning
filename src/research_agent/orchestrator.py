from __future__ import annotations

from research_agent.agents.brief import BriefAgent
from research_agent.agents.clarifier import ClarifierAgent
from research_agent.agents.critic import CriticAgent
from research_agent.agents.evidence import EvidenceAgent
from research_agent.agents.planner import PlannerAgent
from research_agent.agents.searcher import SearchAgent
from research_agent.agents.synthesizer import SynthesizerAgent
from research_agent.agents.verifier import VerifierAgent
from research_agent.agents.writer import WriterAgent
from research_agent.config import get_settings
from research_agent.state import ResearchState, init_state


def run_research(question: str) -> ResearchState:
    settings = get_settings()
    state = init_state(question)

    clarifier = ClarifierAgent()
    brief = BriefAgent()
    planner = PlannerAgent()
    searcher = SearchAgent()
    evidence = EvidenceAgent()
    verifier = VerifierAgent()
    synthesizer = SynthesizerAgent()
    writer = WriterAgent()
    critic = CriticAgent()

    state = clarifier.run(state)

    if (
        state.clarification
        and state.clarification.needs_clarification
        and not settings.auto_accept_assumptions
    ):
        questions = "\n".join(f"- {q}" for q in state.clarification.questions)
        state.final_report = (
            "I need clarification before starting research:\n\n"
            f"{questions}"
        )
        return state

    state = brief.run(state)
    state = planner.run(state)
    state = searcher.run(state)
    state = evidence.run(state)
    state = verifier.run(state)
    state = synthesizer.run(state)
    state = writer.run(state)
    state = critic.run(state)

    while (
        state.quality_review
        and not state.quality_review.passed
        and state.revision_round < settings.max_revision_rounds
    ):
        state = writer.revise(state)
        state = critic.run(state)

    return state

import pytest

from research_agent.orchestrator import run_research


def test_run_research_mock(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("RESEARCH_AGENT_MOCK_LLM", "1")
    monkeypatch.setenv("RESEARCH_AGENT_MOCK_SEARCH", "1")
    monkeypatch.setenv("SEARCH_PROVIDER", "mock")

    state = run_research("How should I build a research writing assistant?")
    assert state.brief is not None
    assert state.plan is not None
    assert state.sources
    assert state.evidence
    assert state.verified_evidence
    assert state.synthesis is not None
    assert state.final_report
    assert state.quality_review is not None

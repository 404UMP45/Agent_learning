import pytest

from research_agent.tools import MockSearchProvider, deduplicate_sources, get_search_provider


def test_mock_search_and_dedup() -> None:
    provider = MockSearchProvider()
    docs = provider.search("agent architecture", max_results=2)
    deduped = deduplicate_sources(docs + docs)
    assert len(deduped) == 2
    assert deduped[0].id == "D1"


def test_get_search_provider_uses_mock_when_enabled(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("RESEARCH_AGENT_MOCK_SEARCH", "1")
    monkeypatch.setenv("SEARCH_PROVIDER", "tavily")

    assert isinstance(get_search_provider(), MockSearchProvider)


def test_tavily_provider_requires_api_key(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("RESEARCH_AGENT_MOCK_SEARCH", "0")
    monkeypatch.setenv("SEARCH_PROVIDER", "tavily")
    monkeypatch.delenv("TAVILY_API_KEY", raising=False)

    with pytest.raises(ValueError, match="TAVILY_API_KEY is required"):
        get_search_provider()

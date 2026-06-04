from __future__ import annotations

from abc import ABC, abstractmethod

from .config import get_settings
from .state import SourceDoc


class SearchProvider(ABC):
    @abstractmethod
    def search(self, query: str, max_results: int) -> list[SourceDoc]:
        raise NotImplementedError


class MockSearchProvider(SearchProvider):
    def search(self, query: str, max_results: int) -> list[SourceDoc]:
        docs = [
            SourceDoc(
                id="",
                query=query,
                title=f"Mock agent architecture source for {query}",
                url="https://example.com/agent-architecture",
                content=(
                    "Agent systems are easier to maintain when planning, retrieval, evidence "
                    "extraction, synthesis, and writing are separated into inspectable stages."
                ),
                rank=1,
            ),
            SourceDoc(
                id="",
                query=query,
                title=f"Mock structured output source for {query}",
                url="https://example.com/structured-output",
                content=(
                    "Structured outputs using schemas such as Pydantic help keep intermediate "
                    "LLM outputs parseable, testable, and easier to validate."
                ),
                rank=2,
            ),
        ]
        return docs[:max_results]


class TavilySearchProvider(SearchProvider):
    def __init__(self, api_key: str) -> None:
        if not api_key:
            raise ValueError("TAVILY_API_KEY is required when SEARCH_PROVIDER=tavily")

        try:
            from tavily import TavilyClient
        except ImportError as exc:
            raise RuntimeError(
                "Missing tavily-python. Run: pip install tavily-python"
            ) from exc

        self.client = TavilyClient(api_key=api_key)

    def search(self, query: str, max_results: int) -> list[SourceDoc]:
        response = self.client.search(
            query=query,
            max_results=max_results,
            search_depth="basic",
            include_answer=False,
            include_raw_content=False,
        )

        results = response.get("results", [])

        docs: list[SourceDoc] = []
        for idx, item in enumerate(results, start=1):
            title = item.get("title") or ""
            url = item.get("url") or ""
            content = item.get("content") or item.get("raw_content") or ""

            if not url:
                continue

            docs.append(
                SourceDoc(
                    id="",
                    query=query,
                    title=title,
                    url=url,
                    content=content,
                    rank=idx,
                )
            )

        return docs


def get_search_provider() -> SearchProvider:
    settings = get_settings()

    if settings.mock_search or settings.search_provider == "mock":
        return MockSearchProvider()

    if settings.search_provider == "tavily":
        if not settings.tavily_api_key:
            raise ValueError("TAVILY_API_KEY is required for TavilySearchProvider")
        return TavilySearchProvider(api_key=settings.tavily_api_key)

    raise ValueError(f"Unsupported SEARCH_PROVIDER: {settings.search_provider}")


def deduplicate_sources(sources: list[SourceDoc]) -> list[SourceDoc]:
    seen: set[str] = set()
    deduped: list[SourceDoc] = []

    for source in sources:
        key = source.url.strip().lower()
        if key in seen:
            continue
        seen.add(key)
        deduped.append(source)

    for idx, source in enumerate(deduped, start=1):
        source.id = f"D{idx}"

    return deduped

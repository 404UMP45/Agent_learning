from __future__ import annotations

import os
from dataclasses import dataclass, field

from dotenv import load_dotenv


load_dotenv()


def _get_bool(name: str, default: bool) -> bool:
    value = os.getenv(name)
    if value is None:
        return default
    return value.strip().lower() in {"1", "true", "yes", "y", "on"}


def _get_int(name: str, default: int) -> int:
    value = os.getenv(name)
    if value is None:
        return default
    try:
        return int(value)
    except ValueError as exc:
        raise ValueError(f"{name} must be an integer, got {value!r}") from exc


@dataclass(frozen=True)
class Settings:
    model_name: str = field(
        default_factory=lambda: os.getenv("RESEARCH_MODEL", "gpt-4.1-mini")
    )
    openai_api_key: str | None = field(
        default_factory=lambda: os.getenv("OPENAI_API_KEY")
    )
    openai_base_url: str | None = field(
        default_factory=lambda: os.getenv("OPENAI_BASE_URL")
    )

    mock_llm: bool = field(
        default_factory=lambda: _get_bool("RESEARCH_AGENT_MOCK_LLM", True)
    )
    mock_search: bool = field(
        default_factory=lambda: _get_bool("RESEARCH_AGENT_MOCK_SEARCH", True)
    )
    search_provider: str = field(
        default_factory=lambda: os.getenv("SEARCH_PROVIDER", "mock").strip().lower()
    )
    tavily_api_key: str | None = field(
        default_factory=lambda: os.getenv("TAVILY_API_KEY")
    )
    structured_output_mode: str = field(
        default_factory=lambda: os.getenv("STRUCTURED_OUTPUT_MODE", "auto")
        .strip()
        .lower()
    )

    max_initial_queries: int = field(
        default_factory=lambda: _get_int("MAX_INITIAL_QUERIES", 4)
    )
    max_results_per_query: int = field(
        default_factory=lambda: _get_int("MAX_RESULTS_PER_QUERY", 5)
    )
    max_revision_rounds: int = field(
        default_factory=lambda: _get_int("MAX_REVISION_ROUNDS", 1)
    )
    auto_accept_assumptions: bool = field(
        default_factory=lambda: _get_bool("AUTO_ACCEPT_ASSUMPTIONS", True)
    )


def get_settings() -> Settings:
    return Settings()

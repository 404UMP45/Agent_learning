from __future__ import annotations

from abc import ABC, abstractmethod

from research_agent.state import ResearchState


class BaseAgent(ABC):
    name: str

    def log(self, state: ResearchState, message: str) -> None:
        line = f"[{self.name}] {message}"
        print(line)
        state.logs.append(line)

    @abstractmethod
    def run(self, state: ResearchState) -> ResearchState:
        raise NotImplementedError

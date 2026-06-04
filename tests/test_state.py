from research_agent.state import init_state


def test_init_state() -> None:
    state = init_state("test")
    assert state.user_question == "test"
    assert state.sources == []
    assert state.final_report == ""

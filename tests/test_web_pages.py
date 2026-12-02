"""Chat and Portfolio page behaviour from user feedback, run in Streamlit's AppTest.

- Chat follows the saved conversation: a "New chat" on one device moves the
  other too, instead of it writing on to the thread the user left.
- Portfolio runs one AI analysis at a time: each tap used to start another.
"""
from __future__ import annotations

import time

from streamlit.testing.v1 import AppTest

USER = "g-feedback1"


def _chat_app(user_id: str) -> None:
    from unittest.mock import patch

    import streamlit as st
    from langchain_core.messages import AIMessage, HumanMessage

    from src.persistence.user_data import UserData
    from src.web_app.views import chat

    saved = st.session_state.get("_test_saved", [])

    def load(_user, _thread):
        return [HumanMessage(content=q) if i % 2 == 0 else AIMessage(content=q) for i, q in enumerate(saved)]

    with patch.object(chat, "current_user_data", lambda: UserData(user_id)), \
         patch.object(chat, "load_conversation", load):
        chat._ensure_conversation()
        if st.button("catch up"):
            chat._catch_up_with_saved_thread()
    st.write(st.session_state.chat_thread_id)
    st.write(str(len(st.session_state.messages)))


def test_chat_follows_a_new_chat_started_on_another_device():
    from src.persistence.user_data import UserData

    at = AppTest.from_function(_chat_app, args=(USER,)).run()
    first = at.markdown[0].value
    assert first == UserData(USER).active_thread_id()

    other_device = UserData(USER).new_thread()  # "Delete and start new" elsewhere
    at.run()
    assert at.markdown[0].value == other_device != first


def test_chat_catches_up_with_turns_added_on_another_device():
    at = AppTest.from_function(_chat_app, args=(USER + "b",)).run()
    assert at.markdown[1].value == "0"

    at.session_state["_test_saved"] = ["What is a P/E ratio?", "It's price over earnings."]
    at.button[0].click().run()
    assert at.markdown[1].value == "2"


def _portfolio_app(running: bool) -> None:
    import time as _time
    from unittest.mock import patch

    import streamlit as st

    from src.web_app.views import portfolio

    calls = st.session_state.setdefault("_test_calls", [])

    def fake_run(**kwargs):
        calls.append(kwargs["user_message"])
        return {"final_response": "Diversified enough.", "agent_used": "portfolio"}

    if running and portfolio._AI not in st.session_state:
        st.session_state[portfolio._AI] = {"status": "running", "started": _time.time(), "holdings": []}
    with patch.object(portfolio, "run_workflow", fake_run), patch.object(portfolio, "current_user_id", lambda: "g-1"):
        portfolio._run_ai_analysis([{"ticker": "VTI", "shares": 1.0, "avg_cost": 200.0}])
    st.write(st.session_state[portfolio._AI]["status"])


def test_an_analysis_runs_and_is_kept():
    at = AppTest.from_function(_portfolio_app, args=(False,)).run()
    assert at.markdown[-1].value == "done"
    assert len(at.session_state["_test_calls"]) == 1
    assert at.session_state["portfolio_ai"]["text"] == "Diversified enough."


def test_a_second_tap_while_one_runs_starts_nothing():
    at = AppTest.from_function(_portfolio_app, args=(True,)).run()
    assert at.markdown[-1].value == "running"
    assert at.session_state["_test_calls"] == []


def test_a_stuck_run_does_not_block_forever():
    from src.web_app.views.portfolio import _AI_TIMEOUT_S

    at = AppTest.from_function(_portfolio_app, args=(True,))
    at.session_state["portfolio_ai"] = {"status": "running", "started": time.time() - _AI_TIMEOUT_S - 1, "holdings": []}
    at.run()
    assert at.markdown[-1].value == "done"

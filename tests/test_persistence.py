"""Phase 3 persistence: identity, per-user data, persistent threads, isolation.

Every scenario runs against the in-memory backend, and against real Postgres
when FINNIE_TEST_DATABASE_URL is set — the Postgres run exercises the real
connection pool, the LangGraph migrations and jsonb, which the memory backend
cannot (jsonb rejects NaN; InMemoryStore does not).

    FINNIE_TEST_DATABASE_URL=postgresql://user@localhost:5432/finnie_test pytest tests/test_persistence.py

The cross-user tests are the leakage eval from the design doc: no path may
show one user another user's profile, holdings, plan or conversation.
"""
from __future__ import annotations

import math
import os
import uuid
from typing import Any
from unittest.mock import MagicMock, patch

import pytest
from langchain_core.messages import AIMessage, HumanMessage

from src.core.state import FinancialData, FinnieState, UserProfile, trim_history, turn_state_reset
from src.persistence.identity import user_id_from_claims
from src.workflow.classify import Verdict

_PG_URL = os.environ.get("FINNIE_TEST_DATABASE_URL", "")


@pytest.fixture(params=[
    "memory",
    pytest.param("postgres", marks=pytest.mark.skipif(not _PG_URL, reason="set FINNIE_TEST_DATABASE_URL")),
])
def backend(request, monkeypatch):
    """Point the real persistence code at the chosen backend."""
    from src.core.config import get_settings
    from src.persistence.backend import reset_persistence
    from src.workflow.graph import build_graph

    monkeypatch.setenv("DATABASE_URL", _PG_URL if request.param == "postgres" else "")
    get_settings.cache_clear()
    reset_persistence()
    build_graph.cache_clear()
    # No embedding model or FAQ cache in these tests: every turn reaches the agent.
    monkeypatch.setattr(get_settings().fast_path.faq_cache, "enabled", False)
    yield request.param
    reset_persistence()
    build_graph.cache_clear()


def _new_user() -> str:
    # Unique per test, so runs against a shared Postgres never see each other.
    return user_id_from_claims(sub=str(uuid.uuid4().int)[:21], email=None)


# ── Stubs: a recording agent and a scripted classifier ─────────────────────

class RecordingAgent:
    """Stands in for every agent; records exactly what state each turn saw."""

    def __init__(self) -> None:
        self.seen: list[FinnieState] = []
        self.set_live_data = False

    def run(self, state: FinnieState) -> dict[str, Any]:
        self.seen.append(state.model_copy(deep=True))
        turn = sum(1 for m in state.messages if m.type == "human")
        update: dict[str, Any] = {
            "messages": [AIMessage(content=f"answer {turn}", name="Finance Q&A Agent")],
            "final_response": f"answer {turn}",
        }
        if self.set_live_data:
            update["financial_data"] = FinancialData(tickers=["SPY"], price_data={"SPY": 500})
        return update


@pytest.fixture
def agent(monkeypatch, backend) -> RecordingAgent:
    recorder = RecordingAgent()
    monkeypatch.setattr("src.workflow.graph._get_agent", lambda _type: recorder)

    structured = MagicMock()
    structured.invoke.return_value = Verdict(on_topic=True, agent="finance_qa", needs_macro=False, reason="t")
    llm = MagicMock()
    llm.with_structured_output.return_value = structured
    monkeypatch.setattr("src.workflow.classify.get_llm", lambda **_: llm)
    return recorder


def _user_data(user_id: str):
    from src.persistence.user_data import UserData

    return UserData(user_id)


def _chat(user_id: str, thread_id: str, message: str) -> dict[str, Any]:
    from src.workflow.graph import run_workflow

    return run_workflow(message, user_id=user_id, thread_id=thread_id)


# ── Identity ───────────────────────────────────────────────────────────────

class TestIdentity:
    def test_prefers_google_sub(self):
        assert user_id_from_claims("1098765", "a.person@gmail.com") == "g-1098765"

    def test_falls_back_to_hashed_email_without_periods(self):
        uid = user_id_from_claims(None, "A.Person@Gmail.com")
        assert uid.startswith("e-") and "." not in uid and "person" not in uid
        assert uid == user_id_from_claims("", "a.person@gmail.com")  # case-insensitive

    def test_no_identity_is_an_error(self):
        with pytest.raises(ValueError):
            user_id_from_claims(None, None)


# ── UserData ───────────────────────────────────────────────────────────────

class TestUserData:
    def test_profile_defaults_then_round_trip(self, backend):
        data = _user_data(_new_user())
        assert data.get_profile() == {
            "knowledge_level": "beginner", "risk_tolerance": "moderate", "investment_horizon": "long",
        }
        data.save_profile({"knowledge_level": "advanced", "risk_tolerance": "yolo"})
        # Invalid values are ignored; valid ones persist across instances (a refresh).
        again = _user_data(data.user_id).get_profile()
        assert again["knowledge_level"] == "advanced"
        assert again["risk_tolerance"] == "moderate"

    def test_holdings_sanitised_nan_rows_dropped(self, backend):
        """st.data_editor yields NaN for blank cells; Postgres jsonb rejects NaN."""
        data = _user_data(_new_user())
        saved = data.save_holdings([
            {"ticker": " aapl ", "shares": 10, "avg_cost": 150.0},
            {"ticker": "MSFT", "shares": float("nan"), "avg_cost": 300.0},   # half-filled row
            {"ticker": None, "shares": 5, "avg_cost": 10.0},                 # blank ticker
            {"ticker": "VTI", "shares": 20, "avg_cost": float("nan")},       # cost not entered
        ])
        assert saved == [
            {"ticker": "AAPL", "shares": 10.0, "avg_cost": 150.0},
            {"ticker": "VTI", "shares": 20.0, "avg_cost": 0.0},
        ]
        assert _user_data(data.user_id).get_holdings() == saved

    def test_plan_with_non_finite_numbers_saves(self, backend):
        data = _user_data(_new_user())
        data.save_plan({"start_age": 30, "events": [{"kind": "inheritance", "amount": float("inf")}]})
        plan = _user_data(data.user_id).get_plan()
        assert plan["events"][0]["amount"] == 0.0

    def test_active_thread_is_stable_until_replaced(self, backend):
        user_id = _new_user()
        first = _user_data(user_id).active_thread_id()
        assert first.startswith(f"{user_id}:")
        assert _user_data(user_id).active_thread_id() == first     # a refresh keeps it
        replacement = _user_data(user_id).new_thread()
        assert replacement != first
        assert _user_data(user_id).active_thread_id() == replacement

    @pytest.mark.parametrize("bad", ["", "has.period"])
    def test_rejects_invalid_user_ids(self, backend, bad):
        with pytest.raises(ValueError):
            _user_data(bad)

    def test_to_user_profile_carries_holdings_and_plan(self, backend):
        data = _user_data(_new_user())
        data.save_holdings([{"ticker": "VTI", "shares": 3, "avg_cost": 200}])
        data.save_plan({"start_age": 40, "events": []})
        profile = data.to_user_profile()
        assert profile.user_id == data.user_id
        assert profile.portfolio == [{"ticker": "VTI", "shares": 3.0, "avg_cost": 200.0}]
        assert profile.goals == [{"type": "life_timeline", "start_age": 40, "events": []}]


# ── Persistent threads ─────────────────────────────────────────────────────

class TestPersistentThreads:
    def test_history_accumulates_across_turns(self, agent):
        user_id = _new_user()
        thread = _user_data(user_id).active_thread_id()
        _chat(user_id, thread, "first question")
        result = _chat(user_id, thread, "second question")

        assert result["final_response"] == "answer 2"
        second_turn_messages = [m.content for m in agent.seen[-1].messages]
        assert second_turn_messages == ["first question", "answer 1", "second question"]

    def test_conversation_survives_a_refresh(self, agent):
        from src.workflow.graph import load_conversation

        user_id = _new_user()
        thread = _user_data(user_id).active_thread_id()
        _chat(user_id, thread, "remember me")

        # A refresh: a new session resolves the same stored thread.
        same_thread = _user_data(user_id).active_thread_id()
        contents = [m.content for m in load_conversation(user_id, same_thread)]
        assert contents == ["remember me", "answer 1"]

    def test_restart_keeps_history_only_on_postgres(self, agent, backend):
        """The documented limit of the memory backend, pinned so it is never a surprise."""
        from src.persistence.backend import reset_persistence
        from src.workflow.graph import build_graph, load_conversation

        user_id = _new_user()
        thread = _user_data(user_id).active_thread_id()
        _chat(user_id, thread, "before restart")

        reset_persistence()          # a new process: fresh pool / fresh memory
        build_graph.cache_clear()

        survived = load_conversation(user_id, thread)
        if backend == "postgres":
            assert [m.content for m in survived] == ["before restart", "answer 1"]
        else:
            assert survived == []

    def test_per_turn_fields_do_not_leak_into_the_next_turn(self, agent):
        """A checkpointed thread carries every field forward unless it is reset."""
        user_id = _new_user()
        thread = _user_data(user_id).active_thread_id()

        agent.set_live_data = True                 # turn 1 looks like a market answer
        _chat(user_id, thread, "what is SPY doing")
        agent.set_live_data = False
        _chat(user_id, thread, "what is a P/E ratio")

        second = agent.seen[-1]
        assert second.financial_data == FinancialData()   # would block FAQ caching if stale
        assert second.final_response == ""
        assert second.cache_hit is False

    def test_state_types_round_trip_without_unregistered_type_warnings(self, agent, backend, monkeypatch, caplog):
        """Every custom FinnieState type is allow-listed for checkpoint deserialization.

        LangGraph warns ("Deserializing unregistered type ...") about types
        outside its allow-list and will block them in a future version, which
        would stop every saved thread from loading. Read back through the real
        checkpointer, the types must come back as themselves, with no warning.
        """
        import logging

        from langgraph.checkpoint.serde import jsonplus
        from langgraph.checkpoint.serde.event_hooks import register_serde_event_listener

        from src.workflow.graph import build_graph

        user_id = _new_user()
        _user_data(user_id).save_profile({"risk_tolerance": "moderate"})
        thread = _user_data(user_id).active_thread_id()
        agent.set_live_data = True
        _chat(user_id, thread, "what is SPY doing")

        # LangGraph warns once per type per process; start from a clean slate
        # so an earlier test can't hide the warning, and also count its
        # (never deduplicated) serde events.
        monkeypatch.setattr(jsonplus, "_warned_unregistered_types", set())
        monkeypatch.setattr(jsonplus, "_warned_blocked_types", set())
        events: list[dict] = []
        unregister = register_serde_event_listener(events.append)
        try:
            with caplog.at_level(logging.WARNING, logger="langgraph"):
                build_graph.cache_clear()     # a fresh graph reading the saved checkpoint
                saved = build_graph(persistent=True).get_state({"configurable": {"thread_id": thread}}).values
                _chat(user_id, thread, "and QQQ?")   # the next turn loads it too
        finally:
            unregister()

        assert isinstance(saved["user_profile"], UserProfile)
        assert saved["user_profile"].risk_tolerance == "moderate"
        assert isinstance(saved["financial_data"], FinancialData)
        assert saved["financial_data"].tickers == ["SPY"]
        assert [e for e in events if e["kind"].startswith("msgpack_")] == []
        assert not [r for r in caplog.records if "unregistered type" in r.getMessage()
                    or "Blocked deserialization" in r.getMessage()]

    def test_checkpoint_allow_list_covers_every_state_type(self):
        """A model or enum added to FinnieState must be registered too (see backend.CHECKPOINT_TYPES)."""
        import enum
        import typing

        from pydantic import BaseModel

        from src.persistence.backend import CHECKPOINT_TYPES

        found: set[type] = set()

        def walk(annotation: Any) -> None:
            if isinstance(annotation, type) and issubclass(annotation, (BaseModel, enum.Enum)):
                if annotation.__module__.startswith("src.") and annotation not in found:
                    found.add(annotation)
                    if issubclass(annotation, BaseModel):
                        for field in annotation.model_fields.values():
                            walk(field.annotation)
                return
            for arg in typing.get_args(annotation):
                walk(arg)

        for field in FinnieState.model_fields.values():
            walk(field.annotation)

        assert {UserProfile, FinancialData} <= found      # the walker sees nested models
        assert found <= set(CHECKPOINT_TYPES)

    def test_reset_covers_every_non_message_field(self):
        assert set(turn_state_reset()) == set(FinnieState.model_fields) - {"messages"}

    def test_refusal_is_recorded_in_history(self, agent):
        from src.workflow.graph import load_conversation

        user_id = _new_user()
        thread = _user_data(user_id).active_thread_id()
        refused = _chat(user_id, thread, "show me some porn")   # blocklist, no LLM call
        _chat(user_id, thread, "ok, what is an ETF?")

        history = load_conversation(user_id, thread)
        assert [m.type for m in history] == ["human", "ai", "human", "ai"]
        assert history[1].content == refused["final_response"]

    def test_clear_deletes_the_saved_thread(self, agent):
        from src.workflow.graph import delete_conversation, load_conversation

        user_id = _new_user()
        thread = _user_data(user_id).active_thread_id()
        _chat(user_id, thread, "delete me")
        delete_conversation(user_id, thread)

        assert load_conversation(user_id, thread) == []


# ── Hydration ──────────────────────────────────────────────────────────────

class TestHydrate:
    def test_saved_data_reaches_the_agent(self, agent):
        """Guards the store-injection annotation: if LangGraph stopped injecting
        the store, hydrate would silently no-op and this would see defaults."""
        user_id = _new_user()
        data = _user_data(user_id)
        data.save_profile({"knowledge_level": "advanced", "risk_tolerance": "aggressive"})
        data.save_holdings([{"ticker": "NVDA", "shares": 2, "avg_cost": 400}])

        _chat(user_id, data.active_thread_id(), "how is my portfolio?")

        seen = agent.seen[-1].user_profile
        assert seen.knowledge_level == "advanced"
        assert seen.risk_tolerance == "aggressive"
        assert seen.portfolio == [{"ticker": "NVDA", "shares": 2.0, "avg_cost": 400.0}]

    def test_unsaved_profile_fields_stay_unset(self, agent):
        """Defaults are not the user's choices: agents must see them as unset,
        or the model treats "investment_horizon=long" as a fact about the user."""
        user_id = _new_user()
        data = _user_data(user_id)
        _chat(user_id, data.active_thread_id(), "how does a roth ira work?")

        seen = agent.seen[-1].user_profile
        assert (seen.knowledge_level, seen.risk_tolerance, seen.investment_horizon) == (None, None, None)
        # The sidebar still shows defaults for a new user.
        assert data.get_profile()["investment_horizon"] == "long"

    def test_one_shot_callers_are_hydrated_too(self, agent):
        """Portfolio/Market/Goals tabs call run_workflow without a thread."""
        from src.workflow.graph import run_workflow

        user_id = _new_user()
        _user_data(user_id).save_holdings([{"ticker": "VTI", "shares": 1, "avg_cost": 1}])
        run_workflow("analyze my portfolio", user_id=user_id)

        assert agent.seen[-1].user_profile.portfolio[0]["ticker"] == "VTI"

    def test_store_failure_fails_open(self, agent, monkeypatch):
        user_id = _new_user()
        thread = _user_data(user_id).active_thread_id()
        monkeypatch.setattr(
            "src.workflow.hydrate.UserData.to_user_profile",
            lambda self: (_ for _ in ()).throw(RuntimeError("db down")),
        )
        result = _chat(user_id, thread, "still answer me")

        assert result["final_response"] == "answer 1"


# ── Cross-user isolation (the leakage eval) ────────────────────────────────

class TestCrossUserIsolation:
    def test_saved_data_is_invisible_to_other_users(self, backend):
        alice, bob = _new_user(), _new_user()
        a = _user_data(alice)
        a.save_profile({"knowledge_level": "advanced"})
        a.save_holdings([{"ticker": "AAPL", "shares": 1, "avg_cost": 1}])
        a.save_plan({"start_age": 50, "events": []})

        b = _user_data(bob)
        assert b.get_profile()["knowledge_level"] == "beginner"
        assert b.get_holdings() == []
        assert b.get_plan() is None
        assert b.active_thread_id() != a.active_thread_id()

    def test_conversations_and_profiles_do_not_cross(self, agent):
        alice, bob = _new_user(), _new_user()
        _user_data(alice).save_holdings([{"ticker": "AAPL", "shares": 1, "avg_cost": 1}])
        _chat(alice, _user_data(alice).active_thread_id(), "alice's secret question")
        _chat(bob, _user_data(bob).active_thread_id(), "bob's question")

        bob_turn = agent.seen[-1]
        assert [m.content for m in bob_turn.messages] == ["bob's question"]
        assert bob_turn.user_profile.portfolio == []

    @pytest.mark.parametrize("operation", ["run", "load", "delete"])
    def test_another_users_thread_is_refused(self, agent, operation):
        from src.workflow.graph import delete_conversation, load_conversation, run_workflow

        alice, bob = _new_user(), _new_user()
        alice_thread = _user_data(alice).active_thread_id()
        _chat(alice, alice_thread, "private")

        with pytest.raises(ValueError):
            if operation == "run":
                run_workflow("let me in", user_id=bob, thread_id=alice_thread)
            elif operation == "load":
                load_conversation(bob, alice_thread)
            else:
                delete_conversation(bob, alice_thread)

        # And alice's conversation is untouched.
        assert len(load_conversation(alice, alice_thread)) == 2

    def test_voice_calls_do_not_cross(self, agent):
        from src.voice.access import check_join, new_voice_room, token_metadata
        from src.core.config import VoiceConfig

        alice, bob = _new_user(), _new_user()
        alice_room = new_voice_room(alice)
        _user_data(alice).start_voice_call(alice_room)
        _voice_turn(alice, alice_room, "alice spoke")

        bob_data = _user_data(bob)
        assert bob_data.voice_calls() == []
        with pytest.raises(ValueError):
            bob_data.start_voice_call(alice_room)
        with pytest.raises(ValueError):
            _voice_turn(bob, alice_room, "let me in")
        voice = VoiceConfig(enabled=True, allowed_emails=["*"])
        assert check_join(bob, alice_room, token_metadata("bob@example.com"), voice) == "room_not_owned"

        _user_data(alice).add_voice_seconds(600)
        _user_data(alice).record_voice_token()
        assert bob_data.voice_seconds_today() == 0.0 and bob_data.voice_tokens_last_hour() == 0
        bob_data.end_voice_call(alice_room, 1)  # ignored: not his thread
        assert "ended_at" not in _user_data(alice).voice_calls()[0]

        # Bob's own call sees none of alice's words, and hers is untouched.
        bob_room = new_voice_room(bob)
        _voice_turn(bob, bob_room, "bob spoke")
        assert [m.content for m in agent.seen[-1].messages] == ["bob spoke"]
        assert [c["thread_id"] for c in _user_data(alice).voice_calls()] == [alice_room]

        # Nor can he delete her call, its record or its transcript (the sidebar's delete).
        from src.workflow.graph import delete_conversation, load_conversation

        with pytest.raises(ValueError):
            bob_data.delete_voice_call(alice_room)
        with pytest.raises(ValueError):
            delete_conversation(bob, alice_room)
        assert [c["thread_id"] for c in _user_data(alice).voice_calls()] == [alice_room]
        assert len(load_conversation(alice, alice_room)) == 2

    def test_recaps_and_continuing_do_not_cross(self, agent):
        from src.voice.access import new_voice_room

        alice, bob = _new_user(), _new_user()
        alice_room = new_voice_room(alice)
        _user_data(alice).start_voice_call(alice_room)
        bob_data = _user_data(bob)
        with pytest.raises(ValueError):
            bob_data.set_call_recap(alice_room, {"summary": "planted"})
        with pytest.raises(ValueError):
            bob_data.set_active_thread(alice_room)
        assert bob_data.voice_call(alice_room) is None
        assert "recap" not in _user_data(alice).voice_call(alice_room)

    def test_a_what_if_chart_survives_the_checkpoint(self, agent, monkeypatch):
        from src.workflow.graph import load_conversation

        chart = {"ages": [40, 41], "baseline": [1.0, 2.0], "scenario": [1.0, 1.5],
                 "markers": [{"age": 41, "label": "Child"}]}

        class ScenarioAgent:
            def run(self, state):
                if state.messages[-1].content != "what if we have a kid":
                    return {"messages": [AIMessage(content="Welcome.", name="Goal Planning Agent")],
                            "final_response": "Welcome."}
                return {"messages": [AIMessage(content="Lower.", name="Goal Planning Agent",
                                               additional_kwargs={"scenario": chart})],
                        "final_response": "Lower.", "scenario": {"chart": chart}}

        monkeypatch.setattr("src.workflow.graph._get_agent", lambda _type: ScenarioAgent())
        user = _new_user()
        thread = _user_data(user).active_thread_id()
        result = _chat(user, thread, "what if we have a kid")
        assert result["scenario"] == {"chart": chart}
        assert load_conversation(user, thread)[1].additional_kwargs == {"scenario": chart}
        # The next turn starts without it (turn_state_reset).
        assert _chat(user, thread, "thanks")["scenario"] is None

    def test_thread_without_user_is_refused(self, agent):
        from src.workflow.graph import run_workflow

        with pytest.raises(ValueError):
            run_workflow("hi", thread_id="g-123:abc")


def _voice_turn(user_id: str, thread_id: str, message: str, heard: str | None = None) -> dict[str, Any]:
    """A turn as the voice worker runs it."""
    from src.workflow.graph import stream_workflow

    sink: dict[str, Any] = {}
    list(stream_workflow(message, sink=sink, user_id=user_id, thread_id=thread_id, channel="voice",
                         interrupted_after=heard))
    return sink


class TestVoiceCalls:
    """A voice call is its own thread: it never replaces or reads the chat thread."""

    def test_interruption_reaches_only_the_next_turn(self, agent):
        from src.voice.access import new_voice_room

        user = _new_user()
        room = new_voice_room(user)
        _voice_turn(user, room, "what is a roth")
        _voice_turn(user, room, "no, traditional", heard="A Roth IRA is")
        _voice_turn(user, room, "thanks")
        assert [s.interrupted_after for s in agent.seen[-3:]] == [None, "A Roth IRA is", None]
        # The saved answer stays whole: the history the agent sees is the full text.
        assert agent.seen[-2].messages[1].content == "answer 1"

    def test_call_is_recorded_without_touching_the_chat_thread(self, backend):
        from src.voice.access import new_voice_room

        user = _new_user()
        data = _user_data(user)
        chat_thread = data.active_thread_id()
        room = new_voice_room(user)
        data.start_voice_call(room)

        assert data.active_thread_id() == chat_thread
        assert [c["thread_id"] for c in data.voice_calls()] == [room]
        assert data.voice_calls()[0]["channel"] == "voice"

    def test_call_end_is_recorded(self, backend):
        from src.voice.access import new_voice_room

        user = _new_user()
        data = _user_data(user)
        room = new_voice_room(user)
        data.start_voice_call(room)
        data.end_voice_call(room, 95.04)
        call = data.voice_calls()[0]
        assert call["seconds"] == 95.0 and call["ended_at"]

    def test_tokens_counted_over_a_rolling_hour(self, backend):
        from datetime import datetime, timedelta, timezone

        data = _user_data(_new_user())
        t0 = datetime(2026, 11, 15, 12, 0, tzinfo=timezone.utc)
        for minutes in (0, 10, 59):
            data.record_voice_token(t0 + timedelta(minutes=minutes))
        assert data.voice_tokens_last_hour(t0 + timedelta(minutes=59)) == 3
        assert data.voice_tokens_last_hour(t0 + timedelta(minutes=61)) == 2

    def test_speak_amounts_is_off_by_default_with_a_saved_default_and_a_call_switch(self, backend):
        from src.voice.access import new_voice_room

        user = _new_user()
        data = _user_data(user)
        room = new_voice_room(user)
        data.start_voice_call(room)
        assert data.speak_amounts() is False and data.speak_amounts(room) is False

        data.set_speak_amounts(True)  # "Speak amounts by default"
        assert data.speak_amounts() is True and data.speak_amounts(room) is True

        data.set_speak_amounts(False, room)  # this call only
        assert data.speak_amounts(room) is False and data.speak_amounts() is True
        assert data.voice_calls()[0]["thread_id"] == room  # the call record is kept

    def test_a_recap_is_saved_on_the_call_record_and_deleted_with_it(self, agent):
        from src.voice.access import new_voice_room
        from src.web_app.voice_panel import _delete_call

        user = _new_user()
        data = _user_data(user)
        room = new_voice_room(user)
        data.start_voice_call(room)
        data.end_voice_call(room, 60)
        data.set_call_recap(room, {"summary": "Roth vs traditional.", "topics": ["Roth IRA"],
                                   "terms": [], "follow_ups": []})
        call = data.voice_call(room)
        assert call["recap"]["summary"] == "Roth vs traditional." and call["recap_at"]
        assert call["seconds"] == 60.0  # merged into the record, not replacing it
        assert data.voice_calls()[0]["recap"]["topics"] == ["Roth IRA"]

        _delete_call(data, room)
        assert data.voice_call(room) is None and data.voice_calls() == []

    def test_continue_in_chat_makes_the_call_the_chat_thread(self, agent):
        from src.voice.access import new_voice_room

        user = _new_user()
        data = _user_data(user)
        data.active_thread_id()
        room = new_voice_room(user)
        data.start_voice_call(room)
        _voice_turn(user, room, "what is a roth")

        data.set_active_thread(room)
        assert data.active_thread_id() == room
        # A typed turn carries on from the call's history.
        _chat(user, room, "and a traditional one?")
        assert [m.content for m in agent.seen[-1].messages] == [
            "what is a roth", "answer 1", "and a traditional one?"]
        assert agent.seen[-1].channel == "chat"  # the voice-only state did not carry over

    def test_deleting_a_call_removes_its_record_and_transcript(self, agent):
        from src.voice.access import new_voice_room
        from src.web_app.voice_panel import _delete_call
        from src.workflow.graph import load_conversation

        user = _new_user()
        data = _user_data(user)
        kept, deleted = new_voice_room(user), new_voice_room(user)
        for room in (kept, deleted):
            data.start_voice_call(room)
            _voice_turn(user, room, "what is a roth")

        _delete_call(data, deleted)

        assert [c["thread_id"] for c in data.voice_calls()] == [kept]
        assert load_conversation(user, deleted) == []
        assert len(load_conversation(user, kept)) == 2

    def test_consent_is_remembered_per_user(self, backend):
        alice, bob = _user_data(_new_user()), _user_data(_new_user())
        alice.set_speak_amounts(True)  # other settings survive the consent being saved
        assert alice.voice_consented() is False
        alice.set_voice_consent()
        assert alice.voice_consented() is True and alice.speak_amounts() is True
        assert bob.voice_consented() is False

    def test_speak_amounts_switch_is_per_user(self, backend):
        from src.voice.access import new_voice_room

        alice, bob = _new_user(), _new_user()
        alice_room = new_voice_room(alice)
        _user_data(alice).start_voice_call(alice_room)
        _user_data(alice).set_speak_amounts(True)
        _user_data(alice).set_speak_amounts(True, alice_room)

        bob_data = _user_data(bob)
        assert bob_data.speak_amounts() is False
        assert bob_data.speak_amounts(alice_room) is False  # her call's switch isn't his to read
        with pytest.raises(ValueError):
            bob_data.set_speak_amounts(False, alice_room)
        assert _user_data(alice).speak_amounts(alice_room) is True

    def test_voice_turn_carries_speak_amounts(self, agent):
        from src.voice.access import new_voice_room
        from src.workflow.graph import stream_workflow

        user = _new_user()
        room = new_voice_room(user)
        list(stream_workflow("how am I doing", sink={}, user_id=user, thread_id=room, channel="voice",
                             speak_amounts=True))
        list(stream_workflow("and now", sink={}, user_id=user, thread_id=room, channel="voice"))
        assert [s.speak_amounts for s in agent.seen[-2:]] == [True, False]

    def test_voice_seconds_reset_each_utc_day(self, backend):
        from datetime import datetime, timedelta, timezone

        data = _user_data(_new_user())
        day = datetime(2026, 11, 15, 23, 50, tzinfo=timezone.utc)
        data.add_voice_seconds(300, now=day)
        assert data.add_voice_seconds(60.5, now=day) == 360.5
        assert data.voice_seconds_today(day) == 360.5
        assert data.voice_seconds_today(day + timedelta(minutes=20)) == 0.0

    def test_voice_turns_stay_in_the_call_thread(self, agent):
        from src.voice.access import new_voice_room
        from src.workflow.graph import load_conversation

        user = _new_user()
        chat_thread = _user_data(user).active_thread_id()
        _chat(user, chat_thread, "typed question")
        room = new_voice_room(user)
        _user_data(user).start_voice_call(room)
        _voice_turn(user, room, "spoken one")
        _voice_turn(user, room, "spoken two")

        assert agent.seen[-1].channel == "voice"
        assert [m.content for m in agent.seen[-1].messages if m.type == "human"] == ["spoken one", "spoken two"]
        assert [m.content for m in load_conversation(user, chat_thread) if m.type == "human"] == ["typed question"]


# ── History window sent to the model ───────────────────────────────────────

class TestTrimHistory:
    def _history(self, turns: int) -> list:
        messages = []
        for i in range(turns):
            messages += [HumanMessage(content=f"q{i}"), AIMessage(content=f"a{i}")]
        return messages

    def test_window_is_bounded_and_opens_on_a_user_turn(self):
        trimmed = trim_history(self._history(10) + [HumanMessage(content="now")], 5)
        assert trimmed[0].type == "human"
        assert len(trimmed) <= 5
        assert trimmed[-1].content == "now"

    def test_agent_sends_bounded_history(self, monkeypatch):
        from src.core.config import get_settings

        monkeypatch.setattr(get_settings().workflow, "max_history_messages", 4)
        with patch("src.agents.finance_qa_agent.get_retriever"), \
             patch("src.agents.finance_qa_agent.FredClient"), \
             patch("src.agents.base_agent.get_llm"):
            from src.agents.finance_qa_agent import FinanceQAAgent
            agent = FinanceQAAgent()
        state = FinnieState(messages=self._history(10) + [HumanMessage(content="now")])

        sent = agent._build_messages(state, "ctx")[1:]   # drop the system message
        assert len(sent) <= 4
        assert sent[0].type == "human" and sent[-1].content == "now"


# ── Page save rules (never save untouched example data) ────────────────────

class TestSaveIfChanged:
    @pytest.fixture(autouse=True)
    def _fake_streamlit(self, monkeypatch):
        monkeypatch.setattr("src.web_app.session.st.session_state", {}, raising=False)
        monkeypatch.setattr("src.web_app.session.st.warning", MagicMock())

    def test_first_render_sets_baseline_without_saving(self):
        from src.web_app.session import save_if_changed

        save = MagicMock()
        save_if_changed("k", {"example": True}, save, "x")
        save_if_changed("k", {"example": True}, save, "x")
        save.assert_not_called()

    def test_saves_once_per_real_change(self):
        from src.web_app.session import save_if_changed

        save = MagicMock()
        save_if_changed("k", [1], save, "x")
        save_if_changed("k", [1, 2], save, "x")
        save_if_changed("k", [1, 2], save, "x")
        save.assert_called_once_with([1, 2])

    def test_save_failure_warns_instead_of_raising(self):
        from src.web_app import session

        save_if_changed = session.save_if_changed
        failing = MagicMock(side_effect=RuntimeError("db down"))
        save_if_changed("k", 1, failing, "Couldn't save")
        save_if_changed("k", 2, failing, "Couldn't save")
        session.st.warning.assert_called_once_with("Couldn't save")

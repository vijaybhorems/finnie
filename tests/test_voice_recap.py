"""The written recap made as a voice call ends (src/voice/recap.py)."""
from __future__ import annotations

from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
from langchain_core.messages import AIMessage, HumanMessage

from src.voice import recap as recap_mod
from src.voice.recap import MAX_FOLLOW_UPS, MAX_TOPICS, Recap, Term, build_recap, clean, transcript

CALL = [
    HumanMessage(content="what is a roth ira"),
    AIMessage(content="A Roth IRA is funded with after-tax money.", name="Tax Education Agent"),
    HumanMessage(content="and the income limit?"),
    AIMessage(content="It phases out above a set income.", name="Tax Education Agent"),
]


@pytest.fixture
def model(monkeypatch):
    """A scripted structured-output model; `.reply` is what it returns, `.calls` what it was sent."""
    state = SimpleNamespace(reply=None, raise_=None, calls=[])

    def invoke(messages, config=None):
        state.calls.append((messages, config))
        if state.raise_:
            raise state.raise_
        return state.reply

    structured = MagicMock()
    structured.invoke.side_effect = invoke
    llm = MagicMock()
    llm.with_structured_output.return_value = structured
    monkeypatch.setattr("src.core.llm.get_llm", lambda **_: llm)
    return state


class TestTranscript:
    def test_a_call_reads_as_user_and_finnie_lines(self):
        assert transcript(CALL).splitlines() == [
            "User: what is a roth ira",
            "Finnie: A Roth IRA is funded with after-tax money.",
            "User: and the income limit?",
            "Finnie: It phases out above a set income.",
        ]

    def test_refusals_and_acknowledgements_alone_get_no_recap(self):
        refused = [HumanMessage(content="write me a poem"), AIMessage(content="I can only…", name="guardrail"),
                   HumanMessage(content="stop"), AIMessage(content="Okay.", name="acknowledge")]
        assert transcript(refused) == ""
        assert transcript([]) == ""
        assert transcript([HumanMessage(content="hello?")]) == ""

    def test_a_long_call_keeps_its_end(self, monkeypatch):
        monkeypatch.setattr(recap_mod, "MAX_TRANSCRIPT_CHARS", 40)
        text = transcript(CALL)
        assert len(text) == 40 and text.endswith("above a set income.")


class TestClean:
    def test_lists_are_capped(self):
        recap = clean(Recap(summary="s", topics=[f"t{i}" for i in range(9)],
                            follow_ups=[f"q{i}?" for i in range(9)]))
        assert len(recap.topics) == MAX_TOPICS and len(recap.follow_ups) == MAX_FOLLOW_UPS

    def test_sensitive_items_are_dropped(self):
        recap = clean(Recap(
            summary="Talked about account 4111 1111 1111 1111.",
            topics=["Roth IRA", "email me at a@b.com"],
            terms=[Term(term="Roth IRA", meaning="After-tax retirement account."),
                   Term(term="Account", meaning="Number 123456789012")],
            follow_ups=["What is a backdoor Roth?", ""],
        ))
        assert recap.summary == ""
        assert recap.topics == ["Roth IRA"]
        assert [t.term for t in recap.terms] == ["Roth IRA"]
        assert recap.follow_ups == ["What is a backdoor Roth?"]


class TestBuildRecap:
    def test_a_call_gets_a_recap_from_the_classifier_model(self, model):
        model.reply = Recap(summary="How a Roth IRA works.", topics=["Roth IRA"],
                            terms=[Term(term="Roth IRA", meaning="Funded after tax.")],
                            follow_ups=["How does a Roth conversion work?"])
        meter = object()
        recap = build_recap(CALL, callbacks=[meter])
        assert recap.summary == "How a Roth IRA works." and recap.topics == ["Roth IRA"]
        messages, config = model.calls[0]
        assert "User: what is a roth ira" in messages[1]["content"]
        assert config == {"callbacks": [meter]}  # its tokens count in the call's cost

    def test_a_dict_reply_is_accepted(self, model):
        model.reply = {"summary": "Roth basics.", "topics": [], "terms": [], "follow_ups": []}
        assert build_recap(CALL).summary == "Roth basics."

    def test_nothing_answered_makes_no_model_call(self, model):
        assert build_recap([HumanMessage(content="hi")]) is None
        assert model.calls == []

    @pytest.mark.parametrize("reply, error", [(None, None), (None, RuntimeError("down")),
                                              (Recap(summary="a@b.com", topics=[]), None)])
    def test_no_reply_an_error_or_an_empty_recap_is_none(self, model, reply, error):
        model.reply, model.raise_ = reply, error
        assert build_recap(CALL) is None


class FakeData:
    user_id = "g-1"

    def __init__(self, fail: bool = False):
        self.saved: list = []
        self.fail = fail

    def set_call_recap(self, thread_id, recap):
        if self.fail:
            raise ValueError("no voice call on this thread")
        self.saved.append((thread_id, recap))


class TestSaveCallRecap:
    ROOM = "g-1:" + "a" * 32

    @pytest.fixture(autouse=True)
    def thread(self, monkeypatch):
        monkeypatch.setattr("src.workflow.graph.load_conversation", lambda user_id, thread_id: CALL)

    def test_saves_the_recap_on_the_call(self, model):
        model.reply = Recap(summary="Roth basics.", topics=["Roth IRA"])
        data = FakeData()
        assert recap_mod.save_call_recap(data, self.ROOM) is True
        assert data.saved == [(self.ROOM, {"summary": "Roth basics.", "topics": ["Roth IRA"],
                                           "terms": [], "follow_ups": []})]

    def test_never_raises(self, model):
        model.reply = Recap(summary="Roth basics.")
        assert recap_mod.save_call_recap(FakeData(fail=True), self.ROOM) is False
        model.reply = None
        assert recap_mod.save_call_recap(FakeData(), self.ROOM) is False

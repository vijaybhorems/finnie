"""The written recap of a voice call, made as the call ends.

Pure (no LiveKit), so CI tests it. The worker's close handler calls
`build_recap()` with the call's saved thread, after the memory saves and
before the call summary (so its tokens count in the call's cost), and stores
the result on the call's record (`UserData.set_call_recap`). The Chat page
shows it once the call ends, and the sidebar's Voice calls panel keeps it.

The recap is shown, never spoken, so written figures may appear. It lists
follow-up questions, never actions: Finnie doesn't recommend buying or selling.
Every item also goes through the memory extractor's `is_sensitive()`, the same
deterministic backstop memories get, since the transcript may hold an account
number the user read out.
"""
from __future__ import annotations

from typing import Any, Optional

from pydantic import BaseModel, Field

from src.utils.logger import get_logger

logger = get_logger(__name__)

# Answers that aren't an answer: a refusal ("guardrail") or a bare "stop" acknowledged.
_NOT_ANSWERS = {"guardrail", "acknowledge"}
# The call's transcript sent to the model, newest kept. A 20-minute call is far below it.
MAX_TRANSCRIPT_CHARS = 24_000
MAX_TOPICS, MAX_TERMS, MAX_FOLLOW_UPS = 5, 5, 3

_RECAP_SYSTEM = """You write the recap shown on screen after a voice call between \
a user and Finnie, an AI finance education assistant. Use only what the transcript says.

- summary: one sentence on what the call covered.
- topics: the subjects discussed, a few words each, at most 5.
- terms: finance terms Finnie explained on the call, each with a one-sentence plain \
meaning, at most 5. Leave out terms Finnie did not explain.
- follow_ups: at most 3 questions the user might ask Finnie next, in the user's voice \
("How does a Roth conversion work?"). Never suggest buying, selling or holding a security.

Never include account numbers, card numbers, email addresses or other identifiers, \
even if the user said them."""


class Term(BaseModel):
    term: str
    meaning: str


class Recap(BaseModel):
    summary: str = Field(description="One sentence on what the call covered.")
    topics: list[str] = Field(default_factory=list, description="Subjects discussed, at most 5.")
    terms: list[Term] = Field(default_factory=list, description="Terms Finnie explained, at most 5.")
    follow_ups: list[str] = Field(default_factory=list, description="Questions to ask next, at most 3.")


def transcript(messages: list[Any]) -> str:
    """The call as "User:" / "Finnie:" lines, or "" when Finnie answered nothing.

    Refusals and acknowledgements don't count as answers, so a call of only
    those gets no recap.
    """
    from src.core.llm import message_text

    lines: list[str] = []
    answered = False
    for message in messages:
        kind = getattr(message, "type", "")
        text = " ".join(message_text(message).split())
        if not text:
            continue
        if kind == "human":
            lines.append(f"User: {text}")
        elif kind == "ai":
            lines.append(f"Finnie: {text}")
            answered = answered or (getattr(message, "name", None) or "") not in _NOT_ANSWERS
    if not answered:
        return ""
    joined = "\n".join(lines)
    return joined[-MAX_TRANSCRIPT_CHARS:]


def clean(recap: Recap) -> Recap:
    """Cap each list and drop any item `is_sensitive()` flags."""
    from src.memory.extractor import is_sensitive

    def ok(*texts: str) -> bool:
        return all(text.strip() and not is_sensitive(text) for text in texts)

    summary = recap.summary.strip() if ok(recap.summary) else ""
    return Recap(
        summary=summary,
        topics=[t.strip() for t in recap.topics if ok(t)][:MAX_TOPICS],
        terms=[Term(term=t.term.strip(), meaning=t.meaning.strip())
               for t in recap.terms if ok(t.term, t.meaning)][:MAX_TERMS],
        follow_ups=[q.strip() for q in recap.follow_ups if ok(q)][:MAX_FOLLOW_UPS],
    )


def build_recap(messages: list[Any], callbacks: Optional[list] = None) -> Optional[Recap]:
    """The recap of a call's saved `messages`, or None (nothing answered, or the model failed)."""
    text = transcript(messages)
    if not text:
        return None
    from src.core.config import get_settings
    from src.core.llm import get_llm

    settings = get_settings()
    try:
        llm = get_llm(streaming=False, model=settings.llm.classifier_model)
        result = llm.with_structured_output(Recap).invoke(
            [
                {"role": "system", "content": _RECAP_SYSTEM},
                {"role": "user", "content": f"Transcript of the call:\n{text}"},
            ],
            config={"callbacks": callbacks} if callbacks else None,
        )
    except Exception as exc:  # noqa: BLE001 — a recap is best-effort; the call has ended
        logger.warning("voice_recap_model_failed", error_type=type(exc).__name__)
        return None
    if result is None:
        return None
    if isinstance(result, dict):
        result = Recap(**result)
    recap = clean(result)
    if not (recap.summary or recap.topics):
        return None
    return recap


def save_call_recap(user_data: Any, thread_id: str, callbacks: Optional[list] = None) -> bool:
    """Make the recap of `thread_id` from its saved thread and store it. True if one was saved.

    Called by the worker's close handler in a thread. Never raises: the call has
    already ended, and a missing recap only shows as "unavailable" on the page.
    """
    from src.workflow.graph import load_conversation

    try:
        messages = load_conversation(user_data.user_id, thread_id)
        recap = build_recap(messages, callbacks)
        if recap is None:
            logger.info("voice_recap_skipped")
            return False
        user_data.set_call_recap(thread_id, recap.model_dump())
    except Exception as exc:  # noqa: BLE001
        logger.warning("voice_recap_failed", error_type=type(exc).__name__)
        return False
    logger.info("voice_recap_saved", topics=len(recap.topics), terms=len(recap.terms))
    return True

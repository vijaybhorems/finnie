"""Chat page — multi-turn conversational interface.

The conversation is a persistent LangGraph thread owned by the signed-in user
(see UserData.active_thread_id), so it survives refreshes, restarts and a
second device. session_state only caches what is drawn on screen.
"""
from __future__ import annotations

import html
from typing import Optional

import streamlit as st

from src.core.config import get_settings
from src.core.llm import message_text
from src.web_app.markdown import render_safe, render_safe_stream
from src.web_app.theme import page_header
from src.memory.service import schedule_remember_turn
from src.web_app import voice
from src.web_app.call_recap import render_recap
from src.web_app.session import current_user_data, persisted
from src.utils.logger import get_logger
from src.workflow.graph import (
    AGENT_NAMES,
    delete_conversation,
    load_conversation,
    run_workflow,
    stream_workflow,
)

logger = get_logger(__name__)

_AGENT_LABELS = {
    "finance_qa": "📚 Finance Q&A",
    "portfolio": "📊 Portfolio Analysis",
    "market_analysis": "📈 Market Analysis",
    "goal_planning": "🎯 Goal Planning",
    "news_synthesizer": "📰 News Synthesis",
    "tax_education": "🧾 Tax Education",
    "briefing": "🗞️ Briefing",
    "error": "⚠️ Error",
}

# Turns that must not be learned from: guardrail refusals, "stop"/"never mind", and errors.
_NO_MEMORY_AGENTS = {"out_of_scope", "acknowledge", "error"}

_QUICK_PROMPTS = [
    ("📐", "What is a P/E ratio?"),
    ("📈", "How does compound interest work?"),
    ("🧾", "Explain the difference between Roth and Traditional IRA"),
    ("🌱", "How should a beginner start investing?"),
    ("🧺", "What are index funds?"),
    ("✂️", "Explain tax-loss harvesting"),
    ("📰", "What's happening in the market today?"),
    ("🗞️", "Brief me on my portfolio and the market"),
]

_USER_AVATAR = ":material/person:"
_FINNIE_AVATAR = ":material/insights:"


def render_chat_page() -> None:
    _ensure_conversation()

    # During a call the typed conversation steps aside; it is back when the call ends.
    if voice.in_call():
        page_header("🎙️", "Voice call", "Finnie answers aloud; the full answers appear here")
        voice.render_voice_session(_AGENT_LABELS)
        return

    if not st.session_state.messages:
        _render_empty_state()
    else:
        head, clear = st.columns([4, 1], vertical_alignment="center")
        page_header("💬", "Chat", "Ask anything about investing, markets, taxes or planning", container=head)
        with clear.popover("New chat", icon=":material/add_comment:", use_container_width=True):
            st.caption("Start over? This deletes the current conversation.")
            if st.button("Delete and start new", type="primary", use_container_width=True):
                _clear_conversation()
                st.rerun()

    # The call that just ended: its recap, once the worker has written it.
    render_recap()

    # Display conversation history
    for msg in st.session_state.messages:
        role = msg["role"]
        with st.chat_message(role, avatar=_USER_AVATAR if role == "user" else _FINNIE_AVATAR):
            st.markdown(render_safe(msg["content"]))
            if msg.get("chart"):
                _render_chart(msg["chart"])
            if role == "assistant" and "agent" in msg:
                st.markdown(_agent_chip(msg), unsafe_allow_html=True)

    # Handle pending quick prompt
    if "pending_prompt" in st.session_state:
        user_input = st.session_state.pop("pending_prompt")
        _process_message(user_input)
        st.rerun()

    # Chat input, with Talk beside it for users voice is offered to.
    if user_input := _chat_input():
        _process_message(user_input)
        st.rerun()


def _chat_input() -> Optional[str]:
    placeholder = "Ask about investing, markets, taxes or planning…"
    bottom = getattr(st, "bottom", None)  # the pinned area st.chat_input lives in
    if bottom is None or not voice.voice_offered():
        return st.chat_input(placeholder)
    with bottom, st.container(horizontal=True, vertical_alignment="bottom", wrap=False, key="fn-input-row"):
        user_input = st.chat_input(placeholder)
        voice.render_talk_button(st)
    return user_input


def _render_empty_state() -> None:
    first_name = (getattr(st.user, "given_name", None) or getattr(st.user, "name", None) or "").split(" ")[0]
    greeting = f"Hi {html.escape(first_name)}," if first_name else "Hi there,"
    st.markdown(
        f'<div class="fn-hello">{greeting} <span>what shall we explore?</span></div>'
        '<div class="fn-sub">Ask anything about investing, markets, taxes, or financial planning — '
        "or start with one of these.</div>",
        unsafe_allow_html=True,
    )
    with st.container(key="fn-prompts"):
        for row in range(0, len(_QUICK_PROMPTS), 4):
            cols = st.columns(4)
            for col, (i, (icon, prompt)) in zip(cols, enumerate(_QUICK_PROMPTS[row:row + 4], start=row)):
                if col.button(f"{icon}\u2002{prompt}", key=f"qp_{i}", use_container_width=True):
                    st.session_state.pending_prompt = prompt
                    st.rerun()


def _render_chart(chart: dict) -> None:
    """A "what if" projection: the current plan and the scenario, by age."""
    import pandas as pd

    try:
        frame = pd.DataFrame(
            {"Current plan": chart["baseline"], "What if": chart["scenario"]},
            index=pd.Index(chart["ages"], name="Age"),
        )
    except (KeyError, TypeError, ValueError):  # a malformed saved chart: the answer alone
        return
    st.line_chart(frame, height=220, color=["#8A99A8", "#2E86DE"], y_label="Net worth ($)")
    markers = [f"{m['label']} at {m['age']}" for m in chart.get("markers") or [] if "label" in m and "age" in m]
    if markers:
        st.caption("Projected by Finnie's planning engine. Events: " + ", ".join(markers) + ".")


def _agent_chip(msg: dict) -> str:
    label = html.escape(_AGENT_LABELS.get(msg["agent"], msg["agent"]))
    reasoning = msg.get("reasoning", "")
    why = f' <span class="fn-chip-why">· {html.escape(reasoning)}</span>' if reasoning else ""
    if msg.get("cached"):
        return f'<span class="fn-chip fast">⚡ Instant answer · {label}</span>'
    return f'<span class="fn-chip">{label}{why}</span>'


def _ensure_conversation() -> None:
    """Resolve the user's chat thread and redraw it whenever it changes.

    The active thread is saved, not held per browser session, and it is checked
    on every run (one store read). Otherwise a "New chat" or "Continue in chat"
    on one device left the other showing the old conversation and writing on to
    it, so its next question arrived with none of the context on screen.
    """
    user_data = current_user_data()
    current = st.session_state.get("chat_thread_id")
    try:
        thread_id = user_data.active_thread_id()
    except Exception as exc:  # noqa: BLE001 — keep this page's thread through a database hiccup
        logger.error("chat_thread_check_failed", error=str(exc), error_type=type(exc).__name__)
        if current and user_data.owns_thread(current):
            return
        thread_id = None
        st.warning("Couldn't load your saved conversation — this chat won't be saved.")

    # owns_thread too: a sign-out and sign-in within the same browser session.
    if current and current == thread_id and user_data.owns_thread(current) and "messages" in st.session_state:
        return
    st.session_state.chat_thread_id = thread_id
    st.session_state.messages = _saved_messages(user_data.user_id, thread_id) if thread_id else []


def _saved_messages(user_id: str, thread_id: str) -> list[dict]:
    return persisted(
        lambda: _display_messages(load_conversation(user_id, thread_id)),
        [],
        "Couldn't load your earlier messages.",
    )


def _catch_up_with_saved_thread() -> None:
    """Before a turn: redraw from the saved thread if another device added to it.

    The turn's history comes from the checkpoint, so without this the user
    would be answered with context this page never showed them.
    """
    thread_id = st.session_state.get("chat_thread_id")
    if not thread_id:
        return
    try:
        saved = _display_messages(load_conversation(current_user_data().user_id, thread_id))
    except Exception as exc:  # noqa: BLE001 — the turn still runs; only the redraw is skipped
        logger.error("chat_catch_up_failed", error=str(exc), error_type=type(exc).__name__)
        return
    if len(saved) != len(st.session_state.messages):
        st.session_state.messages = saved


def _clear_conversation() -> None:
    user_data = current_user_data()
    old_thread: Optional[str] = st.session_state.get("chat_thread_id")
    if old_thread:
        persisted(
            lambda: delete_conversation(user_data.user_id, old_thread),
            None,
            "Couldn't delete the saved conversation.",
        )
    st.session_state.chat_thread_id = persisted(
        user_data.new_thread, None, "Couldn't start a new saved conversation."
    )
    st.session_state.messages = []


def _display_messages(messages: list) -> list[dict]:
    """Chat bubbles for a saved thread.

    Routing reasoning and cache-hit flags are not stored, so a redrawn answer
    shows only which agent handled it.
    """
    shown: list[dict] = []
    for message in messages:
        if message.type == "human":
            shown.append({"role": "user", "content": message_text(message)})
        elif message.type == "ai":
            entry = {"role": "assistant", "content": message_text(message)}
            # Agents sign with their display name; FAQ-cache hits with the node key.
            agent = AGENT_NAMES.get(message.name or "", message.name)
            if agent in _AGENT_LABELS:
                entry["agent"] = agent
            chart = (getattr(message, "additional_kwargs", None) or {}).get("scenario")
            if chart:  # a "what if" projection, saved with its answer
                entry["chart"] = chart
            shown.append(entry)
    return shown


def _run_turn(user_input: str) -> dict:
    """Execute one workflow turn, streaming into the chat when enabled.

    The history comes from the saved thread. If persistence was unavailable
    (no thread id), the turn runs one-shot, without earlier context.
    """
    # Draw the question now; the history loop above ran before it was asked.
    with st.chat_message("user", avatar=_USER_AVATAR):
        st.markdown(render_safe(user_input))

    turn = {
        "user_message": user_input,
        "user_profile": st.session_state.get("user_profile"),
        "user_id": current_user_data().user_id,
        "thread_id": st.session_state.get("chat_thread_id"),
    }
    if not get_settings().fast_path.streaming:
        with st.spinner("Finnie is thinking..."):
            return run_workflow(**turn)

    # Streaming path: render tokens as they arrive; `sink` receives the full
    # result once the graph finishes.
    sink: dict = {}
    with st.chat_message("assistant", avatar=_FINNIE_AVATAR):
        st.write_stream(render_safe_stream(stream_workflow(**turn, sink=sink)))
    return sink


def _process_message(user_input: str) -> None:
    _catch_up_with_saved_thread()
    # Add user message to display history
    st.session_state.messages.append({"role": "user", "content": user_input})

    try:
        result = _run_turn(user_input)
        response = result.get("final_response", "")
        agent_used = result.get("agent_used", "finance_qa")
        reasoning = result.get("router_reasoning", "")

        # Add assistant message to display history
        st.session_state.messages.append({
            "role": "assistant",
            "content": response,
            "agent": agent_used,
            "reasoning": reasoning,
            "cached": bool(result.get("cache_hit", False)),
            "chart": (result.get("scenario") or {}).get("chart"),
        })

        # Learn lasting facts from what the user said, in the background — the
        # answer is already on screen. Refused and failed turns teach nothing.
        if agent_used not in _NO_MEMORY_AGENTS:
            schedule_remember_turn(current_user_data().user_id, user_input)

    except Exception as exc:
        error_msg = f"Sorry, I encountered an error: {exc}"
        st.session_state.messages.append({
            "role": "assistant",
            "content": error_msg,
            "agent": "error",
        })

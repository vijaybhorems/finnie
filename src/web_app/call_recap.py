"""A voice call's recap on the Chat page, and continuing the call in chat.

The worker writes the recap as the call ends (src/voice/recap.py), a few
seconds after the page has already gone back to chat. So `end_call()` marks the
room pending, and the card polls the call's record in a fragment until the
recap is there, or gives up after RECAP_WAIT_S and points at the transcript.

"Continue in chat" makes the call's thread the Chat page's conversation
(`UserData.set_active_thread`). A call is a normal saved thread, so typed turns
carry on from it; starting a call never does this on its own.
"""
from __future__ import annotations

import time
from typing import Any, Optional

import streamlit as st

from src.web_app.markdown import render_safe
from src.web_app.session import current_user_data, persisted

CHAT_PAGE = "💬 Chat"  # app.PAGES[0]; here so the sidebar can switch to it
RECAP_WAIT_S = 25.0
_PENDING = "recap_pending"  # {"room", "since"} while the worker writes it
_SHOWN = "recap_shown"  # {"room", "recap"} once it is here (None: it didn't come)


def expect_recap(room: str) -> None:
    """After a call ended normally: show its recap when the worker has saved it."""
    st.session_state.pop(_SHOWN, None)
    st.session_state[_PENDING] = {"room": room, "since": time.time()}


def continue_in_chat(thread_id: str) -> bool:
    """Open a call's thread as the chat conversation. True if it opened.

    Use it as a button callback: it switches the page, which a widget-bound key
    only allows before the widgets are drawn.
    """
    user_data = current_user_data()
    if not persisted(lambda: user_data.set_active_thread(thread_id) or True, False,
                     "Couldn't open that call in chat."):
        return False
    # _ensure_conversation re-resolves the thread and redraws its messages.
    for key in ("chat_thread_id", "messages", _PENDING, _SHOWN):
        st.session_state.pop(key, None)
    st.session_state.nav = st.session_state.nav_mobile = CHAT_PAGE
    return True


def forget_thread(thread_id: str) -> None:
    """A call was deleted: if the chat was showing it, start the chat afresh."""
    if st.session_state.get("chat_thread_id") == thread_id:
        st.session_state.pop("chat_thread_id", None)
        st.session_state.pop("messages", None)
    for key in (_PENDING, _SHOWN):
        if (st.session_state.get(key) or {}).get("room") == thread_id:
            st.session_state.pop(key, None)


def _ask(room: str, question: str) -> None:
    """A follow-up, asked in the call's own conversation so "it" and "that" still make sense."""
    if continue_in_chat(room):
        st.session_state.pending_prompt = question


def _dismiss() -> None:
    st.session_state.pop(_PENDING, None)
    st.session_state.pop(_SHOWN, None)


def render_recap() -> None:
    """The latest call's recap card on the Chat page, if there is one to show."""
    if _PENDING in st.session_state:
        _wait_for_recap()
    shown = st.session_state.get(_SHOWN)
    if shown:
        recap_card(shown["room"], shown["recap"], key="latest")


@st.fragment(run_every=2)
def _wait_for_recap() -> None:
    pending = st.session_state.get(_PENDING)
    if not pending:
        return
    room = pending["room"]
    call = persisted(lambda: current_user_data().voice_call(room), None, "Couldn't load your call recap.")
    recap = (call or {}).get("recap")
    if recap or time.time() - pending["since"] > RECAP_WAIT_S:
        st.session_state.pop(_PENDING, None)
        st.session_state[_SHOWN] = {"room": room, "recap": recap}
        st.rerun()  # the whole page: the card is drawn outside this polling fragment
    st.caption(":material/hourglass_top: Preparing your call recap…")


def recap_card(room: str, recap: Optional[dict[str, Any]], key: str, actions: bool = True) -> None:
    """A recap: summary, topics, terms, follow-up questions, and its actions."""
    with st.container(border=True, key=f"fn-recap-{key}"):
        st.markdown("**:material/summarize: Call recap**")
        if not recap:
            st.caption("The recap isn't available. The call's transcript is under Voice calls in the sidebar.")
        else:
            if recap.get("summary"):
                st.markdown(render_safe(recap["summary"]))
            if recap.get("topics"):
                st.caption(render_safe(" · ".join(recap["topics"])))
            for term in recap.get("terms") or []:
                st.markdown(f"**{render_safe(term.get('term', ''))}**: {render_safe(term.get('meaning', ''))}")
            follow_ups = recap.get("follow_ups") or []
            if follow_ups and actions:
                st.caption("Ask next")
                for i, question in enumerate(follow_ups):
                    st.button(question, key=f"recap_q_{key}_{i}", icon=":material/arrow_forward:",
                              on_click=_ask, args=(room, question))
        if actions:
            left, right = st.columns(2)
            left.button("Continue this conversation", key=f"recap_continue_{key}", type="primary",
                        icon=":material/forum:", on_click=continue_in_chat, args=(room,),
                        use_container_width=True)
            right.button("Dismiss", key=f"recap_dismiss_{key}", on_click=_dismiss, use_container_width=True)

"""Portfolio analysis page — interactive portfolio input with visualizations."""
from __future__ import annotations

import time
from typing import Optional

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from src.data.yfinance_client import YFinanceClient
from src.web_app.markdown import render_safe
from src.web_app.theme import page_header
from src.workflow.graph import run_workflow
from src.persistence.user_data import clean_holdings
from src.web_app.session import current_user_data, current_user_id, persisted, save_if_changed
from src.utils.logger import get_logger

logger = get_logger(__name__)

# The AI analysis, kept in session_state so it survives reruns:
# {"status": "running" | "done" | "failed", "started": epoch, "holdings": [...], "text": str}
_AI = "portfolio_ai"
# A run still "running" after this is treated as lost (its script run was stopped).
_AI_TIMEOUT_S = 180


def render_portfolio_page() -> None:
    page_header("📊", "Portfolio", "Enter your holdings for an AI-powered portfolio analysis")
    # One page, not tabs: the analysis used to run inside a second tab the user
    # wasn't looking at, so "Get AI Analysis" seemed to do nothing and was tapped
    # again and again (eight paid runs in thirty seconds on a phone).
    _render_holdings_input()
    _render_ai_analysis()


_EXAMPLE_HOLDINGS = [
    {"ticker": "AAPL", "shares": 10.0, "avg_cost": 150.0},
    {"ticker": "MSFT", "shares": 5.0, "avg_cost": 300.0},
    {"ticker": "VTI", "shares": 20.0, "avg_cost": 220.0},
]


def _render_holdings_input() -> None:
    st.subheader("Your Holdings")
    user_data = current_user_data()

    if "portfolio_holdings" not in st.session_state:
        saved = persisted(user_data.get_holdings, [], "Couldn't load your saved holdings.")
        st.session_state.portfolio_holdings = saved or _EXAMPLE_HOLDINGS
        st.session_state.portfolio_is_example = not saved

    if st.session_state.get("portfolio_is_example"):
        st.caption("These are example holdings. Edit the table to save your own portfolio.")

    # Editable table
    holdings_df = pd.DataFrame(st.session_state.portfolio_holdings)
    edited_df = st.data_editor(
        holdings_df,
        num_rows="dynamic",
        column_config={
            "ticker": st.column_config.TextColumn("Ticker", max_chars=5),
            "shares": st.column_config.NumberColumn("Shares", min_value=0.0, format="%.2f"),
            "avg_cost": st.column_config.NumberColumn("Avg Cost ($)", min_value=0.0, format="$%.2f"),
        },
        use_container_width=True,
        key="holdings_editor",
    )

    # Saved as soon as the table differs from what was first shown — so the
    # untouched example is never saved as the user's portfolio. Saved holdings
    # are what the chat agents see (hydrate node).
    edited = clean_holdings(edited_df.to_dict(orient="records"))
    if edited != st.session_state.get("_saved_holdings", edited):
        st.session_state.portfolio_is_example = False
    save_if_changed("_saved_holdings", edited, user_data.save_holdings,
                    "Couldn't save your holdings right now.")

    col1, col2 = st.columns(2)
    if col1.button("📊 Fetch Current Data", type="primary", use_container_width=True):
        holdings = _save_holdings_now(user_data, edited)
        with st.spinner("Fetching market data..."):
            # Fetch + store only; rendering happens once in the block below so the
            # charts aren't drawn twice in the same run.
            st.session_state.portfolio_metrics = YFinanceClient().get_portfolio_metrics(holdings)

    if col2.button("🤖 Get AI Analysis", type="secondary", use_container_width=True):
        st.session_state.portfolio_ai_requested = _save_holdings_now(user_data, edited)

    # Render fetched metrics once per run (persists across reruns).
    if "portfolio_metrics" in st.session_state:
        _render_portfolio_metrics(st.session_state.portfolio_metrics)


def _save_holdings_now(user_data, holdings: list[dict]) -> list[dict]:
    """Explicit save on a button click: the user has chosen to use these holdings."""
    saved = persisted(lambda: user_data.save_holdings(holdings), holdings,
                      "Couldn't save your holdings right now.")
    st.session_state.portfolio_holdings = saved
    st.session_state._saved_holdings = saved
    st.session_state.portfolio_is_example = False
    return saved


def _render_portfolio_metrics(metrics: dict) -> None:
    if "error" in metrics:
        st.error(f"Error fetching data: {metrics['error']}")
        return

    # KPI row
    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Total Value", f"${metrics['total_value']:,.2f}")
    col2.metric("Total Cost", f"${metrics['total_cost']:,.2f}")

    gain = metrics["total_gain_loss"]
    gain_pct = metrics["total_gain_loss_pct"]
    col3.metric("Total Gain/Loss", f"${gain:,.2f}", f"{gain_pct:+.2f}%")
    col4.metric("Holdings", len(metrics.get("holdings", [])))

    _render_portfolio_charts(metrics)


def _render_portfolio_charts(metrics: dict) -> None:
    holdings_list = metrics.get("holdings", [])
    if not holdings_list:
        return

    df = pd.DataFrame(holdings_list)

    # Allocation pie chart
    fig_alloc = px.pie(
        df,
        values="position_value",
        names="ticker",
        title="Portfolio Allocation by Value",
        hole=0.3,
    )
    fig_alloc.update_traces(textposition="inside", textinfo="percent+label")

    # Gain/Loss bar chart
    colors = ["#26a69a" if x >= 0 else "#ef5350" for x in df["gain_loss"]]
    fig_gl = go.Figure(go.Bar(
        x=df["ticker"],
        y=df["gain_loss_pct"],
        marker_color=colors,
        text=[f"{v:+.1f}%" for v in df["gain_loss_pct"]],
        textposition="outside",
    ))
    fig_gl.update_layout(
        title="Gain/Loss % by Position",
        yaxis_title="Gain/Loss %",
        showlegend=False,
    )

    col1, col2 = st.columns(2)
    col1.plotly_chart(fig_alloc, use_container_width=True, key="portfolio_alloc_chart")
    col2.plotly_chart(fig_gl, use_container_width=True, key="portfolio_gl_chart")

    # Sector breakdown
    sector_df = df[df["sector"].notna()].copy()
    if not sector_df.empty:
        sector_values = sector_df.groupby("sector")["position_value"].sum().reset_index()
        fig_sector = px.bar(
            sector_values,
            x="sector",
            y="position_value",
            title="Portfolio Value by Sector",
            labels={"position_value": "Value ($)", "sector": "Sector"},
            color="sector",
        )
        st.plotly_chart(fig_sector, use_container_width=True, key="portfolio_sector_chart")

    # Holdings detail table
    display_df = df[["ticker", "shares", "avg_cost", "current_price", "position_value", "gain_loss", "gain_loss_pct", "pe_ratio", "beta", "sector"]].copy()
    display_df.columns = ["Ticker", "Shares", "Avg Cost", "Current Price", "Value", "Gain/Loss ($)", "Gain/Loss %", "P/E", "Beta", "Sector"]
    for col in ["Avg Cost", "Current Price", "Value", "Gain/Loss ($)"]:
        display_df[col] = display_df[col].apply(lambda x: f"${x:,.2f}" if x is not None else "—")
    display_df["Gain/Loss %"] = display_df["Gain/Loss %"].apply(lambda x: f"{x:+.2f}%")
    st.dataframe(display_df, use_container_width=True)


def _render_ai_analysis() -> None:
    st.subheader("AI Portfolio Analysis")
    requested: Optional[list[dict]] = st.session_state.pop("portfolio_ai_requested", None)
    if requested:
        _run_ai_analysis(requested)

    analysis = st.session_state.get(_AI)
    if analysis and analysis["status"] == "running" and time.time() - analysis["started"] > _AI_TIMEOUT_S:
        analysis = st.session_state[_AI] = {**analysis, "status": "failed"}

    if not analysis:
        st.caption("Press **Get AI Analysis** above for Finnie's read on your holdings.")
    elif analysis["status"] == "running":
        _wait_for_analysis()
    elif analysis["status"] == "failed":
        st.warning("The analysis didn't finish. Please try again.")
    else:
        if analysis["holdings"] != st.session_state.get("portfolio_holdings"):
            st.caption("Your holdings have changed since this analysis. Press **Get AI Analysis** to update it.")
        st.markdown(render_safe(analysis["text"]))
        st.caption("Analysis by: Portfolio Analysis Agent")


def _run_ai_analysis(holdings: list[dict]) -> None:
    """Run one analysis, unless one is already running for this browser session.

    Streamlit starts a new script run on each tap while the last one is still
    working, so without this guard every tap paid for another analysis.
    """
    current = st.session_state.get(_AI)
    if current and current["status"] == "running" and time.time() - current["started"] < _AI_TIMEOUT_S:
        return
    st.session_state[_AI] = {"status": "running", "started": time.time(), "holdings": holdings}
    holdings_text = "\n".join(f"{h['ticker']}: {h['shares']} shares @ ${h['avg_cost']}" for h in holdings)
    prompt = f"Please analyze my investment portfolio:\n{holdings_text}"
    with st.spinner("Finnie is analysing your portfolio…"):
        try:
            result = run_workflow(
                user_message=prompt,
                user_profile=st.session_state.get("user_profile"),
                user_id=current_user_id(),
            )
            # Stored before any further st call: if a newer run took over this
            # session, this one stops at its next st call, and the newer run's
            # poller shows what was saved here.
            st.session_state[_AI] = {"status": "done", "holdings": holdings, "text": result["final_response"]}
        except Exception as exc:  # noqa: BLE001
            logger.error("portfolio_analysis_failed", error=str(exc), error_type=type(exc).__name__)
            st.session_state[_AI] = {"status": "failed", "holdings": holdings}


@st.fragment(run_every=2)
def _wait_for_analysis() -> None:
    """A run started by an earlier tap is still working: show it when it lands."""
    analysis = st.session_state.get(_AI) or {}
    if analysis.get("status") != "running" or time.time() - analysis.get("started", 0) > _AI_TIMEOUT_S:
        st.rerun()  # the whole page: the result is drawn outside this fragment
    st.info("Finnie is still analysing your portfolio…", icon=":material/hourglass_top:")

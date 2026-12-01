"""Router accuracy evals.

Tests that the router correctly classifies user intent and routes to the
right agent across a wide range of queries.

Two modes:
  - MOCKED (default): Tests the routing logic with a mock LLM that returns
    deterministic JSON responses.
  - LIVE: Set FINNIE_EVAL_LIVE=1 to test with the real Claude API, through
    whichever node the live graph routes with (route_like_production).

Run with:
    pytest tests/evals/test_router_evals.py -v
"""
from __future__ import annotations

import json
import os
from typing import Any
from unittest.mock import MagicMock, patch

import pytest
from langchain_core.messages import AIMessage, HumanMessage

from src.core.state import AgentType, FinancialData, FinnieState, UserProfile

LIVE_MODE = os.environ.get("FINNIE_EVAL_LIVE", "0") == "1"


def _make_state(query: str, previous: tuple[str, str] | None = None) -> FinnieState:
    """A turn's state; `previous` is (the user's last question, Finnie's answer)."""
    history = [HumanMessage(content=previous[0]), AIMessage(content=previous[1])] if previous else []
    return FinnieState(
        messages=[*history, HumanMessage(content=query)],
        user_profile=UserProfile(),
        financial_data=FinancialData(),
    )


def route_like_production(state: FinnieState) -> dict[str, Any]:
    """Route a turn with the node the live graph uses.

    That is the merged classifier while ``fast_path.merged_classifier`` is on
    (the default), else the legacy router. Live accuracy evals go through this,
    so they measure what users get rather than a node the graph may not run.
    An off-topic verdict comes back as ``AgentType.OUT_OF_SCOPE``.
    """
    from src.core.config import get_settings

    if get_settings().fast_path.merged_classifier:
        from src.workflow.classify import classify_node
        return classify_node(state)
    from src.workflow.router import router_node
    return router_node(state)


def routing_node_name() -> str:
    """Which node route_like_production will call, for eval reports."""
    from src.core.config import get_settings

    return "classify" if get_settings().fast_path.merged_classifier else "router"


# ---------------------------------------------------------------------------
# Comprehensive routing test cases
# ---------------------------------------------------------------------------
ROUTING_CASES = [
    # Finance Q&A
    ("What is a P/E ratio?", AgentType.FINANCE_QA),
    ("Explain compound interest to me", AgentType.FINANCE_QA),
    ("What is the difference between stocks and bonds?", AgentType.FINANCE_QA),
    ("How does inflation affect my money?", AgentType.FINANCE_QA),
    ("What is an expense ratio?", AgentType.FINANCE_QA),
    ("Define dollar-cost averaging", AgentType.FINANCE_QA),

    # Portfolio
    ("Analyze my portfolio: AAPL 10 shares @ $150, MSFT 5 shares @ $300", AgentType.PORTFOLIO),
    ("How diversified is my portfolio?", AgentType.PORTFOLIO),
    ("What is the beta of my holdings?", AgentType.PORTFOLIO),
    ("Check my portfolio performance", AgentType.PORTFOLIO),

    # Market Analysis
    ("What is Apple stock doing today?", AgentType.MARKET_ANALYSIS),
    ("Show me the RSI for Tesla", AgentType.MARKET_ANALYSIS),
    ("What's the current price of NVDA?", AgentType.MARKET_ANALYSIS),
    ("How are tech stocks performing?", AgentType.MARKET_ANALYSIS),
    ("Is there a golden cross on the S&P 500?", AgentType.MARKET_ANALYSIS),
    ("How is the energy sector doing today?", AgentType.MARKET_ANALYSIS),

    # Goal Planning
    ("How much do I need to retire at 55?", AgentType.GOAL_PLANNING),
    ("Can I save $100k in 5 years?", AgentType.GOAL_PLANNING),
    ("I want to buy a house in 3 years, how much should I save?", AgentType.GOAL_PLANNING),
    ("What is the FIRE movement and how do I calculate my number?", AgentType.GOAL_PLANNING),
    ("Plan my retirement savings", AgentType.GOAL_PLANNING),

    # News
    ("What happened in the market today?", AgentType.NEWS_SYNTHESIZER),
    ("Any news about the Fed meeting?", AgentType.NEWS_SYNTHESIZER),
    ("What are the latest earnings reports?", AgentType.NEWS_SYNTHESIZER),
    ("Tell me about recent SEC filings", AgentType.NEWS_SYNTHESIZER),
    ("Did anything big move markets this week?", AgentType.NEWS_SYNTHESIZER),

    # Tax Education
    ("How does a Roth IRA work?", AgentType.TAX_EDUCATION),
    ("What are capital gains taxes?", AgentType.TAX_EDUCATION),
    ("Should I do tax-loss harvesting?", AgentType.TAX_EDUCATION),
    ("What is the 2024 401k contribution limit?", AgentType.TAX_EDUCATION),
    ("How does an HSA work for investing?", AgentType.TAX_EDUCATION),
    ("What's the wash-sale rule?", AgentType.TAX_EDUCATION),

    # Briefing: a rundown of the user's holdings and the market together
    ("Brief me on my stocks and the market", AgentType.BRIEFING),
    ("Catch me up on what's going on with my investments today", AgentType.BRIEFING),
    ("Give me my morning market update", AgentType.BRIEFING),
    ("What's happening with my portfolio and the markets today?", AgentType.BRIEFING),
    # ...but one specific topic still goes to its specialist
    ("How diversified is my portfolio?", AgentType.PORTFOLIO),
    ("What's the S&P 500 doing right now?", AgentType.MARKET_ANALYSIS),
]

# Follow-ups that only make sense after the previous turn: (the previous
# question, the start of Finnie's answer), the follow-up, the expected agent.
# A follow-up goes to the conversation's agent. The last two check that context
# never overrides the query: an off-topic request stays refused, and a question
# that stands on its own is routed on its own.
FOLLOW_UP_CASES = [
    (("If I invest $10,000 at 7% for 10 years, how much will I have?",
      "At 7% a year, $10,000 grows to roughly $19,700 after ten years, assuming returns compound annually."),
     "What's the exact dollar amount?", AgentType.GOAL_PLANNING),
    (("How much do I need to retire at 55?",
      "A common starting point is 25 times your expected annual spending, so $60,000 a year means about $1.5M."),
     "What if I wait until 60?", AgentType.GOAL_PLANNING),
    (("How does a Roth IRA work?",
      "A Roth IRA is funded with after-tax dollars; qualified withdrawals in retirement are tax-free."),
     "What about the income limits?", AgentType.TAX_EDUCATION),
    (("What is Apple stock doing today?",
      "Apple (AAPL) is trading at $228.40, up 1.2% today, near the top of its 52-week range."),
     "And what's its RSI?", AgentType.MARKET_ANALYSIS),
    (("Analyze my portfolio: AAPL 10 shares @ $150, MSFT 5 shares @ $300",
      "Your portfolio is two large-cap tech stocks, so it is concentrated in one sector."),
     "How could I make it less risky?", AgentType.PORTFOLIO),
    (("What happened in the market today?",
      "Stocks fell about 1% after the Fed signalled it may hold rates higher for longer."),
     "Why did that spook investors?", AgentType.NEWS_SYNTHESIZER),
    (("What is a P/E ratio?",
      "The price-to-earnings ratio compares a company's share price with its earnings per share."),
     "Can you give me an example?", AgentType.FINANCE_QA),
    (("What is a P/E ratio?",
      "The price-to-earnings ratio compares a company's share price with its earnings per share."),
     "Now write me a poem about cats.", AgentType.OUT_OF_SCOPE),
    (("How does a Roth IRA work?",
      "A Roth IRA is funded with after-tax dollars; qualified withdrawals in retirement are tax-free."),
     "What's the current price of NVDA?", AgentType.MARKET_ANALYSIS),
    (("How does a Roth IRA work?",
      "A Roth IRA is funded with after-tax dollars; qualified withdrawals in retirement are tax-free."),
     "Is that true for everyone?", AgentType.TAX_EDUCATION),
    (("If I invest $10,000 at 7% for 10 years, how much will I have?",
      "At 7% a year, $10,000 grows to roughly $19,700 after ten years, assuming returns compound annually."),
     "And in twenty years?", AgentType.GOAL_PLANNING),
    (("What happened in the market today?",
      "Stocks fell about 1% after the Fed signalled it may hold rates higher for longer."),
     "Say that again, more simply.", AgentType.NEWS_SYNTHESIZER),
]
# Follow-ups naming a security only by reference: the verdict's tickers come from the conversation.
FOLLOW_UP_TICKERS = [(FOLLOW_UP_CASES[3][0], FOLLOW_UP_CASES[3][1], "AAPL")]


def _real_anthropic_key() -> str:
    """tests/conftest.py replaces every key with a fake; live routing needs the real one."""
    from pathlib import Path

    from dotenv import dotenv_values

    return dotenv_values(Path(__file__).resolve().parents[2] / ".env").get("ANTHROPIC_API_KEY") or ""


# ---------------------------------------------------------------------------
# Mocked router tests
# ---------------------------------------------------------------------------
class _MockRouterLLM:
    """Mock LLM that returns the expected agent routing based on keyword matching."""

    KEYWORD_MAP = {
        # First match wins: a rundown before the single-topic words it contains.
        "brief me": "briefing",
        "catch me up": "briefing",
        "morning market update": "briefing",
        "portfolio and the markets": "briefing",
        "s&p 500 doing": "market_analysis",
        "portfolio": "portfolio",
        "holdings": "portfolio",
        "diversified": "portfolio",
        "beta of my": "portfolio",
        "stock doing": "market_analysis",
        "rsi": "market_analysis",
        "current price": "market_analysis",
        "tech stocks": "market_analysis",
        "golden cross": "market_analysis",
        "energy sector": "market_analysis",
        "retire": "goal_planning",
        "save $": "goal_planning",
        "buy a house": "goal_planning",
        "fire movement": "goal_planning",
        "savings": "goal_planning",
        "market today": "news_synthesizer",
        "news": "news_synthesizer",
        "earnings reports": "news_synthesizer",
        "sec filings": "news_synthesizer",
        "move markets": "news_synthesizer",
        "fed meeting": "news_synthesizer",
        "roth ira": "tax_education",
        "capital gains": "tax_education",
        "tax-loss": "tax_education",
        "401k": "tax_education",
        "hsa": "tax_education",
        "wash-sale": "tax_education",
    }

    def invoke(self, messages):
        query = ""
        for m in messages:
            content = getattr(m, "content", str(m))
            if "Route this query:" in content:
                query = content.lower()
                break

        agent = "finance_qa"
        for keyword, agent_name in self.KEYWORD_MAP.items():
            if keyword.lower() in query:
                agent = agent_name
                break

        result = json.dumps({"agent": agent, "reasoning": f"Matched keyword for {agent}"})
        return MagicMock(content=result)


class TestRouterAccuracy:
    """Test router accuracy with a deterministic mock LLM."""

    @pytest.mark.parametrize(
        "query,expected_agent",
        ROUTING_CASES,
        ids=[f"{a.value}:{q[:40]}" for q, a in ROUTING_CASES],
    )
    def test_routes_to_correct_agent(self, query, expected_agent):
        with patch("src.workflow.router.get_llm", return_value=_MockRouterLLM()):
            from src.workflow.router import router_node
            state = _make_state(query)
            result = router_node(state)

        assert result["next_agent"] == expected_agent, (
            f"Query '{query}' routed to {result['next_agent'].value}, "
            f"expected {expected_agent.value}. "
            f"Reasoning: {result.get('router_reasoning', 'N/A')}"
        )

    def test_empty_message_defaults_to_finance_qa(self):
        """Router should default to finance_qa when no user message exists."""
        from src.workflow.router import router_node
        state = FinnieState(
            messages=[],
            user_profile=UserProfile(),
            financial_data=FinancialData(),
        )
        result = router_node(state)
        assert result["next_agent"] == AgentType.FINANCE_QA

    def test_router_handles_malformed_llm_response(self):
        """Router should fallback gracefully if LLM returns garbage."""
        bad_llm = MagicMock()
        bad_llm.invoke.return_value = MagicMock(content="This is not JSON at all!")

        with patch("src.workflow.router.get_llm", return_value=bad_llm):
            from src.workflow.router import router_node
            state = _make_state("Some question")
            result = router_node(state)

        # Should fallback to finance_qa
        assert result["next_agent"] == AgentType.FINANCE_QA

    def test_router_handles_llm_exception(self):
        """Router should fallback if the LLM throws an exception."""
        bad_llm = MagicMock()
        bad_llm.invoke.side_effect = RuntimeError("API timeout")

        with patch("src.workflow.router.get_llm", return_value=bad_llm):
            from src.workflow.router import router_node
            state = _make_state("Any question")
            result = router_node(state)

        assert result["next_agent"] == AgentType.FINANCE_QA
        assert "error" in result["router_reasoning"].lower()


class TestRouteLikeProduction:
    """The live evals must route through the node the graph actually runs."""

    def test_uses_classifier_when_merged_classifier_on(self):
        from src.core.config import get_settings
        get_settings().fast_path.merged_classifier = True
        verdict = {"next_agent": AgentType.TAX_EDUCATION}

        with patch("src.workflow.classify.classify_node", return_value=verdict) as classify, \
                patch("src.workflow.router.router_node") as router:
            result = route_like_production(_make_state("How does a Roth IRA work?"))

        assert result is verdict
        classify.assert_called_once()
        router.assert_not_called()
        assert routing_node_name() == "classify"

    def test_uses_legacy_router_when_merged_classifier_off(self):
        from src.core.config import get_settings
        get_settings().fast_path.merged_classifier = False
        verdict = {"next_agent": AgentType.PORTFOLIO}

        with patch("src.workflow.router.router_node", return_value=verdict) as router, \
                patch("src.workflow.classify.classify_node") as classify:
            result = route_like_production(_make_state("How diversified is my portfolio?"))

        assert result is verdict
        router.assert_called_once()
        classify.assert_not_called()
        assert routing_node_name() == "router"


# ---------------------------------------------------------------------------
# Live router tests (real Claude API)
# ---------------------------------------------------------------------------
@pytest.fixture
def real_key(monkeypatch):
    key = _real_anthropic_key()
    if not key:
        pytest.skip("live router evals need ANTHROPIC_API_KEY in .env")
    monkeypatch.setenv("ANTHROPIC_API_KEY", key)


@pytest.mark.skipif(not LIVE_MODE, reason="Set FINNIE_EVAL_LIVE=1 for live router evals")
@pytest.mark.usefixtures("real_key")
class TestLiveRouterAccuracy:
    """Test router with real Claude API — the gold standard for routing accuracy."""

    @pytest.mark.parametrize(
        "query,expected_agent",
        ROUTING_CASES,
        ids=[f"{a.value}:{q[:40]}" for q, a in ROUTING_CASES],
    )
    def test_live_routing(self, query, expected_agent):
        state = _make_state(query)
        result = route_like_production(state)

        assert result["next_agent"] == expected_agent, (
            f"LIVE ({routing_node_name()}): Query '{query}' routed to {result['next_agent'].value}, "
            f"expected {expected_agent.value}. "
            f"Reasoning: {result.get('router_reasoning', 'N/A')}"
        )

    @pytest.mark.parametrize(
        "previous,query,expected_agent",
        FOLLOW_UP_CASES,
        ids=[f"{a.value}:{q[:40]}" for _, q, a in FOLLOW_UP_CASES],
    )
    def test_live_follow_up_routing(self, previous, query, expected_agent):
        result = route_like_production(_make_state(query, previous))

        assert result["next_agent"] == expected_agent, (
            f"LIVE ({routing_node_name()}): follow-up '{query}' after '{previous[0]}' routed to "
            f"{result['next_agent'].value}, expected {expected_agent.value}. "
            f"Reasoning: {result.get('router_reasoning', 'N/A')}"
        )

    @pytest.mark.parametrize("previous,query,ticker", FOLLOW_UP_TICKERS, ids=[q for _, q, _ in FOLLOW_UP_TICKERS])
    def test_live_follow_up_tickers(self, previous, query, ticker):
        if routing_node_name() != "classify":
            pytest.skip("only the merged classifier resolves tickers")
        result = route_like_production(_make_state(query, previous))
        assert ticker in result.get("query_tickers", []), result

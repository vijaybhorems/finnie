"""Run every agent's run() end to end with realistic provider data.

Unit tests elsewhere exercise helpers (ticker extraction, projections); this
file exercises the whole run() body. A refactor that leaves a dangling local
(the phase-1 `headlines` NameError shipped exactly that way) fails here
instead of on the first real news question.

The LLM is a real LangChain chat model (a recording fake), not a MagicMock, so
prompt assembly runs for real and the exact messages sent are inspectable.
"""
from __future__ import annotations

import importlib
import itertools
from contextlib import ExitStack
from typing import Any
from unittest.mock import patch

import pytest
from langchain_core.language_models.fake_chat_models import GenericFakeChatModel
from langchain_core.messages import AIMessage, HumanMessage
from pydantic import Field

from src.core.state import FinancialData, FinnieState, UserProfile


class RecordingChatModel(GenericFakeChatModel):
    """Fake chat model that records every message list it is invoked with."""

    calls: list = Field(default_factory=list)

    def _generate(self, messages, stop=None, run_manager=None, **kwargs):
        self.calls.append(list(messages))
        return super()._generate(messages, stop=stop, run_manager=run_manager, **kwargs)


def _fake_llm() -> RecordingChatModel:
    return RecordingChatModel(messages=itertools.cycle([AIMessage(content="Educational answer.")]))


# Provider payloads shaped like the real clients' return values. Braces in the
# RAG text are deliberate: knowledge-base articles can contain JSON snippets.
_RAG = '[Source 1: Stocks And Bonds (investing_basics/stocks_and_bonds.txt)]\nExample: {"pe": 21.4}'
_PRICE = {"ticker": "SPY", "current_price": 512.3, "previous_close": 509.1}
_SECTORS = {"one_day": {"Technology": 1.2, "Energy": -0.4}}
_HEADLINE = {"title": "Fed holds rates", "source": "Reuters", "description": "Policy unchanged."}


def _patch_finance_qa(stack: ExitStack) -> None:
    retriever = stack.enter_context(patch("src.agents.finance_qa_agent.get_retriever"))
    retriever.return_value.get_context.return_value = _RAG
    fred = stack.enter_context(patch("src.agents.finance_qa_agent.FredClient"))
    fred.return_value.get_macro_snapshot.return_value = {
        "fed_funds_rate": {"value": 4.33, "date": "2026-09-01"},
    }


def _patch_tax(stack: ExitStack) -> None:
    retriever = stack.enter_context(patch("src.agents.tax_education_agent.get_retriever"))
    retriever.return_value.get_context.return_value = _RAG


def _patch_portfolio(stack: ExitStack) -> None:
    yf = stack.enter_context(patch("src.agents.portfolio_agent.YFinanceClient"))
    yf.return_value.get_portfolio_metrics.return_value = {
        "holdings": [{"ticker": "AAPL", "shares": 10, "current_value": 2300.0}],
        "total_value": 2300.0,
        "total_gain_loss": 800.0,
        "total_gain_loss_pct": 53.3,
    }
    av = stack.enter_context(patch("src.agents.portfolio_agent.AlphaVantageClient"))
    av.return_value.get_sector_performance.return_value = _SECTORS


def _patch_market(stack: ExitStack) -> None:
    yf = stack.enter_context(patch("src.agents.market_analysis_agent.YFinanceClient"))
    yf.return_value.get_current_price.return_value = _PRICE
    yf.return_value.get_sector_performance.return_value = _SECTORS
    av = stack.enter_context(patch("src.agents.market_analysis_agent.AlphaVantageClient"))
    av.return_value.get_rsi.return_value = {"rsi": 58.2, "signal": "neutral"}


def _patch_news(stack: ExitStack) -> None:
    news = stack.enter_context(patch("src.agents.news_synthesizer_agent.NewsClient"))
    news.return_value.get_financial_headlines.return_value = [_HEADLINE]
    news.return_value.get_sec_filings.return_value = [{"title": "8-K: AAPL results"}]
    news.return_value.get_ticker_news.return_value = [_HEADLINE]
    stack.enter_context(patch("src.agents.news_synthesizer_agent.YFinanceClient"))


def _patch_briefing(stack: ExitStack) -> None:
    yf = stack.enter_context(patch("src.agents.briefing_agent.YFinanceClient"))
    yf.return_value.get_current_prices.return_value = {
        "SPY": {**_PRICE, "change_pct": 0.6}, "AAPL": {"ticker": "AAPL", "current_price": 230.0, "change_pct": -2.1}}
    news = stack.enter_context(patch("src.agents.briefing_agent.NewsClient"))
    news.return_value.get_financial_headlines.return_value = [_HEADLINE]
    news.return_value.get_ticker_news.return_value = [{"title": "Apple slips on supplier report", "source": "AP"}]
    fred = stack.enter_context(patch("src.agents.briefing_agent.FredClient"))
    fred.return_value.get_macro_snapshot.return_value = {"fed_funds_rate": {"value": 4.33, "date": "2026-11-01"}}


def _patch_goal(stack: ExitStack) -> None:
    fred = stack.enter_context(patch("src.agents.goal_planning_agent.FredClient"))
    fred.return_value.get_interest_rate_environment.return_value = {"fed_funds_rate": 4.33}


_AGENTS = [
    ("finance_qa", "src.agents.finance_qa_agent", "FinanceQAAgent", _patch_finance_qa,
     "What is a P/E ratio?"),
    ("tax_education", "src.agents.tax_education_agent", "TaxEducationAgent", _patch_tax,
     "How does a Roth IRA work?"),
    ("portfolio", "src.agents.portfolio_agent", "PortfolioAgent", _patch_portfolio,
     "Analyze my portfolio: AAPL 10 shares @ $150"),
    ("market_analysis", "src.agents.market_analysis_agent", "MarketAnalysisAgent", _patch_market,
     "What is AAPL doing today?"),
    ("news_synthesizer", "src.agents.news_synthesizer_agent", "NewsSynthesizerAgent", _patch_news,
     "What happened in the market today?"),
    ("goal_planning", "src.agents.goal_planning_agent", "GoalPlanningAgent", _patch_goal,
     "How much do I need to retire at 55?"),
    ("briefing", "src.agents.briefing_agent", "BriefingAgent", _patch_briefing,
     "Brief me on my stocks and the market"),
]
_IDS = [a[0] for a in _AGENTS]


def _state(query: str) -> FinnieState:
    return FinnieState(
        messages=[HumanMessage(content=query)],
        user_profile=UserProfile(portfolio=[{"ticker": "AAPL", "shares": 10, "avg_cost": 150.0}]),
        financial_data=FinancialData(),
    )


def run_agent(module: str, cls: str, patcher, query: str) -> tuple[dict[str, Any], RecordingChatModel]:
    """Construct the agent with patched providers and a recording LLM, run one turn."""
    llm = _fake_llm()
    with ExitStack() as stack:
        stack.enter_context(patch("src.agents.base_agent.get_llm", return_value=llm))
        patcher(stack)
        agent_cls = getattr(importlib.import_module(module), cls)
        result = agent_cls().run(_state(query))
    return result, llm


@pytest.mark.parametrize("name,module,cls,patcher,query", _AGENTS, ids=_IDS)
class TestEveryAgentRuns:
    def test_run_completes_with_disclaimer(self, name, module, cls, patcher, query):
        result, _ = run_agent(module, cls, patcher, query)

        assert result["final_response"].startswith("Educational answer.")
        assert "Disclaimer" in result["final_response"]
        assert result["messages"][0].content == result["final_response"]

    def test_llm_receives_system_prompt_and_question(self, name, module, cls, patcher, query):
        _, llm = run_agent(module, cls, patcher, query)

        assert len(llm.calls) == 1
        sent = llm.calls[0]
        assert sent[0].type == "system"
        assert sent[-1].type == "human" and sent[-1].content == query


class TestMarketTickersFromClassifier:
    """'How is Apple doing?' names no symbol; the classifier's AAPL must be fetched."""

    def _run(self, query: str, tickers: list[str]):
        from src.agents.market_analysis_agent import MarketAnalysisAgent

        state = _state(query)
        state.query_tickers = tickers
        with ExitStack() as stack:
            stack.enter_context(patch("src.agents.base_agent.get_llm", return_value=_fake_llm()))
            yf = stack.enter_context(patch("src.agents.market_analysis_agent.YFinanceClient"))
            yf.return_value.get_current_price.return_value = _PRICE
            yf.return_value.get_sector_performance.return_value = _SECTORS
            av = stack.enter_context(patch("src.agents.market_analysis_agent.AlphaVantageClient"))
            av.return_value.get_rsi.return_value = {"rsi": 58.2, "signal": "neutral"}
            MarketAnalysisAgent().run(state)
        prices = {c.args[0] for c in yf.return_value.get_current_price.call_args_list}
        rsi = {c.args[0] for c in av.return_value.get_rsi.call_args_list}
        return prices, rsi

    def test_company_name_ticker_is_fetched(self):
        prices, rsi = self._run("How is Apple stock doing today?", ["AAPL"])
        assert "AAPL" in prices and "AAPL" in rsi

    def test_without_classifier_tickers_a_name_fetches_nothing_extra(self):
        prices, rsi = self._run("How is Apple stock doing today?", [])
        assert "AAPL" not in prices and not rsi

    def test_every_named_stock_is_priced_and_rsi_stays_capped(self):
        """Five companies in one question: the 4th and 5th were once dropped, then called "not indexed"."""
        tickers = ["GOOGL", "AAPL", "AMZN", "NFLX", "NVDA"]
        prices, rsi = self._run("Prices for Google, Apple, Amazon, Netflix and Nvidia?", tickers)
        assert set(tickers) <= prices
        assert rsi == {"GOOGL", "AAPL", "AMZN"}

    def test_tickers_past_the_cap_are_named_for_the_model(self):
        from src.agents.market_analysis_agent import MarketAnalysisAgent

        tickers = [f"T{c}" for c in "ABCDEFGHIJ"]  # ten
        llm = _fake_llm()
        state = _state("Prices please")
        state.query_tickers = tickers
        with ExitStack() as stack:
            stack.enter_context(patch("src.agents.base_agent.get_llm", return_value=llm))
            yf = stack.enter_context(patch("src.agents.market_analysis_agent.YFinanceClient"))
            yf.return_value.get_current_price.return_value = _PRICE
            yf.return_value.get_sector_performance.return_value = _SECTORS
            stack.enter_context(patch("src.agents.market_analysis_agent.AlphaVantageClient"))
            MarketAnalysisAgent().run(state)
        system = llm.calls[0][0]
        context = "\n".join(b["text"] if isinstance(b, dict) else str(b) for b in system.content)
        assert "Not fetched this time (at most 8 tickers per question): TI, TJ." in context


NO_SCENARIO = object()


class TestGoalScenarios:
    """A "what if" reaches the model as the planning engine's figures, and the page as a chart."""

    PLAN = {"type": "life_timeline", "start_age": 40, "horizon": 25, "current_savings": 100_000,
            "monthly_contribution": 2_000, "risk_tolerance": "moderate", "events": []}

    def _run(self, query: str, reply=None, goals=None):
        from src.planning.scenario import EventSpec, ScenarioRequest

        if reply is None:
            reply = ScenarioRequest(is_what_if=True, events=[EventSpec(kind="child_birth", year=2028)])
        elif reply is NO_SCENARIO:
            reply = None  # what extract_scenario returns for "not a scenario" or a failed call
        llm = _fake_llm()
        calls: list = []

        def extract(question, plan, today, previous_question="", model=None):
            calls.append((question, plan, previous_question))
            return reply

        state = FinnieState(messages=[HumanMessage(content=query)],
                            user_profile=UserProfile(goals=goals if goals is not None else [self.PLAN]))
        with ExitStack() as stack:
            stack.enter_context(patch("src.agents.base_agent.get_llm", return_value=llm))
            stack.enter_context(patch("src.agents.goal_planning_agent.extract_scenario", side_effect=extract))
            _patch_goal(stack)
            from src.agents.goal_planning_agent import GoalPlanningAgent

            result = GoalPlanningAgent().run(state)
        context = llm.calls[0][0].content[-1]["text"]
        return result, context, calls

    def test_a_what_if_sends_the_engines_figures_and_returns_the_chart(self):
        result, context, calls = self._run("What if we have a kid in 2028?")
        assert calls[0][1]["start_age"] == 40 and "type" not in calls[0][1]  # the saved plan, as stored
        assert "SCENARIO RESULT" in context and "Child in 2028 (age 42)" in context
        scenario = result["scenario"]
        assert f"${scenario['scenario']['ending_net_worth']:,.0f}" in context
        assert result["messages"][0].additional_kwargs == {"scenario": scenario["chart"]}

    def test_a_plain_goal_question_makes_no_extraction_call(self):
        result, context, calls = self._run("How much do I need to retire at 55?")
        assert calls == [] and result["scenario"] is None
        assert "SCENARIO RESULT" not in context
        assert result["messages"][0].additional_kwargs == {}

    def test_no_scenario_from_the_model_answers_as_before(self):
        result, context, calls = self._run("What if markets crash?", reply=NO_SCENARIO)
        assert len(calls) == 1  # asked, and extract_scenario found nothing to project
        assert result["scenario"] is None and "SCENARIO RESULT" not in context

    def test_an_impossible_event_is_dropped_not_fatal(self):
        from src.planning.scenario import EventSpec, ScenarioRequest

        bad = ScenarioRequest(is_what_if=True, events=[EventSpec(kind="inheritance", year=2027, amount=-1)])
        result, context, _ = self._run("What if I inherit nothing?", reply=bad)
        assert result["scenario"] is None and result["final_response"].startswith("Educational answer.")

    def test_without_a_saved_plan_the_example_is_flagged(self):
        result, context, _ = self._run("What if we have a kid in 2028?", goals=[])
        assert result["scenario"]["example_baseline"] is True and "EXAMPLE plan" in context


class TestBriefing:
    """The briefing pulls the market, the user's largest holdings, headlines and macro into one context."""

    def _run(self, portfolio, prices=None, ticker_news=None, macro=None, fail=()):
        llm = _fake_llm()
        with ExitStack() as stack:
            stack.enter_context(patch("src.agents.base_agent.get_llm", return_value=llm))
            _patch_briefing(stack)
            from src.agents import briefing_agent

            agent = briefing_agent.BriefingAgent()
            if prices is not None:
                agent._yf.get_current_prices.return_value = prices
            if ticker_news is not None:
                agent._news.get_ticker_news.side_effect = ticker_news
            for name in fail:
                getattr(agent, name[0]).configure_mock(**{f"{name[1]}.side_effect": RuntimeError("down")})
            state = FinnieState(messages=[HumanMessage(content="brief me")],
                                user_profile=UserProfile(portfolio=portfolio))
            result = agent.run(state)
        return result, llm.calls[0][0].content[-1]["text"], agent

    def test_holdings_market_headlines_and_macro_reach_the_model(self):
        result, context, agent = self._run([{"ticker": "aapl", "shares": 10, "avg_cost": 150}])
        assert '"SPY"' in context and '"change_pct": 0.6' in context
        assert '"AAPL"' in context and "-2.1" in context and "Apple slips on supplier report" in context
        assert "Fed holds rates" in context and "fed_funds_rate" in context
        agent._yf.get_current_prices.assert_called_once_with(["SPY", "QQQ", "IWM", "DIA", "AAPL"])
        assert result["financial_data"].tickers == ["SPY", "AAPL"]
        assert "Disclaimer" in result["final_response"]

    def test_only_the_largest_holdings_are_covered(self):
        from src.agents.briefing_agent import MAX_HOLDINGS, largest_holdings

        portfolio = [{"ticker": f"T{i}", "shares": 1, "avg_cost": i} for i in range(8)]
        portfolio.append({"ticker": "T7", "shares": 1, "avg_cost": 1})  # a second lot: counted once
        assert largest_holdings(portfolio) == ["T7", "T6", "T5", "T4", "T3"][:MAX_HOLDINGS]
        assert largest_holdings([{"ticker": " ", "shares": 1, "avg_cost": 1}, {"ticker": "X", "shares": "?"}]) == ["X"]
        _, context, _ = self._run(portfolio, prices={})
        assert "3 smaller not covered" in context

    def test_no_holdings_is_a_market_briefing(self):
        _, context, agent = self._run([])
        assert "none saved" in context and "Portfolio tab" in context
        agent._news.get_ticker_news.assert_not_called()

    def test_a_failing_feed_is_left_out_not_fatal(self):
        result, context, _ = self._run([{"ticker": "AAPL", "shares": 1, "avg_cost": 1}],
                                       fail=[("_news", "get_financial_headlines"), ("_fred", "get_macro_snapshot")])
        assert "TODAY'S HEADLINES: unavailable" in context and "MACRO READINGS (FRED, latest): unavailable" in context
        assert '"AAPL"' in context and result["final_response"].startswith("Educational answer.")

    def test_a_price_error_is_not_reported_as_a_move(self):
        _, context, _ = self._run([{"ticker": "AAPL", "shares": 1, "avg_cost": 1}],
                                  prices={"SPY": {"error": "circuit_open"}}, ticker_news=lambda t, page_size: [])
        assert "MARKET SNAPSHOT (index ETFs, today's % move): unavailable" in context
        assert "circuit_open" not in context

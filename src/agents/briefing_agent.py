"""Briefing Agent: a personal rundown of the user's holdings and the market.

"Brief me" / "catch me up": one turn that pulls together what the specialists
fetch separately. The market snapshot (index ETFs), the user's largest
holdings with today's move and their news, the day's headlines, and the macro
readings, all fetched at once through gather(). Any feed that fails is left
out of the context, never the whole answer.

Holdings come from the user's saved Portfolio tab (hydrate puts them in
user_profile.portfolio). The largest few by cost basis are covered, ranked
without a network call. With none saved, the briefing covers the market alone
and the prompt suggests adding holdings.

Never written to the shared FAQ cache: it's about this user's holdings, and
only finance_qa / tax_education answers are cached anyway.
"""
from __future__ import annotations

import json
from typing import Any

from langchain_core.messages import AIMessage

from src.agents.base_agent import BaseAgent
from src.agents.market_analysis_agent import MarketAnalysisAgent
from src.core.state import FinnieState
from src.data.fred_client import FredClient
from src.data.news_client import NewsClient
from src.data.yfinance_client import YFinanceClient
from src.utils.parallel import gather

MAX_HOLDINGS = 5  # covered by name; the rest are only counted
NEWS_PER_HOLDING = 2
HEADLINES = 5


def largest_holdings(portfolio: list[dict[str, Any]], limit: int = MAX_HOLDINGS) -> list[str]:
    """Tickers of the largest holdings by cost basis (shares x avg cost), de-duplicated."""
    def basis(h: dict[str, Any]) -> float:
        try:
            return float(h.get("shares") or 0) * float(h.get("avg_cost") or 0)
        except (TypeError, ValueError):
            return 0.0

    ranked = sorted((h for h in portfolio if str(h.get("ticker") or "").strip()), key=basis, reverse=True)
    return list(dict.fromkeys(str(h["ticker"]).strip().upper() for h in ranked))[:limit]


def _move(price: Any) -> dict[str, Any] | None:
    """Today's move from a get_current_price() result; None when it has no figures."""
    if not isinstance(price, dict) or price.get("error") or price.get("change_pct") is None:
        return None
    return {"price": price.get("current_price"), "change_pct": price["change_pct"]}


class BriefingAgent(BaseAgent):
    """Agent that gives a short personal briefing: the market, the user's holdings, news and macro."""

    name = "Briefing Agent"
    description = (
        "I give you a short personal briefing: how the market is doing, how your largest "
        "holdings moved and why, the day's headlines, and the economic readings worth knowing."
    )
    prompt_name = "briefing"

    def __init__(self) -> None:
        super().__init__()
        self._yf = YFinanceClient()
        self._news = NewsClient()
        self._fred = FredClient()

    def run(self, state: FinnieState) -> dict[str, Any]:
        self._logger.info("briefing_agent_running")
        portfolio = state.user_profile.portfolio or []
        tickers = largest_holdings(portfolio)
        indexes = MarketAnalysisAgent.INDEX_TICKERS

        tasks: dict[str, Any] = {
            "prices": lambda: self._yf.get_current_prices([*indexes, *tickers]),
            "headlines": lambda: self._news.get_financial_headlines(page_size=HEADLINES),
            "macro": self._fred.get_macro_snapshot,
        }
        for ticker in tickers:
            tasks[f"news:{ticker}"] = lambda t=ticker: self._news.get_ticker_news(t, page_size=NEWS_PER_HOLDING)
        fetched = gather(tasks)

        prices = fetched.get("prices") or {}
        market = {t: m for t in indexes if (m := _move(prices.get(t)))}
        holdings = {}
        for ticker in tickers:
            move = _move(prices.get(ticker))
            news = [n.get("title") for n in fetched.get(f"news:{ticker}") or [] if n.get("title")]
            if move or news:
                holdings[ticker] = {**(move or {}), "news": news}
        headlines = fetched.get("headlines") or []
        macro = {k: v for k, v in (fetched.get("macro") or {}).items() if isinstance(v, dict) and "error" not in v}

        context = f"""
{self._get_user_context_str(state)}

{self._section("MARKET SNAPSHOT (index ETFs, today's % move)", market)}

{self._holdings_section(portfolio, tickers, holdings)}

{self._section("TODAY'S HEADLINES", [h.get("title") for h in headlines if h.get("title")])}

{self._section("MACRO READINGS (FRED, latest)", macro)}
"""
        response_text = self._invoke_llm(state, context)
        response_text = self._add_disclaimer(response_text)

        financial_data = state.financial_data.model_copy()
        financial_data.tickers = [*market, *holdings]
        financial_data.price_data = {t: prices[t] for t in [*market, *holdings] if t in prices}
        financial_data.news_headlines = [h["title"] for h in headlines if h.get("title")]
        financial_data.sources = sorted({h["source"] for h in headlines if h.get("source")})
        return {
            "messages": [AIMessage(content=response_text, name=self.name)],
            "final_response": response_text,
            "financial_data": financial_data,
        }

    @staticmethod
    def _section(title: str, data: Any) -> str:
        if not data:
            return f"{title}: unavailable right now; leave this out of the briefing."
        return f"{title}:\n{json.dumps(data, indent=2, default=str)}"

    def _holdings_section(self, portfolio: list[dict[str, Any]], tickers: list[str],
                          holdings: dict[str, Any]) -> str:
        if not portfolio:
            return ("USER'S HOLDINGS: none saved. Cover the market only, and mention once that they can add "
                    "holdings on the Portfolio tab for a personal briefing.")
        others = len({str(h.get('ticker') or '').upper() for h in portfolio} - set(tickers))
        note = f" (their {len(tickers)} largest by cost; {others} smaller not covered)" if others else ""
        return self._section(f"USER'S HOLDINGS{note}: today's move and recent news", holdings)

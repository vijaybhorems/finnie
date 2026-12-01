"""Goal Planning Agent — financial goal setting with risk-adjusted projections."""
from __future__ import annotations

import json
from datetime import date
from typing import Any, Optional

from langchain_core.messages import AIMessage

from src.agents.base_agent import BaseAgent
from src.core.config import get_settings
from src.core.llm import message_text
from src.core.state import FinnieState
from src.data.fred_client import FredClient
from src.planning.scenario import RETURNS, extract_scenario, format_scenario, looks_like_what_if, run_scenario
from src.workflow.classify import previous_turn


def _project_savings(
    monthly_contribution: float,
    current_savings: float,
    annual_return: float,
    years: int,
) -> float:
    """Future value of regular contributions + lump sum."""
    r = annual_return / 12
    n = years * 12
    fv_contributions = monthly_contribution * ((1 + r) ** n - 1) / r if r > 0 else monthly_contribution * n
    fv_lump = current_savings * (1 + r) ** n
    return round(fv_lump + fv_contributions, 2)


def _years_to_goal(
    target: float,
    monthly_contribution: float,
    current_savings: float,
    annual_return: float,
) -> float:
    """Estimate years needed to reach a savings target."""
    import math
    r = annual_return / 12
    if r <= 0:
        if monthly_contribution <= 0:
            return float("inf")
        return (target - current_savings) / monthly_contribution / 12

    # Newton's method approximation
    for years in range(1, 100):
        projected = _project_savings(monthly_contribution, current_savings, annual_return, years)
        if projected >= target:
            return years
    return float("inf")


# conservative: 60/40 portfolio; moderate: classic balanced; aggressive: stock-heavy.
# One table for the agent, the Goals tab and "what if" scenarios.
_RETURN_ASSUMPTIONS = RETURNS


def _saved_plan(profile) -> Optional[dict[str, Any]]:
    """The Goals tab's saved life-event plan (hydrate puts it in profile.goals), or None."""
    plan = next((g for g in profile.goals if g.get("type") == "life_timeline"), None)
    return {k: v for k, v in plan.items() if k != "type"} if plan else None


class GoalPlanningAgent(BaseAgent):
    """Agent that helps users set and plan financial goals with projections based on their profile."""

    name = "Goal Planning Agent"
    description = (
        "I help you set and plan financial goals — retirement, home purchase, education, "
        "or financial independence. I provide projections based on your risk tolerance, "
        "time horizon, and current economic conditions."
    )
    prompt_name = "goal_planning"

    def __init__(self) -> None:
        super().__init__()
        self._fred = FredClient()

    def run(self, state: FinnieState) -> dict[str, Any]:
        self._logger.info("goal_planning_agent_running")

        rate_env = self._fred.get_interest_rate_environment()
        rate_env_str = json.dumps(rate_env, indent=2, default=str)

        profile = state.user_profile
        # An unset risk tolerance projects at the moderate rate, labelled as an
        # assumption so the model doesn't call the user a moderate investor.
        risk = profile.risk_tolerance or "moderate"
        risk_label = (
            f"{risk.upper()} INVESTOR" if profile.risk_tolerance
            else "A MODERATE INVESTOR (assumed: the user hasn't set a risk tolerance)"
        )
        annual_return = _RETURN_ASSUMPTIONS.get(risk, 0.07)

        # Build projection examples
        projections = self._build_projection_examples(annual_return, risk)
        # "What if we have a kid in 2028?": the planning engine's figures, not the model's.
        scenario = self._scenario(state)

        context = f"""
{self._get_user_context_str(state)}

{self._saved_plan_str(profile)}

{format_scenario(scenario) if scenario else ""}

CURRENT ECONOMIC ENVIRONMENT (from FRED):
{rate_env_str}

RETURN ASSUMPTIONS FOR {risk_label}:
- Expected annual return: {annual_return*100:.1f}%
- Note: These are historical averages; actual returns will vary

PROJECTION EXAMPLES FOR PLANNING PURPOSES:
{projections}
"""

        response_text = self._invoke_llm(state, context)
        response_text = self._add_disclaimer(response_text)

        # The chart travels with the saved answer, so a redrawn chat still shows it.
        extra = {"scenario": scenario["chart"]} if scenario else {}
        return {
            "messages": [AIMessage(content=response_text, name=self.name, additional_kwargs=extra)],
            "final_response": response_text,
            "scenario": scenario,
        }

    def _scenario(self, state: FinnieState) -> Optional[dict[str, Any]]:
        """The question's "what if" projected on the saved plan, or None."""
        question = self._latest_question(state)
        if not looks_like_what_if(question):
            return None
        settings = get_settings()
        plan = _saved_plan(state.user_profile)
        today = date.today()
        previous, _ = previous_turn(state.messages)
        request = extract_scenario(question, plan, today, previous_question=previous,
                                   model=settings.llm.classifier_model)
        if request is None:
            return None
        try:
            result = run_scenario(plan, request, today, max_horizon=settings.planning.max_horizon_years,
                                  max_events=settings.planning.max_events,
                                  inflation=settings.planning.default_inflation)
        except Exception as exc:  # noqa: BLE001 — an impossible event (say, a negative price): answer without it
            self._logger.warning("scenario_failed", error_type=type(exc).__name__)
            return None
        self._logger.info("scenario_projected", events=len(result["events"]),
                          example_baseline=result["example_baseline"], assumed=len(result["assumed"]))
        return result

    @staticmethod
    def _latest_question(state: FinnieState) -> str:
        humans = [m for m in state.messages if getattr(m, "type", None) == "human"]
        return message_text(humans[-1]) if humans else ""

    def _saved_plan_str(self, profile) -> str:
        """The life-event plan the user saved on the Goals tab, if any."""
        plan = _saved_plan(profile)
        if not plan:
            return "USER'S SAVED LIFE-EVENT PLAN: none saved on the Goals tab."
        return (
            "USER'S SAVED LIFE-EVENT PLAN (from the Goals tab; reference it when relevant):\n"
            + json.dumps(plan, indent=2, sort_keys=True, default=str)
        )

    def _build_projection_examples(self, annual_return: float, risk_level: str) -> str:
        scenarios = [
            (500, 0, 10),
            (500, 0, 20),
            (500, 0, 30),
            (1000, 10000, 20),
            (1500, 50000, 10),
        ]
        lines = [f"Monthly Contrib | Start Savings | Years | Projected Value ({risk_level}, {annual_return*100:.1f}%/yr)"]
        lines.append("-" * 80)
        for contrib, start, years in scenarios:
            fv = _project_savings(contrib, start, annual_return, years)
            lines.append(f"${contrib:,}/mo    | ${start:,}         | {years}y   | ${fv:,.0f}")
        return "\n".join(lines)

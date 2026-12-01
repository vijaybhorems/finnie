""""What if" questions, answered with the planning engine instead of model arithmetic.

"What if we have a kid in 2028?" in chat or on a call: the goal agent asks a
model to turn the question into a `ScenarioRequest` (which life events, which
changes to the plan), then `run_scenario()` projects the user's saved Goals
plan with and without them through `project_timeline()`, unchanged. The model
that writes the answer is handed the exact figures and told not to redo them.

Only the extraction uses a model. Everything else here is pure and
deterministic, so the figures in an answer are the ones the Goals tab would
show for the same plan and events.

- A value the user didn't give comes from `life_events.EVENT_DEFAULTS` (the
  Goals tab's defaults) and is listed in `assumed`, so the answer can say so.
- With no saved plan, the baseline is the Goals tab's example plan, flagged
  `example_baseline`: the answer must not present it as the user's own.
"""
from __future__ import annotations

import re
from datetime import date
from typing import Any, Literal, Optional

from pydantic import BaseModel, Field

from src.planning.life_events import EVENT_DEFAULTS, EVENT_LABELS, build_event
from src.planning.projection_engine import ProjectionInputs, project_timeline, summarize
from src.utils.logger import get_logger

logger = get_logger(__name__)

# The Goals tab's starting values (views/goals.py), used when no plan is saved.
EXAMPLE_PLAN: dict[str, Any] = {
    "start_age": 30, "horizon": 30, "current_savings": 25_000, "monthly_contribution": 1_000,
    "risk_tolerance": "moderate", "events": [],
}
# Expected annual return by risk tolerance (goal_planning_agent._RETURN_ASSUMPTIONS is this table).
RETURNS = {"conservative": 0.05, "moderate": 0.07, "aggressive": 0.09}

_WHAT_IF = re.compile(
    r"\b(what if|what happens if|what would happen|suppose|supposing|imagine|if (i|we|my|our)\b|"
    r"can (i|we) afford|how would|would it change|instead\b|what about)",
    re.IGNORECASE,
)

EventKind = Literal["inheritance", "home_purchase", "child_birth", "college_funding", "job_change",
                    "retirement_start"]

# Fields the extraction may fill per kind, as named in EventSpec (rates in percent there).
_SPEC_FIELDS: dict[str, tuple[str, ...]] = {
    "inheritance": ("amount",),
    "home_purchase": ("price", "down_payment", "mortgage_rate_percent", "term_years"),
    "child_birth": ("annual_cost", "dependent_years", "college_start_year", "college_cost", "college_years"),
    "college_funding": ("annual_cost", "years"),
    "job_change": ("annual_income_delta",),
    "retirement_start": ("annual_retirement_spend", "social_security"),
}
_FIELD_WORDS = {
    "amount": "amount", "price": "home price", "down_payment": "down payment",
    "mortgage_rate": "mortgage rate", "term_years": "mortgage term", "annual_cost": "yearly cost",
    "dependent_years": "years as a dependent", "college_cost": "college cost a year",
    "college_years": "years of college", "years": "years", "annual_income_delta": "change in yearly income",
    "annual_retirement_spend": "yearly spending in retirement", "social_security": "yearly Social Security",
}


class EventSpec(BaseModel):
    """One life event as the user described it. Leave out anything they didn't say."""

    kind: EventKind
    year: int = Field(description="Calendar year it happens, e.g. 2028. 'In three years' is this year + 3.")
    amount: Optional[float] = Field(default=None, description="inheritance: dollars received")
    price: Optional[float] = Field(default=None, description="home_purchase: home price")
    down_payment: Optional[float] = Field(default=None, description="home_purchase: down payment")
    mortgage_rate_percent: Optional[float] = Field(default=None, description="home_purchase: e.g. 6.5")
    term_years: Optional[int] = Field(default=None, description="home_purchase: mortgage term")
    annual_cost: Optional[float] = Field(default=None, description="child_birth / college_funding: cost per year")
    dependent_years: Optional[int] = Field(default=None, description="child_birth: years the child is supported")
    college_start_year: Optional[int] = Field(default=None, description="child_birth: year college starts, only if said")
    college_cost: Optional[float] = Field(default=None, description="child_birth: college cost per year")
    college_years: Optional[int] = Field(default=None, description="child_birth: years of college")
    years: Optional[int] = Field(default=None, description="college_funding: number of years")
    annual_income_delta: Optional[float] = Field(
        default=None, description="job_change: change in yearly income, negative for a cut")
    annual_retirement_spend: Optional[float] = Field(default=None, description="retirement_start: spending per year")
    social_security: Optional[float] = Field(default=None, description="retirement_start: Social Security per year")


class ScenarioRequest(BaseModel):
    """A "what if" question, read as changes to the user's plan."""

    is_what_if: bool = Field(description="True only if the user asks how a change or life event would affect "
                                         "their savings, plan or retirement.")
    events: list[EventSpec] = Field(default_factory=list, description="Life events the question adds.")
    monthly_contribution: Optional[float] = Field(default=None, description="New monthly saving, if said.")
    current_savings: Optional[float] = Field(default=None, description="Savings today, if said.")
    current_age: Optional[int] = Field(default=None, description="The user's age, only if they said it.")
    until_age: Optional[int] = Field(default=None, description="Age to project to, if said.")
    risk_tolerance: Optional[Literal["conservative", "moderate", "aggressive"]] = None


_EXTRACT_SYSTEM = """You turn a user's "what if" question about their finances into \
structured changes for a deterministic projection. Life events you can use: \
inheritance, home_purchase, child_birth, college_funding, job_change (a raise, \
a new job or a pay cut), retirement_start.

- Fill only what the user said or clearly implied. Leave every other field empty: \
defaults are applied later and shown to the user as assumptions.
- Convert relative times to calendar years using today's date.
- is_what_if is false for general questions ("how much should I save?") with no \
change or event to project.
- Use the earlier question only to resolve follow-ups like "what about 2030 instead?"."""


def looks_like_what_if(text: str) -> bool:
    """Cheap gate before the extraction call: most goal questions aren't scenarios."""
    return bool(_WHAT_IF.search(text or ""))


def extract_scenario(question: str, saved_plan: Optional[dict], today: date,
                     previous_question: str = "", model: Optional[str] = None) -> Optional[ScenarioRequest]:
    """The question as a ScenarioRequest, or None (not a scenario, or the model failed)."""
    from src.core.llm import get_llm

    lines = [f"Today's date: {today.isoformat()}"]
    if saved_plan:
        lines.append(f"The user's saved plan starts at age {saved_plan.get('start_age')} "
                     f"and runs {saved_plan.get('horizon')} years.")
    if previous_question:
        lines.append(f"Earlier question: {previous_question}")
    lines.append(f"Question: {question}")
    try:
        result = get_llm(streaming=False, model=model).with_structured_output(ScenarioRequest).invoke([
            {"role": "system", "content": _EXTRACT_SYSTEM},
            {"role": "user", "content": "\n".join(lines)},
        ])
    except Exception as exc:  # noqa: BLE001 — the agent answers without a scenario
        logger.warning("scenario_extract_failed", error_type=type(exc).__name__)
        return None
    if result is None:
        return None
    if isinstance(result, dict):
        result = ScenarioRequest(**result)
    return result if result.is_what_if and has_changes(result) else None


def has_changes(request: ScenarioRequest) -> bool:
    return bool(request.events) or any(
        getattr(request, f) is not None
        for f in ("monthly_contribution", "current_savings", "until_age", "risk_tolerance")
    )


def _money(value: float) -> str:
    return f"-${abs(value):,.0f}" if value < 0 else f"${value:,.0f}"


def _event_dict(spec: EventSpec, today: date, assumed: list[str]) -> dict[str, Any]:
    """An EventSpec as build_event's dict (model units, year offset), noting defaults used."""
    kind = spec.kind
    raw: dict[str, Any] = {"kind": kind, "label": EVENT_LABELS[kind],
                           "year_offset": max(0, spec.year - today.year)}
    defaults = EVENT_DEFAULTS[kind]
    given = {
        "mortgage_rate": spec.mortgage_rate_percent / 100 if spec.mortgage_rate_percent is not None else None,
        "college_start_offset": (max(0, spec.college_start_year - today.year)
                                 if spec.college_start_year is not None else None),
    }
    for field, default in defaults.items():
        value = given[field] if field in given else getattr(spec, field, None)
        if value is None:
            value = default
            if field == "college_start_offset":  # no college unless the user mentioned it
                continue
            if field in ("college_cost", "college_years") and not raw.get("college_start_offset"):
                continue
            shown = f"{default * 100:g}%" if field == "mortgage_rate" else (
                f"{default:g}" if field in ("term_years", "dependent_years", "college_years", "years")
                else _money(default))
            assumed.append(f"{EVENT_LABELS[kind]}: {_FIELD_WORDS.get(field, field)} {shown}")
        raw[field] = value
    return raw


def run_scenario(saved_plan: Optional[dict], request: ScenarioRequest, today: date,
                 max_horizon: int = 60, max_events: int = 25, inflation: float = 0.03) -> dict[str, Any]:
    """Project the plan with and without the request's changes. Raises on invalid events."""
    example = not saved_plan
    plan = {**EXAMPLE_PLAN, **(saved_plan or {})}
    assumed: list[str] = []

    start_age = int(request.current_age or plan["start_age"])
    horizon = int(plan["horizon"])
    if request.until_age is not None:
        horizon = int(request.until_age) - start_age
    new_events = [_event_dict(spec, today, assumed) for spec in request.events]
    # An event past the plan's end still shows: extend the projection to it.
    horizon = max([horizon, *(e["year_offset"] + 5 for e in new_events)])
    horizon = min(max(horizon, 1), max_horizon)

    base_events = [build_event(e) for e in plan.get("events") or []][:max_events]
    added = [build_event(e) for e in new_events][: max(0, max_events - len(base_events))]

    def inputs(savings: float, monthly: float, risk: str) -> ProjectionInputs:
        return ProjectionInputs(start_age=start_age, horizon_years=horizon, current_savings=float(savings),
                                monthly_contribution=float(monthly), annual_return=RETURNS.get(risk, 0.07),
                                annual_inflation=inflation)

    baseline_in = inputs(plan["current_savings"], plan["monthly_contribution"], plan["risk_tolerance"])
    scenario_in = inputs(
        request.current_savings if request.current_savings is not None else plan["current_savings"],
        request.monthly_contribution if request.monthly_contribution is not None else plan["monthly_contribution"],
        request.risk_tolerance or plan["risk_tolerance"],
    )
    baseline = project_timeline(baseline_in, base_events)
    scenario = project_timeline(scenario_in, base_events + added)
    base_sum, scen_sum = summarize(baseline, inflation), summarize(scenario, inflation)

    diff = scen_sum["ending_net_worth"] - base_sum["ending_net_worth"]
    base_end = base_sum["ending_net_worth"]
    pct = round(diff / abs(base_end) * 100, 1) if base_end else None
    end_age = start_age + horizon
    return {
        "example_baseline": example,
        "start_age": start_age,
        "end_age": end_age,
        "horizon_years": horizon,
        "annual_return": scenario_in.annual_return,
        "baseline": {"ending_net_worth": base_end, "ending_net_worth_real": base_sum["ending_net_worth_real"]},
        "scenario": {"ending_net_worth": scen_sum["ending_net_worth"],
                     "ending_net_worth_real": scen_sum["ending_net_worth_real"]},
        "difference": round(diff, 2),
        "difference_pct": pct,
        "first_negative_age": next((r.age for r in scenario if r.net_worth < 0), None),
        "events": [{"label": e.display(), "age": start_age + e.year_offset,
                    "year": today.year + e.year_offset} for e in added],
        "changes": {k: v for k, v in {
            "monthly_contribution": request.monthly_contribution, "current_savings": request.current_savings,
            "risk_tolerance": request.risk_tolerance}.items() if v is not None},
        "assumed": assumed,
        "chart": {
            "ages": [r.age for r in scenario],
            "baseline": [r.net_worth for r in baseline],
            "scenario": [r.net_worth for r in scenario],
            "markers": [{"age": start_age + e.year_offset, "label": e.display()} for e in added],
        },
    }


def format_scenario(result: dict[str, Any]) -> str:
    """The per-request context block the goal agent's model answers from."""
    base, scen = result["baseline"], result["scenario"]
    pct = result["difference_pct"]
    lines = [
        "SCENARIO RESULT (calculated by Finnie's planning engine: quote these figures, never recompute them):",
        ("- Baseline: the Goals tab's EXAMPLE plan (the user has no saved plan): age "
         f"{result['start_age']}, which is not known to be the user's age. Say the figures are for an example "
         "plan and suggest saving their own on the Goals tab."
         if result["example_baseline"] else
         f"- Baseline: the user's saved Goals plan, from age {result['start_age']}."),
        f"- Projection to age {result['end_age']} ({result['horizon_years']} years) at "
        f"{result['annual_return'] * 100:.0f}% a year.",
        f"- Without the change: {_money(base['ending_net_worth'])} "
        f"({_money(base['ending_net_worth_real'])} in today's dollars).",
        f"- With the change: {_money(scen['ending_net_worth'])} "
        f"({_money(scen['ending_net_worth_real'])} in today's dollars).",
        f"- Difference: {_money(result['difference'])}"
        + (f", {pct:+.1f}% versus the baseline." if pct is not None else "."),
    ]
    for event in result["events"]:
        lines.append(f"- Event added: {event['label']} in {event['year']} (age {event['age']}).")
    for name, value in result["changes"].items():
        lines.append(f"- Plan change: {name.replace('_', ' ')} = {value if isinstance(value, str) else _money(value)}.")
    if result["first_negative_age"] is not None:
        lines.append(f"- With the change, savings run out around age {result['first_negative_age']}.")
    if any(e["label"] == EVENT_LABELS["home_purchase"] for e in result["events"]):
        lines.append("- These are invested savings only: the home's value and rent no longer paid aren't counted, "
                     "so the drop is money moved into the home and its mortgage, not lost.")
    if result["assumed"]:
        lines.append("- Assumed (the user didn't say; name these): " + "; ".join(result["assumed"]) + ".")
    lines.append("- A chart of both projections is shown on the user's screen.")
    return "\n".join(lines)

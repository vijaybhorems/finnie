""""What if" scenarios on the planning engine (src/planning/scenario.py)."""
from __future__ import annotations

from datetime import date
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

from src.planning.life_events import EVENT_DEFAULTS, ChildBirth, HomePurchase, JobChange, build_event
from src.planning.projection_engine import ProjectionInputs, project_timeline
from src.planning.scenario import (
    EXAMPLE_PLAN, RETURNS, EventSpec, ScenarioRequest, extract_scenario, format_scenario, has_changes,
    looks_like_what_if, run_scenario,
)

TODAY = date(2026, 11, 30)
PLAN = {"start_age": 40, "horizon": 25, "current_savings": 100_000, "monthly_contribution": 2_000,
        "risk_tolerance": "aggressive", "events": []}


def _inputs(plan: dict, horizon: int | None = None, **changes) -> ProjectionInputs:
    return ProjectionInputs(
        start_age=plan["start_age"], horizon_years=horizon or plan["horizon"],
        current_savings=changes.get("current_savings", plan["current_savings"]),
        monthly_contribution=changes.get("monthly_contribution", plan["monthly_contribution"]),
        annual_return=RETURNS[plan["risk_tolerance"]],
    )


class TestGate:
    @pytest.mark.parametrize("text", [
        "What if we have a kid in 2028?", "Suppose I get a 20k raise next year",
        "If I buy a house in 2030 how does that change retirement?", "Can we afford a home in three years?",
        "what about 2030 instead", "How would an inheritance change things?",
    ])
    def test_scenarios_pass(self, text):
        assert looks_like_what_if(text)

    @pytest.mark.parametrize("text", ["How much do I need to retire at 55?", "What is a 529 plan?", ""])
    def test_plain_goal_questions_skip_the_extraction(self, text):
        assert not looks_like_what_if(text)


class TestRunScenario:
    def test_no_change_is_the_baseline_exactly(self):
        result = run_scenario(PLAN, ScenarioRequest(is_what_if=True), TODAY)
        assert result["difference"] == 0.0 and result["difference_pct"] == 0.0
        assert result["chart"]["baseline"] == result["chart"]["scenario"]
        expected = project_timeline(_inputs(PLAN), [])
        assert result["baseline"]["ending_net_worth"] == expected[-1].net_worth

    def test_a_child_matches_the_engine_with_the_shared_defaults(self):
        request = ScenarioRequest(is_what_if=True, events=[EventSpec(kind="child_birth", year=2028)])
        result = run_scenario(PLAN, request, TODAY)
        child = ChildBirth(year_offset=2, annual_cost=15_000, dependent_years=18)
        expected = project_timeline(_inputs(PLAN), [child])
        assert result["scenario"]["ending_net_worth"] == expected[-1].net_worth
        assert result["events"] == [{"label": "Child", "age": 42, "year": 2028}]
        assert result["chart"]["markers"] == [{"age": 42, "label": "Child"}]
        # No college unless asked; the defaults used are named.
        assert result["assumed"] == ["Child: yearly cost $15,000", "Child: years as a dependent 18"]
        assert result["difference"] < 0 and result["difference_pct"] < 0

    def test_given_values_are_used_and_not_listed_as_assumed(self):
        request = ScenarioRequest(is_what_if=True, events=[EventSpec(
            kind="home_purchase", year=2029, price=600_000, down_payment=120_000, mortgage_rate_percent=6.5)])
        result = run_scenario(PLAN, request, TODAY)
        home = HomePurchase(year_offset=3, price=600_000, down_payment=120_000, mortgage_rate=0.065, term_years=30)
        assert result["scenario"]["ending_net_worth"] == project_timeline(_inputs(PLAN), [home])[-1].net_worth
        assert result["assumed"] == ["Home purchase: mortgage term 30"]

    def test_plan_changes_and_saved_events_carry_into_both_lines(self):
        saved = {**PLAN, "events": [{"kind": "inheritance", "year_offset": 5, "amount": 50_000, "label": "Gift"}]}
        request = ScenarioRequest(is_what_if=True, monthly_contribution=3_000,
                                  events=[EventSpec(kind="job_change", year=2027, annual_income_delta=-10_000)])
        result = run_scenario(saved, request, TODAY)
        gift = build_event(saved["events"][0])
        assert result["baseline"]["ending_net_worth"] == project_timeline(_inputs(saved), [gift])[-1].net_worth
        cut = JobChange(year_offset=1, annual_income_delta=-10_000)
        expected = project_timeline(_inputs(saved, monthly_contribution=3_000), [gift, cut])
        assert result["scenario"]["ending_net_worth"] == expected[-1].net_worth
        assert result["changes"] == {"monthly_contribution": 3_000}

    def test_no_saved_plan_uses_the_example_and_says_so(self):
        result = run_scenario(None, ScenarioRequest(is_what_if=True, monthly_contribution=500), TODAY)
        assert result["example_baseline"] is True and result["start_age"] == EXAMPLE_PLAN["start_age"]
        assert "EXAMPLE plan" in format_scenario(result)

    def test_the_users_stated_age_and_horizon_win(self):
        result = run_scenario(None, ScenarioRequest(is_what_if=True, current_age=45, until_age=65,
                                                    monthly_contribution=500), TODAY)
        assert (result["start_age"], result["end_age"]) == (45, 65)

    def test_an_event_past_the_plan_extends_it_within_the_cap(self):
        request = ScenarioRequest(is_what_if=True, events=[EventSpec(kind="inheritance", year=2060, amount=1)])
        assert run_scenario(PLAN, request, TODAY)["horizon_years"] == 34 + 5
        assert run_scenario(PLAN, request, TODAY, max_horizon=30)["horizon_years"] == 30

    def test_running_out_of_money_is_reported(self):
        request = ScenarioRequest(is_what_if=True, events=[EventSpec(
            kind="retirement_start", year=2027, annual_retirement_spend=200_000, social_security=0)])
        result = run_scenario(PLAN, request, TODAY)
        assert result["first_negative_age"] is not None
        assert "run out around age" in format_scenario(result)

    def test_an_impossible_event_raises(self):
        request = ScenarioRequest(is_what_if=True, events=[EventSpec(kind="inheritance", year=2027, amount=-5)])
        with pytest.raises(ValueError):
            run_scenario(PLAN, request, TODAY)


class TestFormat:
    def test_the_context_block_has_the_exact_figures_and_assumptions(self):
        request = ScenarioRequest(is_what_if=True, events=[EventSpec(kind="child_birth", year=2028)])
        result = run_scenario(PLAN, request, TODAY)
        text = format_scenario(result)
        assert f"${result['scenario']['ending_net_worth']:,.0f}" in text
        assert f"{result['difference_pct']:+.1f}%" in text
        assert "never recompute" in text and "Child in 2028 (age 42)" in text
        assert "Assumed" in text and "yearly cost $15,000" in text
        assert "saved Goals plan" in text


class TestExtract:
    @pytest.fixture
    def model(self, monkeypatch):
        state = SimpleNamespace(reply=None, raise_=None, sent=None)

        def invoke(messages):
            state.sent = messages
            if state.raise_:
                raise state.raise_
            return state.reply

        llm = MagicMock()
        llm.with_structured_output.return_value.invoke.side_effect = invoke
        monkeypatch.setattr("src.core.llm.get_llm", lambda **_: llm)
        return state

    def test_the_date_plan_and_earlier_question_are_sent(self, model):
        model.reply = ScenarioRequest(is_what_if=True, events=[EventSpec(kind="child_birth", year=2030)])
        request = extract_scenario("what about 2030 instead", PLAN, TODAY, previous_question="what if we have a kid in 2028")
        assert request.events[0].year == 2030
        user = model.sent[1]["content"]
        assert "2026-11-30" in user and "age 40" in user and "kid in 2028" in user

    @pytest.mark.parametrize("reply, error", [
        (None, None), (None, RuntimeError("down")),
        (ScenarioRequest(is_what_if=False), None),
        (ScenarioRequest(is_what_if=True), None),  # a scenario with nothing to change
    ])
    def test_no_scenario_is_none(self, model, reply, error):
        model.reply, model.raise_ = reply, error
        assert extract_scenario("what if", None, TODAY) is None

    def test_a_dict_reply_is_accepted(self, model):
        model.reply = {"is_what_if": True, "monthly_contribution": 1500}
        assert extract_scenario("what if I save 1500", None, TODAY).monthly_contribution == 1500

    def test_has_changes(self):
        assert not has_changes(ScenarioRequest(is_what_if=True, current_age=40))
        assert has_changes(ScenarioRequest(is_what_if=True, risk_tolerance="conservative"))


class TestSharedDefaults:
    @pytest.mark.parametrize("kind", sorted(EVENT_DEFAULTS))
    def test_every_kinds_defaults_build_a_valid_event(self, kind):
        event = build_event({"kind": kind, "year_offset": 1, **EVENT_DEFAULTS[kind]})
        assert event.kind == kind

    def test_child_with_no_college_offset_has_no_college_block(self):
        event = build_event({"kind": "child_birth", "year_offset": 0, **EVENT_DEFAULTS["child_birth"]})
        assert event.college_start_offset is None and event.college_cost is None

    def test_the_goals_tab_shows_the_same_defaults(self):
        from src.web_app.views.goals import _EVENT_FIELDS

        assert dict((n, d) for n, _, d, _ in _EVENT_FIELDS["home_purchase"]) == {
            "price": 400_000, "down_payment": 80_000, "mortgage_rate": 6.0, "term_years": 30}
        for kind, fields in _EVENT_FIELDS.items():
            assert [n for n, *_ in fields] == list(EVENT_DEFAULTS[kind])


class TestChartInChat:
    def test_a_saved_answer_keeps_its_chart_when_the_chat_is_redrawn(self):
        from langchain_core.messages import AIMessage, HumanMessage

        from src.web_app.views.chat import _display_messages

        chart = {"ages": [40, 41], "baseline": [1.0, 2.0], "scenario": [1.0, 1.5], "markers": []}
        shown = _display_messages([
            HumanMessage(content="what if we have a kid"),
            AIMessage(content="Lower by 5%.", name="Goal Planning Agent", additional_kwargs={"scenario": chart}),
            AIMessage(content="Plain.", name="Goal Planning Agent"),
        ])
        assert shown[1]["chart"] == chart and shown[1]["agent"] == "goal_planning"
        assert "chart" not in shown[2]

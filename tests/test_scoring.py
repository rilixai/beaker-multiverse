"""Unit tests for beaker_multiverse.scoring multi-provider judge temperature & scoreable failures."""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any
from unittest.mock import AsyncMock, patch

import pytest
from beaker import Case, CaseResult

from beaker_multiverse.data import MultiVerseExpected
from beaker_multiverse.scoring import _call_scorer_llm, score_multiverse_case


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("target_model", "expected_temp"),
    [
        ("openai:gpt-6-luna", None),
        ("gpt-6-luna", None),
        ("google:gemini-4-argon", None),
        ("anthropic:claude-opus-5-5", None),
        ("anthropic:claude-opus-4-7", None),
        ("google:gemini-3.1-pro-preview", 1.0),
        ("google:gemini-3.6-flash", 1.0),
        ("openai:gpt-4.1", 0.0),
    ],
)
async def test_scorer_llm_respects_provider_temperature_capabilities(
    target_model: str,
    expected_temp: float | None,
):
    captured_kwargs: dict[str, Any] = {}

    class FakeCompletions:
        async def create(self, **kwargs: Any) -> Any:
            captured_kwargs.update(kwargs)
            return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content="PASS"))])

    class FakeAsyncOpenAI:
        def __init__(self, **kwargs: Any) -> None:
            self.chat = SimpleNamespace(completions=FakeCompletions())

        async def __aenter__(self) -> FakeAsyncOpenAI:
            return self

        async def __aexit__(self, *args: Any) -> None:
            return None

    fake_target = SimpleNamespace(base_url="http://127.0.0.1:8000/v1", api_key="tok", model=target_model)

    with (
        patch("beaker_multiverse.scoring.scoring_inference_target", return_value=fake_target),
        patch("beaker_multiverse.scoring.AsyncOpenAI", FakeAsyncOpenAI),
    ):
        text = await _call_scorer_llm(prompt="grade this")

    assert text == "PASS"
    if expected_temp is None:
        assert "temperature" not in captured_kwargs
    else:
        assert captured_kwargs["temperature"] == expected_temp


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "reason",
    ["turn_timeout", "model_call_budget", "context_window", "policy_block", "malformed", "output_limit"],
)
async def test_score_multiverse_case_short_circuits_scoreable_failures_to_zero(reason: str):
    expected = MultiVerseExpected(
        task_id="t-fail",
        setting="IF",
        query="do work",
        available_services=["contacts"],
        assertion_code="assert True",
        reference_response="Done.",
        developer_instructions=[{"applicable": True, "rubrics": [{"applicable": True, "rubric": "be polite"}]}],
    )
    case = Case(id="IF_t-fail", input={}, expected=expected.model_dump(mode="json"))
    result = CaseResult(
        output={
            "termination_reason": reason,
            "termination_error": f"simulated {reason}",
            "db_diff": "[]",
            "final_response": "",
        },
        output_kind="record",
    )

    # Must NOT invoke ensure_multiverse_checkout or any verifier LLM!
    with patch("beaker_multiverse.scoring.ensure_multiverse_checkout", side_effect=AssertionError("should not run")):
        score = await score_multiverse_case(case=case, result=result)

    assert score.objective == 0.0
    assert score.field_scores["overall_pass"] == 0.0
    assert score.field_scores["applicable_check_rate"] == 0.0
    for dim in ("final_assertion", "dblevel", "final_response", "instruction"):
        assert score.field_scores[dim] == 0.0
    assert all(c.verdict == "fail" for c in score.checks)
    assert any(reason in (c.message or "") for c in score.checks)

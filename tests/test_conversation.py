"""Unit tests for beaker_multiverse.conversation multi-provider user simulator & episode limits."""

from __future__ import annotations

import json
from datetime import datetime
from typing import Any
from unittest.mock import AsyncMock, MagicMock, patch

import httpx
import pytest
from beaker import RetryableCaseError

from beaker_multiverse.conversation import (
    TurnOutcome,
    _build_execution_trace_json,
    _invoke_user_simulator,
    _serialize_turn_model_calls,
    extract_task_date,
    format_js_date_string,
    invoke_native_chat_model,
)
from beaker_multiverse.data import MultiVerseCaseInput
from beaker_multiverse.models import ModelSelection


def test_format_js_date_string_and_extract_task_date():
    assert format_js_date_string(datetime(2026, 4, 11, 9, 30)) == "Sat Apr 11 2026"
    task = MultiVerseCaseInput(
        task_id="t1",
        setting="ST",
        query="hi",
        available_services=[],
        global_context_variables="Current date and time: 2026-04-11 09:30:00",
    )
    assert extract_task_date(task) == "Sat Apr 11 2026"


@pytest.mark.asyncio
async def test_google_user_simulator_uses_native_generate_content(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.delenv("GOOGLE_API_KEY", raising=False)
    monkeypatch.delenv("GEMINI_BASE_URL", raising=False)
    monkeypatch.delenv("GOOGLE_GEMINI_BASE_URL", raising=False)
    # Must NOT leak OPENAI_API_KEY into Google requests.
    monkeypatch.setenv("OPENAI_API_KEY", "sk-openai-secret-must-not-leak")

    captured: dict[str, Any] = {}

    def handler(request: httpx.Request) -> httpx.Response:
        captured["url"] = str(request.url)
        captured["headers"] = dict(request.headers)
        captured["body"] = json.loads(request.content.decode("utf-8"))
        return httpx.Response(
            200,
            json={
                "candidates": [
                    {
                        "content": {
                            "parts": [
                                {"text": "internal hidden thought", "thought": True},
                                {"text": "Please reschedule to Tuesday."},
                            ]
                        }
                    }
                ]
            },
        )

    transport = httpx.MockTransport(handler)
    real_client = httpx.AsyncClient

    def mock_client(*args: Any, **kwargs: Any) -> httpx.AsyncClient:
        kwargs["transport"] = transport
        return real_client(*args, **kwargs)

    with patch("beaker_multiverse.conversation.httpx.AsyncClient", side_effect=mock_client):
        reply = await _invoke_user_simulator(
            selection=ModelSelection("google", "gemini-3.6-flash"),
            system_prompt="You are a reticent user.",
            user_prompt="AGENT RESPONSE:\nWhich day?",
        )

    assert reply == "Please reschedule to Tuesday."
    assert captured["url"] == "https://generativelanguage.googleapis.com/v1beta/models/gemini-3.6-flash:generateContent"
    assert captured["headers"]["x-goog-api-key"] == "beaker-proxy-placeholder"
    assert captured["body"]["systemInstruction"] == {"parts": [{"text": "You are a reticent user."}]}
    assert captured["body"]["contents"] == [{"role": "user", "parts": [{"text": "AGENT RESPONSE:\nWhich day?"}]}]
    assert captured["body"]["generationConfig"] == {"temperature": 1.0}


@pytest.mark.asyncio
async def test_google_user_simulator_omits_temp_for_gemini4_and_fails_fast_on_400_422(
    monkeypatch: pytest.MonkeyPatch,
):
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.delenv("GOOGLE_API_KEY", raising=False)

    captured_body: dict[str, Any] = {}

    def ok_handler(request: httpx.Request) -> httpx.Response:
        captured_body.update(json.loads(request.content.decode("utf-8")))
        return httpx.Response(200, json={"candidates": [{"content": {"parts": [{"text": "ok"}]}}]})

    real_client = httpx.AsyncClient

    def mock_ok(*args: Any, **kwargs: Any) -> httpx.AsyncClient:
        kwargs["transport"] = httpx.MockTransport(ok_handler)
        return real_client(*args, **kwargs)

    with patch("beaker_multiverse.conversation.httpx.AsyncClient", side_effect=mock_ok):
        reply = await _invoke_user_simulator(
            selection=ModelSelection("google", "gemini-4-argon"),
            system_prompt="sys",
            user_prompt="usr",
        )
    assert reply == "ok"
    assert "generationConfig" not in captured_body

    # 422 / 400 must raise RuntimeError immediately (no RetryableCaseError)
    attempts = 0

    def bad_handler(request: httpx.Request) -> httpx.Response:
        nonlocal attempts
        attempts += 1
        return httpx.Response(400, json={"error": "Unsupported model"})

    def mock_bad(*args: Any, **kwargs: Any) -> httpx.AsyncClient:
        kwargs["transport"] = httpx.MockTransport(bad_handler)
        return real_client(*args, **kwargs)

    with patch("beaker_multiverse.conversation.httpx.AsyncClient", side_effect=mock_bad):
        with pytest.raises(RuntimeError, match="HTTP 400"):
            await _invoke_user_simulator(
                selection=ModelSelection("google", "gemini-3.5-flash"),
                system_prompt="sys",
                user_prompt="usr",
            )
    assert attempts == 1


@pytest.mark.asyncio
async def test_google_user_simulator_retries_429_then_succeeds():
    attempts = 0

    def flaky_handler(request: httpx.Request) -> httpx.Response:
        nonlocal attempts
        attempts += 1
        if attempts == 1:
            return httpx.Response(429, text="rate limited")
        return httpx.Response(200, json={"candidates": [{"content": {"parts": [{"text": "</completed>"}]}}]})

    real_client = httpx.AsyncClient

    def mock_flaky(*args: Any, **kwargs: Any) -> httpx.AsyncClient:
        kwargs["transport"] = httpx.MockTransport(flaky_handler)
        return real_client(*args, **kwargs)

    with (
        patch("beaker_multiverse.conversation.httpx.AsyncClient", side_effect=mock_flaky),
        patch("beaker_multiverse.conversation.asyncio.sleep", new=AsyncMock()),
    ):
        reply = await _invoke_user_simulator(
            selection=ModelSelection("google", "gemini-3.6-flash"),
            system_prompt="sys",
            user_prompt="usr",
        )
    assert reply == "</completed>"
    assert attempts == 2


@pytest.mark.asyncio
async def test_google_user_simulator_exhausts_retries_raises_retryable():
    def always_503(request: httpx.Request) -> httpx.Response:
        return httpx.Response(503, text="overloaded")

    real_client = httpx.AsyncClient

    def mock_503(*args: Any, **kwargs: Any) -> httpx.AsyncClient:
        kwargs["transport"] = httpx.MockTransport(always_503)
        return real_client(*args, **kwargs)

    with (
        patch("beaker_multiverse.conversation.httpx.AsyncClient", side_effect=mock_503),
        patch("beaker_multiverse.conversation.asyncio.sleep", new=AsyncMock()),
    ):
        with pytest.raises(RetryableCaseError):
            await invoke_native_chat_model(
                selection=ModelSelection("google", "gemini-3.6-flash"),
                system_prompt="sys",
                user_prompt="usr",
                temperature=1.0,
                max_attempts=2,
            )


@pytest.mark.asyncio
async def test_anthropic_user_simulator_uses_native_messages_endpoint(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    monkeypatch.delenv("ANTHROPIC_BASE_URL", raising=False)
    captured: dict[str, Any] = {}

    def handler(request: httpx.Request) -> httpx.Response:
        captured["url"] = str(request.url)
        captured["headers"] = dict(request.headers)
        captured["body"] = json.loads(request.content.decode("utf-8"))
        return httpx.Response(200, json={"content": [{"type": "text", "text": "Use account B."}]})

    real_client = httpx.AsyncClient

    def mock_client(*args: Any, **kwargs: Any) -> httpx.AsyncClient:
        kwargs["transport"] = httpx.MockTransport(handler)
        return real_client(*args, **kwargs)

    with patch("beaker_multiverse.conversation.httpx.AsyncClient", side_effect=mock_client):
        reply = await _invoke_user_simulator(
            selection=ModelSelection("anthropic", "claude-opus-5-5"),
            system_prompt="sys",
            user_prompt="usr",
        )
    assert reply == "Use account B."
    assert captured["url"] == "https://api.anthropic.com/v1/messages"
    assert captured["headers"]["anthropic-version"] == "2023-06-01"
    assert "temperature" not in captured["body"]


def test_turn_outcome_constructors():
    t = TurnOutcome.timeout("exceeded 900s")
    assert t.termination_reason == "turn_timeout"
    assert t.termination_error == "exceeded 900s"

    b = TurnOutcome.budget_exceeded("exceeded 320 calls")
    assert b.termination_reason == "model_call_budget"
    assert b.termination_error == "exceeded 320 calls"


@pytest.mark.asyncio
async def test_openai_user_simulator_omits_temperature_for_gpt6(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    monkeypatch.delenv("OPENAI_BASE_URL", raising=False)
    captured_init: dict[str, Any] = {}
    captured_create: dict[str, Any] = {}

    class FakeCompletions:
        async def create(self, **kwargs: Any) -> Any:
            captured_create.update(kwargs)
            return MagicMock(choices=[MagicMock(message=MagicMock(content="Confirmed."))])

    class FakeAsyncOpenAI:
        def __init__(self, **kwargs: Any) -> None:
            captured_init.update(kwargs)
            self.chat = MagicMock(completions=FakeCompletions())

        async def __aenter__(self) -> FakeAsyncOpenAI:
            return self

        async def __aexit__(self, *args: Any) -> None:
            return None

    with patch("beaker_multiverse.conversation.AsyncOpenAI", FakeAsyncOpenAI):
        reply = await _invoke_user_simulator(
            selection=ModelSelection("openai", "gpt-6-luna"),
            system_prompt="sys",
            user_prompt="usr",
        )

    assert reply == "Confirmed."
    assert captured_init["api_key"] == "beaker-proxy-placeholder"
    assert "base_url" not in captured_init
    assert "temperature" not in captured_create


@pytest.mark.asyncio
async def test_run_multiverse_episode_enforces_st_and_mt_budget_and_default_user_sim():
    import sys
    from contextlib import nullcontext
    from types import ModuleType, SimpleNamespace

    from beaker_multiverse.conversation import run_multiverse_episode
    from beaker_multiverse.tracing import NormalizedModelCall

    fake_prompts_mod = ModuleType("multiverse.execution.prompts")
    fake_prompts_mod.MULTI_TURN_ACTION_FOLLOWUP_USER_PROMPT = "Follow-up: {}"  # type: ignore[attr-defined]
    fake_prompts_mod.USER_GOALS_USER_SIMULATOR_SYSTEM_PROMPT = "USER_SIM_SYS"  # type: ignore[attr-defined]

    class FakeSpan:
        def __enter__(self) -> FakeSpan:
            return self

        def __exit__(self, *args: Any) -> None:
            return None

        def output(self, *args: Any, **kwargs: Any) -> None:
            return None

        def usage(self, *args: Any, **kwargs: Any) -> None:
            return None

        def attribute(self, *args: Any, **kwargs: Any) -> None:
            return None

    class FakeTrace:
        def stage(self, *args: Any, **kwargs: Any) -> FakeSpan:
            return FakeSpan()

        def model_call(self, *args: Any, **kwargs: Any) -> FakeSpan:
            return FakeSpan()

        def tool_call(self, *args: Any, **kwargs: Any) -> FakeSpan:
            return FakeSpan()

    fake_runtime = SimpleNamespace(model="openai:gpt-6-luna", trace=FakeTrace(), config={})
    fake_server = SimpleNamespace(
        multiverse_root=None,
        initial_db_state={},
        fetch_db_state=AsyncMock(return_value={}),
        fetch_call_log=AsyncMock(return_value=[]),
        compute_db_diff=lambda final: "[]",
    )

    # 1. ST exceeding max_model_calls becomes scored model_call_budget failure
    class OverBudgetSession:
        remaining_model_calls: int = 320

        async def send_turn(self, user_message: str, *, turn_index: int) -> TurnOutcome:
            return TurnOutcome(
                response_text="done",
                model_calls=[NormalizedModelCall(provider="openai", model="gpt-6-luna") for _ in range(5)],
            )

        async def close(self) -> None:
            return None

    st_task = MultiVerseCaseInput(
        task_id="st-over",
        setting="ST",
        query="do something",
        available_services=["contacts"],
        is_multiturn=False,
    )

    with (
        patch.dict(
            sys.modules,
            {
                "multiverse": ModuleType("multiverse"),
                "multiverse.execution": ModuleType("multiverse.execution"),
                "multiverse.execution.prompts": fake_prompts_mod,
            },
        ),
        patch("beaker_multiverse.conversation.add_multiverse_to_syspath"),
        patch("beaker_multiverse.conversation.build_multiverse_prompts", return_value=("SYS", "USER0")),
    ):
        res = await run_multiverse_episode(
            task=st_task,
            server=fake_server,  # type: ignore[arg-type]
            session=OverBudgetSession(),
            runtime=fake_runtime,  # type: ignore[arg-type]
            harness_name="test",
            max_model_calls=3,
        )
        assert res.output["termination_reason"] == "model_call_budget"
        assert res.output["user_simulator_model"] == "google:gemini-3.6-flash"

        # 2. MT tracks remaining_model_calls and invokes default google:gemini-3.6-flash user simulator
        observed_remaining: list[int] = []
        observed_sim_models: list[ModelSelection] = []

        class MTSession:
            remaining_model_calls: int = 320

            async def send_turn(self, user_message: str, *, turn_index: int) -> TurnOutcome:
                observed_remaining.append(self.remaining_model_calls)
                return TurnOutcome(
                    response_text=f"turn {turn_index} reply",
                    model_calls=[NormalizedModelCall(provider="openai", model="gpt-6-luna") for _ in range(2)],
                )

            async def close(self) -> None:
                return None

        sim_replies = iter(["Use Tuesday", "</completed>"])

        async def fake_user_sim(*, selection: ModelSelection, **kwargs: Any) -> str:
            observed_sim_models.append(selection)
            return next(sim_replies)

        mt_task = MultiVerseCaseInput(
            task_id="mt-ok",
            setting="MT",
            query="schedule meeting",
            available_services=["calendar"],
            is_multiturn=True,
            user_simulation_metadata={"user_goals": [{"goal": "Tuesday"}]},
        )
        with patch("beaker_multiverse.conversation._invoke_user_simulator", side_effect=fake_user_sim):
            mt_res = await run_multiverse_episode(
                task=mt_task,
                server=fake_server,  # type: ignore[arg-type]
                session=MTSession(),
                runtime=fake_runtime,  # type: ignore[arg-type]
                harness_name="test",
                max_model_calls=10,
            )

        assert mt_res.output["termination_reason"] == "completed"
        assert mt_res.output["turns"] == 2
        assert observed_remaining == [10, 8]
        assert observed_sim_models == [
            ModelSelection("google", "gemini-3.6-flash"),
            ModelSelection("google", "gemini-3.6-flash"),
        ]


def test_execution_trace_preserves_intermediate_narration_case_0152():
    from beaker_multiverse.tracing import NormalizedModelCall, NormalizedToolCall

    model_calls = [
        NormalizedModelCall(
            provider="openai",
            model="gpt-6.1-sol",
            output_message={"role": "assistant", "content": ""},
            tool_calls=[
                NormalizedToolCall(
                    name="gridwell_mail_list_messages",
                    arguments={"q": "FastPort"},
                    call_id="call_1",
                    output='{"messages": [{"id": "m1"}]}',
                )
            ],
        ),
        NormalizedModelCall(
            provider="openai",
            model="gpt-6.1-sol",
            output_message={
                "role": "assistant",
                "content": "Here’s your call reference:\n\n**Shipment — FastPort Logistics, tracking `FP-8842-NYC`**",
                "reasoning_content": "hidden chain of thought must never appear",
            },
            tool_calls=[
                NormalizedToolCall(
                    name="phone_make_call",
                    arguments={"recipient_phone_number": "(347) 555-0164"},
                    call_id="call_2",
                    output='{"status": "completed"}',
                )
            ],
        ),
        NormalizedModelCall(
            provider="openai",
            model="gpt-6.1-sol",
            output_message={"role": "assistant", "content": ""},
            tool_calls=[
                NormalizedToolCall(
                    name="finish",
                    arguments={"message": "Placed the call to Nadia Reinholt at (347) 555-0164. Your tracking details are above for reference."},
                    call_id="call_3",
                    output="Placed the call to Nadia Reinholt at (347) 555-0164. Your tracking details are above for reference.",
                )
            ],
        ),
    ]
    final_resp = "Placed the call to Nadia Reinholt at (347) 555-0164. Your tracking details are above for reference."
    trace_json = _build_execution_trace_json(
        dialogue_turns=[
            {
                "user": "USER_QUERY:\nCall Nadia and summarize tracking details.",
                "assistant": final_resp,
                "model_calls": _serialize_turn_model_calls(model_calls),
            }
        ],
        trusted_call_log=[],
    )
    parsed = json.loads(trace_json)
    assert parsed["format"] == "multiverse.execution_trace.v1"
    asst_parts = parsed["messages"][1]["parts"]

    # Verify exact chronological order: mail call -> intermediate text -> phone call -> finish -> final text
    part_summary = [(p["type"], p.get("tool_name") or p.get("text")) for p in asst_parts]
    assert part_summary == [
        ("tool_call", "gridwell_mail_list_messages"),
        ("tool_result", "gridwell_mail_list_messages"),
        ("text", "Here’s your call reference:\n\n**Shipment — FastPort Logistics, tracking `FP-8842-NYC`**"),
        ("tool_call", "phone_make_call"),
        ("tool_result", "phone_make_call"),
        ("tool_call", "finish"),
        ("tool_result", "finish"),
        ("text", final_resp),
    ]
    assert "hidden chain of thought" not in trace_json


def test_execution_trace_deduplicates_final_text_skips_cot_and_keeps_legacy_compat():
    from beaker_multiverse.tracing import NormalizedModelCall, NormalizedToolCall

    # 1. Final call content matching turn["assistant"] must not be duplicated, and thinking blocks must be skipped
    model_calls = [
        NormalizedModelCall(
            provider="anthropic",
            model="claude-opus-5-5",
            output_message={
                "role": "assistant",
                "content": [
                    {"type": "thinking", "text": "secret reasoning"},
                    {"type": "text", "text": "Checking calendar first.", "thought": False},
                    {"type": "text", "text": "gemini thought", "thought": True},
                ],
            },
            tool_calls=[
                NormalizedToolCall(name="calendar_list", arguments={}, call_id="c1", output="[]"),
            ],
        ),
        NormalizedModelCall(
            provider="anthropic",
            model="claude-opus-5-5",
            output_message={"role": "assistant", "content": "All set for Tuesday."},
            tool_calls=[],
        ),
    ]
    trace_json = _build_execution_trace_json(
        dialogue_turns=[
            {
                "user": "USER_QUERY:\nCheck calendar",
                "assistant": "All set for Tuesday.",
                "model_calls": _serialize_turn_model_calls(model_calls),
            }
        ],
        trusted_call_log=[],
    )
    parsed = json.loads(trace_json)
    text_parts = [p["text"] for p in parsed["messages"][1]["parts"] if p["type"] == "text"]
    assert text_parts == ["Checking calendar first.", "All set for Tuesday."]
    assert "secret reasoning" not in trace_json
    assert "gemini thought" not in trace_json

    # 2. Legacy callers passing only turn["tool_calls"] (no "model_calls") stay backward-compatible
    legacy_json = _build_execution_trace_json(
        dialogue_turns=[
            {
                "user": "USER_QUERY:\nHi",
                "assistant": "Done.",
                "tool_calls": [
                    {"name": "contacts_search", "arguments": {"q": "Alice"}, "call_id": "t1", "output": "ok"}
                ],
            }
        ],
        trusted_call_log=[],
    )
    legacy_parsed = json.loads(legacy_json)
    assert [(p["type"], p.get("tool_name") or p.get("text")) for p in legacy_parsed["messages"][1]["parts"]] == [
        ("tool_call", "contacts_search"),
        ("tool_result", "contacts_search"),
        ("text", "Done."),
    ]


"""Unit tests for beaker_multiverse.errors and AsyncModelCallWatchdog."""

from __future__ import annotations

import asyncio

import pytest

from beaker_multiverse.errors import (
    AsyncModelCallWatchdog,
    classify_harness_error,
    scoreable_termination_reason,
)


def test_scoreable_classification_and_bare_token_fix():
    # Regression test: bare word "token" (e.g. auth token) MUST NOT match context_window!
    assert scoreable_termination_reason("invalid auth token in header") is None
    assert classify_harness_error("HTTP 401 invalid auth token", status_code=401) == "setup_infra"

    assert scoreable_termination_reason("maximum context length exceeded") == "context_window"
    assert scoreable_termination_reason("Request blocked by content_filter") == "policy_block"
    assert scoreable_termination_reason("MALFORMED_FUNCTION_CALL") == "malformed"
    assert scoreable_termination_reason("model-call budget exceeded (budget: 320, used: 321)") == "model_call_budget"
    assert scoreable_termination_reason("Pi turn exceeded 900s timeout") == "turn_timeout"
    assert scoreable_termination_reason("OpenClaw turn timed out") == "turn_timeout"
    assert scoreable_termination_reason("Agent turn timeout after 900s") == "turn_timeout"
    assert classify_harness_error("Pi turn exceeded 900s timeout") == "scoreable_model"
    assert classify_harness_error("OpenClaw turn timed out") == "scoreable_model"


def test_transient_and_setup_classification():
    assert classify_harness_error("HTTP 429 Too Many Requests", status_code=429) == "transient_infra"
    assert classify_harness_error("502 Bad Gateway") == "transient_infra"
    assert classify_harness_error("status_code=503 from upstream") == "transient_infra"
    assert classify_harness_error("RemoteProtocolError: Server disconnected") == "transient_infra"
    assert classify_harness_error("APITimeoutError: request timed out after 240s") == "transient_infra"

    # Bare 3-digit numbers in deterministic 400 errors must NOT be classified as transient.
    assert classify_harness_error("HTTP 400: max_tokens must be <= 500", status_code=400) == "fatal"
    assert classify_harness_error("ValidationError: expected <= 500 rows") == "fatal"

    assert classify_harness_error("HTTP 422 unsupported_platform_endpoint", status_code=422) == "setup_infra"
    assert classify_harness_error("Incorrect API key provided", status_code=401) == "setup_infra"
    assert classify_harness_error("Unsupported model for provider google: 'gemini-3.5-flash'") == "setup_infra"


@pytest.mark.asyncio
async def test_watchdog_trips_on_model_call_budget():
    calls = 0
    abort_count = 0

    async def poll() -> int:
        nonlocal calls
        calls += 2
        return calls

    async def abort() -> None:
        nonlocal abort_count
        abort_count += 1

    async with AsyncModelCallWatchdog(
        label="test-harness",
        poll_calls=poll,
        abort=abort,
        max_model_calls=3,
        turn_timeout_seconds=10.0,
        poll_interval_seconds=0.01,
    ) as wd:
        await asyncio.sleep(0.08)

    assert wd.tripped is True
    assert wd.tripped_reason == "model_call_budget"
    assert "budget: 3" in (wd.tripped_error or "")
    assert abort_count == 1


@pytest.mark.asyncio
async def test_watchdog_trips_on_turn_timeout():
    abort_count = 0

    async def abort() -> None:
        nonlocal abort_count
        abort_count += 1

    async with AsyncModelCallWatchdog(
        label="test-harness",
        poll_calls=lambda: 1,
        abort=abort,
        max_model_calls=320,
        turn_timeout_seconds=0.03,
        poll_interval_seconds=0.01,
    ) as wd:
        await asyncio.sleep(0.09)

    assert wd.tripped is True
    assert wd.tripped_reason == "turn_timeout"
    assert abort_count == 1

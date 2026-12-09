"""Unified MultiVerse error classification and mid-turn 320 model-call watchdog."""

from __future__ import annotations

import asyncio
import inspect
import re
from collections.abc import Awaitable, Callable
from typing import Any, Literal

LLM_CALL_TIMEOUT_SECONDS = 240
TOOL_CALL_TIMEOUT_SECONDS = 360
TURN_TIMEOUT_SECONDS = 900.0
MAX_MODEL_CALLS_ALLOWED = 320

ErrorClass = Literal["scoreable_model", "transient_infra", "setup_infra", "fatal"]

SCOREABLE_TERMINATION_REASONS = frozenset(
    {
        "context_window",
        "output_limit",
        "policy_block",
        "malformed",
        "model_call_budget",
        "turn_timeout",
        "stuck",
    }
)

_CONTEXT_WINDOW_MARKERS = (
    "context_window",
    "context window",
    "context_length",
    "context length",
    "context overflow",
    "maximum context",
    "prompt is too long",
    "prompt too large",
    "input is too long",
    "exceeds the context",
    "token limit",
)
_OUTPUT_LIMIT_MARKERS = (
    "output_limit",
    "max_output_tokens",
    "maximum output tokens",
)
_POLICY_BLOCK_MARKERS = (
    "content_filter",
    "policy_block",
    "prohibited_content",
    "content management policy",
    "model_armor",
    "request blocked",
    "safety filter",
    "blocked by safety",
)
_MALFORMED_MARKERS = (
    "malformed_function_call",
    "malformed_response",
    "unexpected_tool_call",
)
_BUDGET_MARKERS = (
    "model_call_budget",
    "max_model_calls",
    "model-call budget exceeded",
)
_TURN_TIMEOUT_MARKERS = (
    "turn_timeout",
    "turn timeout",
    "turn timed out",
    "turn exceeded",
)

_SETUP_STATUS_CODES = frozenset({401, 402, 403, 422})
_SETUP_MARKERS = (
    "incorrect api key",
    "invalid api key",
    "invalid_api_key",
    "authentication failed",
    "unauthorized",
    "insufficient_quota",
    "billing",
    "unsupported_platform_endpoint",
    "unsupported model for provider",
)

_TRANSIENT_STATUS_CODES = frozenset({408, 409, 429, 500, 502, 503, 504, 529})
_TRANSIENT_MARKERS = (
    "rate limit",
    "rate_limit",
    "ratelimit",
    "resource_exhausted",
    "too many requests",
    "overloaded",
    "bad gateway",
    "badgateway",
    "service unavailable",
    "serviceunavailable",
    "gateway timeout",
    "internal server error",
    "server disconnected",
    "remoteprotocolerror",
    "connection reset",
    "econnreset",
    "econnrefused",
    "epipe",
    "socket hang up",
    "connectionerror",
    "apiconnectionerror",
    "apitimeouterror",
    "readtimeout",
    "connecttimeout",
    "temporarily unavailable",
)
_TRANSIENT_HTTP_CODE_RE = re.compile(
    r"(?:^|(?:http(?:/[0-9.]+)?|status(?:_code)?|code|error)\s*[:=#]?\s*)\b(?:408|429|500|502|503|504|529)\b"
)


def scoreable_termination_reason(error_text: str) -> str | None:
    """Map a provider/agent error message to an upstream MultiVerse scored-failure kind."""
    low = (error_text or "").lower()
    if not low:
        return None
    if any(m in low for m in _BUDGET_MARKERS):
        return "model_call_budget"
    if any(m in low for m in _TURN_TIMEOUT_MARKERS):
        return "turn_timeout"
    if any(m in low for m in _CONTEXT_WINDOW_MARKERS):
        return "context_window"
    if any(m in low for m in _MALFORMED_MARKERS):
        return "malformed"
    if any(m in low for m in _POLICY_BLOCK_MARKERS):
        return "policy_block"
    if any(m in low for m in _OUTPUT_LIMIT_MARKERS):
        return "output_limit"
    return None


def is_setup_infra_error(error_text: str, *, status_code: int | None = None) -> bool:
    if status_code in _SETUP_STATUS_CODES:
        return True
    low = (error_text or "").lower()
    return any(m in low for m in _SETUP_MARKERS)


def is_transient_infra_error(error_text: str, *, status_code: int | None = None) -> bool:
    if scoreable_termination_reason(error_text) is not None:
        return False
    if is_setup_infra_error(error_text, status_code=status_code):
        return False
    if status_code in _TRANSIENT_STATUS_CODES:
        return True
    low = (error_text or "").lower()
    if any(m in low for m in _TRANSIENT_MARKERS):
        return True
    if _TRANSIENT_HTTP_CODE_RE.search(low):
        return True
    # Per-call provider timeout (not agent turn deadline, which matched _TURN_TIMEOUT_MARKERS above).
    if "timed out" in low or "timeout" in low:
        return True
    return False


def classify_harness_error(error_text: str, *, status_code: int | None = None) -> ErrorClass:
    """Classify a harness failure into upstream MultiVerse's 4 disposition buckets."""
    if scoreable_termination_reason(error_text) is not None:
        return "scoreable_model"
    if is_setup_infra_error(error_text, status_code=status_code):
        return "setup_infra"
    if is_transient_infra_error(error_text, status_code=status_code):
        return "transient_infra"
    return "fatal"


class AsyncModelCallWatchdog:
    """Async mid-turn watchdog enforcing the 320 model-call cap and 900s turn deadline.

    Mirrors upstream MultiVerse's `ModelCallWatchdog`: polls `poll_calls()` every
    `poll_interval_seconds`, invokes `abort()` once if `used_calls > max_model_calls`
    or `turn_timeout_seconds` elapses, and lets callers convert the resulting abort
    into a scored-0 `TurnOutcome` (`model_call_budget` or `turn_timeout`) rather than
    a generic transport `RetryableCaseError`.
    """

    def __init__(
        self,
        *,
        label: str,
        poll_calls: Callable[[], int | Awaitable[int]] | None = None,
        abort: Callable[[], Awaitable[Any] | Any] | None = None,
        max_model_calls: int = MAX_MODEL_CALLS_ALLOWED,
        turn_timeout_seconds: float | None = TURN_TIMEOUT_SECONDS,
        poll_interval_seconds: float = 1.0,
    ) -> None:
        self.label = label
        self._poll_calls = poll_calls
        self._abort = abort
        self.max_model_calls = max_model_calls
        self.turn_timeout_seconds = turn_timeout_seconds
        self.poll_interval_seconds = max(poll_interval_seconds, 0.01)

        self.observed_calls: int = 0
        self.tripped_reason: str | None = None
        self.tripped_error: str | None = None
        self._stop_event = asyncio.Event()
        self._task: asyncio.Task[None] | None = None
        self._aborted = False

    @property
    def tripped(self) -> bool:
        return self.tripped_reason is not None

    async def _invoke_abort_once(self) -> None:
        if self._aborted or self._abort is None:
            return
        self._aborted = True
        try:
            res = self._abort()
            if inspect.isawaitable(res):
                await res
        except Exception:  # noqa: BLE001
            pass

    async def _poll_once(self) -> int:
        if self._poll_calls is None:
            return self.observed_calls
        try:
            value = self._poll_calls()
            if inspect.isawaitable(value):
                value = await value
            if isinstance(value, int) and value >= 0:
                self.observed_calls = max(self.observed_calls, value)
        except Exception:  # noqa: BLE001
            pass
        return self.observed_calls

    async def _loop(self) -> None:
        loop = asyncio.get_running_loop()
        started = loop.time()
        while not self._stop_event.is_set():
            used = await self._poll_once()
            if self.max_model_calls > 0 and used > self.max_model_calls:
                self.tripped_reason = "model_call_budget"
                self.tripped_error = (
                    f"{self.label} model-call budget exceeded "
                    f"(budget: {self.max_model_calls}, used: {used})"
                )
                await self._invoke_abort_once()
                return

            if self.turn_timeout_seconds is not None:
                elapsed = loop.time() - started
                if elapsed >= self.turn_timeout_seconds:
                    self.tripped_reason = "turn_timeout"
                    self.tripped_error = (
                        f"{self.label} turn exceeded {self.turn_timeout_seconds:.0f}s timeout"
                    )
                    await self._invoke_abort_once()
                    return

            try:
                await asyncio.wait_for(self._stop_event.wait(), timeout=self.poll_interval_seconds)
            except TimeoutError:
                continue

    async def __aenter__(self) -> AsyncModelCallWatchdog:
        self._task = asyncio.create_task(self._loop(), name=f"mv-watchdog-{self.label}")
        return self

    async def __aexit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self._stop_event.set()
        if self._task is not None:
            self._task.cancel()
            try:
                await self._task
            except asyncio.CancelledError:
                pass
            finally:
                self._task = None

"""Harness-agnostic ST/IF/MT/MTIF episode runner with multi-provider MultiVerse user simulator."""

from __future__ import annotations

import asyncio
import json
import re
from dataclasses import dataclass, field
from datetime import datetime
from typing import Any, Mapping, Protocol

import httpx
from beaker import CaseResult, RetryableCaseError, RolloutRuntime
from openai import APIConnectionError, APITimeoutError, AsyncOpenAI, InternalServerError, RateLimitError

from .data import MultiVerseCaseInput
from .errors import (
    LLM_CALL_TIMEOUT_SECONDS,
    MAX_MODEL_CALLS_ALLOWED,
    SCOREABLE_TERMINATION_REASONS,
    TURN_TIMEOUT_SECONDS,
)
from .models import (
    ModelSelection,
    default_user_simulator_temperature,
    provider_api_key,
    provider_base_url,
    resolve_rollout_model,
    resolve_user_simulator_model,
    supports_temperature,
)
from .runtime import add_multiverse_to_syspath
from .server import MultiVerseServerHandle, encode_json_gz_b64
from .tracing import NormalizedModelCall, replay_trace

DEFAULT_MAX_MT_TURNS = 20
MAX_COMPRESSED_DB_B64_CHARS = 3_500_000

_TRANSIENT_HTTP_STATUSES = frozenset({408, 409, 429, 500, 502, 503, 504, 529})
_WEEKDAYS = ("Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun")
_MONTHS = ("Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec")
_ISO_DATE_RE = re.compile(r"\b(\d{4}-\d{2}-\d{2})(?:[T ](\d{2}:\d{2}(?::\d{2})?))?\b")


@dataclass
class TurnOutcome:
    """Normalized output of one harness turn (which may include many internal tool calls)."""

    response_text: str
    model_calls: list[NormalizedModelCall] = field(default_factory=list)
    termination_reason: str = "completed"
    termination_error: str | None = None
    extra_stats: dict[str, Any] = field(default_factory=dict)

    @classmethod
    def timeout(
        cls,
        error: str,
        *,
        model_calls: list[NormalizedModelCall] | None = None,
        response_text: str = "",
    ) -> TurnOutcome:
        return cls(
            response_text=response_text,
            model_calls=list(model_calls or []),
            termination_reason="turn_timeout",
            termination_error=error[:1000],
        )

    @classmethod
    def budget_exceeded(
        cls,
        error: str,
        *,
        model_calls: list[NormalizedModelCall] | None = None,
        response_text: str = "",
    ) -> TurnOutcome:
        return cls(
            response_text=response_text,
            model_calls=list(model_calls or []),
            termination_reason="model_call_budget",
            termination_error=error[:1000],
        )


class HarnessSession(Protocol):
    """Per-case persistent session implemented by each harness adapter."""

    async def send_turn(self, user_message: str, *, turn_index: int) -> TurnOutcome:
        ...

    async def close(self) -> None:
        ...


def format_js_date_string(dt: datetime) -> str:
    """Match JavaScript `Date.prototype.toDateString()` independently of host locale/TZ."""
    return f"{_WEEKDAYS[dt.weekday()]} {_MONTHS[dt.month - 1]} {dt.day:02d} {dt.year:04d}"


def extract_task_date(task: MultiVerseCaseInput, *, multiverse_root: Any = None) -> str:
    """Extract the task's simulated local date formatted like JS `toDateString()`."""
    raw_vars = task.global_context_variables
    if not raw_vars:
        return ""
    try:
        add_multiverse_to_syspath(multiverse_root)
        from multiverse.tool_server.simulation_time import (
            extract_simulation_local_datetime,
            normalize_simulation_local_datetime,
        )

        sim_dt = extract_simulation_local_datetime(raw_vars)
        if sim_dt is not None:
            normalized = normalize_simulation_local_datetime(sim_dt)
            if normalized is not None:
                return format_js_date_string(datetime.fromisoformat(normalized))
    except Exception:  # noqa: BLE001
        pass

    match = _ISO_DATE_RE.search(str(raw_vars))
    if match:
        try:
            dt = datetime.fromisoformat(match.group(1))
            return format_js_date_string(dt)
        except ValueError:
            return ""
    return ""


def build_multiverse_prompts(
    task: MultiVerseCaseInput,
    *,
    model_name: str,
) -> tuple[str, str]:
    """Compose exact upstream MultiVerse action system prompt and initial user message."""
    add_multiverse_to_syspath()
    from multiverse.execution.prompt_composition import (
        build_action_system_prompt,
        build_user_prompt_with_developer_instruction,
        developer_instruction_in_system,
    )
    from multiverse.execution.prompts import (
        MULTI_TURN_ACTION_INITIAL_USER_PROMPT,
        SINGLE_TURN_ACTION_USER_PROMPT,
        SINGLE_TURN_ACTION_USER_PROMPT_WITH_ADDITIONAL_DATA,
    )

    system_prompt = build_action_system_prompt(
        is_multiturn=task.is_multiturn,
        is_cursor=task.is_cursor,
        model_name=model_name,
        developer_instruction_text=task.developer_instruction_text,
        global_context_variables=task.global_context_variables,
        include_developer_instruction=developer_instruction_in_system(),
    )
    if task.is_multiturn:
        if task.additional_data:
            initial_user = MULTI_TURN_ACTION_INITIAL_USER_PROMPT.format(
                task.query, task.additional_data
            )
        else:
            initial_user = SINGLE_TURN_ACTION_USER_PROMPT.format(query=task.query)
    else:
        if task.additional_data:
            initial_user = SINGLE_TURN_ACTION_USER_PROMPT_WITH_ADDITIONAL_DATA.format(
                query=task.query, additional_data=task.additional_data
            )
        else:
            initial_user = SINGLE_TURN_ACTION_USER_PROMPT.format(query=task.query)

    initial_user = build_user_prompt_with_developer_instruction(
        initial_user, task.developer_instruction_text
    )
    return system_prompt, initial_user


def _build_user_sim_briefing(task: MultiVerseCaseInput) -> str:
    user_goals = [dict(g) for g in (task.user_simulation_metadata.get("user_goals") or [])]
    if user_goals and task.query:
        user_goals[0]["initial_query"] = task.query
    goals_json = json.dumps(user_goals, indent=4, ensure_ascii=False)
    parts = [f"USER GOALS AND HIDDEN INFORMATION:\n{goals_json}"]
    if task.additional_data and str(task.additional_data).strip():
        parts.append(f"ADDITIONAL CONTEXT:\n{task.additional_data}")
    parts.append(f"GLOBAL CONTEXT VARIABLE:\n{task.global_context_variables or ''}")
    return "\n\n".join(parts)


def _flatten_user_sim_dialogue(briefing: str, turns: list[tuple[str, str]]) -> str:
    blocks = []
    for role, text in turns:
        if role == "user":
            blocks.append(f"SIMULATED USER (YOU):\n{text}")
        else:
            blocks.append(f"AGENT RESPONSE:\n{text}")
    return f"{briefing}\n\nCONVERSATION HISTORY:\n" + "\n\n".join(blocks) + "\n\nSIMULATED USER (YOU):"


def _google_native_base_url() -> str:
    raw = provider_base_url("google") or "https://generativelanguage.googleapis.com"
    cleaned = raw.rstrip("/")
    for suffix in ("/v1beta/openai", "/v1/openai", "/v1beta", "/v1"):
        if cleaned.endswith(suffix):
            cleaned = cleaned[: -len(suffix)]
            break
    return cleaned


def _anthropic_native_base_url() -> str:
    raw = provider_base_url("anthropic") or "https://api.anthropic.com"
    cleaned = raw.rstrip("/")
    if cleaned.endswith("/v1"):
        cleaned = cleaned[:-3]
    return cleaned


def _extract_google_response_text(payload: Mapping[str, Any]) -> str:
    candidates = payload.get("candidates")
    if not isinstance(candidates, list) or not candidates:
        return ""
    first = candidates[0]
    if not isinstance(first, Mapping):
        return ""
    content = first.get("content")
    if not isinstance(content, Mapping):
        return ""
    parts = content.get("parts")
    if not isinstance(parts, list):
        return ""
    texts: list[str] = []
    for part in parts:
        if not isinstance(part, Mapping):
            continue
        # Skip thinking parts emitted by Gemini 3.x / 4.x reasoning models.
        if part.get("thought") is True:
            continue
        text = part.get("text")
        if isinstance(text, str) and text:
            texts.append(text)
    return "\n".join(texts).strip()


def _extract_anthropic_response_text(payload: Mapping[str, Any]) -> str:
    content = payload.get("content")
    if not isinstance(content, list):
        return ""
    texts = [
        block["text"]
        for block in content
        if isinstance(block, Mapping) and block.get("type") == "text" and isinstance(block.get("text"), str)
    ]
    return "\n".join(texts).strip()


async def invoke_native_chat_model(
    *,
    selection: ModelSelection,
    system_prompt: str | None,
    user_prompt: str,
    temperature: float | None,
    timeout_seconds: float = 180.0,
    max_attempts: int = 4,
    retryable_error_cls: type[Exception] = RetryableCaseError,
    label: str = "User simulator",
) -> str:
    """Invoke a chat model via its provider's native endpoint (Beaker provider-proxy safe).

    - `google` -> `POST https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent`
    - `anthropic` -> `POST https://api.anthropic.com/v1/messages`
    - `openai` / `openrouter` -> `AsyncOpenAI` `/chat/completions`
    """
    effective_temp = temperature if (temperature is not None and supports_temperature(selection.model_id)) else None
    api_key = provider_api_key(selection.provider) or "beaker-proxy-placeholder"

    if selection.provider == "google":
        url = f"{_google_native_base_url()}/v1beta/models/{selection.model_id}:generateContent"
        body: dict[str, Any] = {
            "contents": [{"role": "user", "parts": [{"text": user_prompt}]}],
        }
        if system_prompt:
            body["systemInstruction"] = {"parts": [{"text": system_prompt}]}
        if effective_temp is not None:
            body["generationConfig"] = {"temperature": effective_temp}
        headers = {
            "Content-Type": "application/json",
            "x-goog-api-key": api_key,
        }
        last_exc: Exception | None = None
        async with httpx.AsyncClient(timeout=httpx.Timeout(timeout_seconds, connect=15.0)) as client:
            for attempt in range(max_attempts):
                try:
                    resp = await client.post(url, headers=headers, json=body)
                except (httpx.TimeoutException, httpx.TransportError) as exc:
                    last_exc = exc
                    await asyncio.sleep(min(2.0 * (2**attempt), 20.0))
                    continue

                if resp.status_code in _TRANSIENT_HTTP_STATUSES:
                    last_exc = RuntimeError(f"HTTP {resp.status_code}: {resp.text[:400]}")
                    await asyncio.sleep(min(2.0 * (2**attempt), 20.0))
                    continue
                if resp.status_code >= 400:
                    raise RuntimeError(
                        f"{label} Google API error HTTP {resp.status_code} "
                        f"(model={selection.canonical}): {resp.text[:600]}"
                    )
                text = _extract_google_response_text(resp.json())
                if text:
                    return text
                last_exc = RuntimeError(f"{label} Google API returned empty text (model={selection.canonical})")
                await asyncio.sleep(min(2.0 * (2**attempt), 20.0))
        raise retryable_error_cls(f"{label} transient Google failure after retries: {last_exc}")

    if selection.provider == "anthropic":
        url = f"{_anthropic_native_base_url()}/v1/messages"
        body = {
            "model": selection.model_id,
            "max_tokens": 4096,
            "messages": [{"role": "user", "content": user_prompt}],
        }
        if system_prompt:
            body["system"] = system_prompt
        if effective_temp is not None:
            body["temperature"] = effective_temp
        headers = {
            "Content-Type": "application/json",
            "x-api-key": api_key,
            "anthropic-version": "2023-06-01",
        }
        last_exc = None
        async with httpx.AsyncClient(timeout=httpx.Timeout(timeout_seconds, connect=15.0)) as client:
            for attempt in range(max_attempts):
                try:
                    resp = await client.post(url, headers=headers, json=body)
                except (httpx.TimeoutException, httpx.TransportError) as exc:
                    last_exc = exc
                    await asyncio.sleep(min(2.0 * (2**attempt), 20.0))
                    continue

                if resp.status_code in _TRANSIENT_HTTP_STATUSES:
                    last_exc = RuntimeError(f"HTTP {resp.status_code}: {resp.text[:400]}")
                    await asyncio.sleep(min(2.0 * (2**attempt), 20.0))
                    continue
                if resp.status_code >= 400:
                    raise RuntimeError(
                        f"{label} Anthropic API error HTTP {resp.status_code} "
                        f"(model={selection.canonical}): {resp.text[:600]}"
                    )
                text = _extract_anthropic_response_text(resp.json())
                if text:
                    return text
                last_exc = RuntimeError(f"{label} Anthropic API returned empty text (model={selection.canonical})")
                await asyncio.sleep(min(2.0 * (2**attempt), 20.0))
        raise retryable_error_cls(f"{label} transient Anthropic failure after retries: {last_exc}")

    # OpenAI / OpenRouter path
    client_kwargs: dict[str, Any] = {
        "api_key": api_key,
        "timeout": timeout_seconds,
    }
    base_url = provider_base_url(selection.provider)
    if base_url:
        client_kwargs["base_url"] = base_url

    messages: list[dict[str, str]] = []
    if system_prompt:
        messages.append({"role": "system", "content": system_prompt})
    messages.append({"role": "user", "content": user_prompt})
    kwargs: dict[str, Any] = {
        "model": selection.model_id,
        "messages": messages,
    }
    if effective_temp is not None:
        kwargs["temperature"] = effective_temp

    last_exc = None
    async with AsyncOpenAI(**client_kwargs) as client:
        for attempt in range(max_attempts):
            try:
                response = await client.chat.completions.create(**kwargs)
                text = (response.choices[0].message.content or "").strip()
                if text:
                    return text
                last_exc = RuntimeError(f"{label} returned empty content (model={selection.canonical})")
            except (RateLimitError, APITimeoutError, APIConnectionError, InternalServerError) as exc:
                last_exc = exc
            await asyncio.sleep(min(2.0 * (2**attempt), 20.0))
    raise retryable_error_cls(f"{label} transient failure after retries: {last_exc}")


async def _invoke_user_simulator(
    *,
    selection: ModelSelection,
    system_prompt: str,
    user_prompt: str,
    temperature: float | None = None,
) -> str:
    resolved_temp = (
        default_user_simulator_temperature(selection.model_id)
        if temperature is None
        else temperature
    )
    return await invoke_native_chat_model(
        selection=selection,
        system_prompt=system_prompt,
        user_prompt=user_prompt,
        temperature=resolved_temp,
        timeout_seconds=180.0,
        max_attempts=4,
        retryable_error_cls=RetryableCaseError,
        label="User simulator",
    )


def _extract_visible_assistant_text(output_message: Mapping[str, Any] | None) -> str:
    """Extract visible assistant narration from output_message without internal reasoning/CoT."""
    if not isinstance(output_message, Mapping):
        return ""
    content = output_message.get("content")
    if isinstance(content, str):
        return content.strip()
    if isinstance(content, list):
        texts: list[str] = []
        for item in content:
            if isinstance(item, str):
                stripped = item.strip()
                if stripped:
                    texts.append(stripped)
            elif isinstance(item, Mapping):
                item_type = str(item.get("type") or "").lower()
                if item_type in ("thinking", "reasoning", "thought") or item.get("thought") is True:
                    continue
                text = item.get("text")
                if isinstance(text, str) and text.strip():
                    texts.append(text.strip())
        return "\n".join(texts).strip()
    return ""


def _serialize_turn_model_calls(model_calls: list[NormalizedModelCall]) -> list[dict[str, Any]]:
    """Preserve per-model-call visible narration alongside its tool calls for execution_trace."""
    serialized: list[dict[str, Any]] = []
    for mc in model_calls:
        serialized.append(
            {
                "text": _extract_visible_assistant_text(mc.output_message),
                "tool_calls": [
                    {
                        "name": tc.name,
                        "arguments": tc.arguments,
                        "call_id": tc.call_id,
                        "output": tc.output,
                    }
                    for tc in mc.tool_calls
                ],
            }
        )
    return serialized


def _append_tool_parts(parts: list[dict[str, Any]], tool_calls: list[Mapping[str, Any]]) -> None:
    for tool in tool_calls:
        parts.append(
            {
                "type": "tool_call",
                "tool_name": tool["name"],
                "arguments": tool["arguments"],
                "tool_call_id": tool.get("call_id"),
            }
        )
        if tool.get("output") is not None:
            parts.append(
                {
                    "type": "tool_result",
                    "tool_name": tool["name"],
                    "tool_call_id": tool.get("call_id"),
                    "output": str(tool["output"])[:4000],
                }
            )


def _build_execution_trace_json(
    *,
    dialogue_turns: list[dict[str, Any]],
    trusted_call_log: list[dict[str, Any]],
) -> str:
    """Build a compact JSON execution trace consumed by the instruction-following verifier."""
    messages: list[dict[str, Any]] = []
    has_any_tool_calls = False
    for turn in dialogue_turns:
        messages.append({"role": "user", "text": turn["user"]})
        parts: list[dict[str, Any]] = []
        final_text = (turn.get("assistant") or "").strip()
        turn_model_calls = turn.get("model_calls")
        if turn_model_calls:
            last_idx = len(turn_model_calls) - 1
            for idx, mc in enumerate(turn_model_calls):
                mc_text = (
                    mc.get("text")
                    if isinstance(mc.get("text"), str)
                    else _extract_visible_assistant_text(mc.get("output_message"))
                )
                mc_text = (mc_text or "").strip()
                if mc_text and not (idx == last_idx and mc_text == final_text):
                    parts.append({"type": "text", "text": mc_text})
                mc_tools = mc.get("tool_calls") or []
                if mc_tools:
                    has_any_tool_calls = True
                    _append_tool_parts(parts, mc_tools)
        else:
            turn_tools = turn.get("tool_calls") or []
            if turn_tools:
                has_any_tool_calls = True
                _append_tool_parts(parts, turn_tools)
        if turn.get("assistant"):
            parts.append({"type": "text", "text": turn["assistant"]})
        messages.append({"role": "assistant", "parts": parts})

    if not has_any_tool_calls and trusted_call_log:
        server_calls = [
            {
                "tool_name": c.get("tool_name") or c.get("name"),
                "arguments": c.get("arguments") or c.get("args"),
                "result": str(c.get("result", c.get("response", "")))[:2000],
            }
            for c in trusted_call_log
        ]
        messages.append({"role": "trusted_server_tool_log", "calls": server_calls})

    return json.dumps({"format": "multiverse.execution_trace.v1", "messages": messages}, indent=2, default=str)


async def _run_single_turn(
    *,
    session: HarnessSession,
    user_message: str,
    turn_index: int,
    remaining_calls: int,
    turn_timeout_seconds: float,
) -> TurnOutcome:
    if hasattr(session, "remaining_model_calls"):
        setattr(session, "remaining_model_calls", max(1, remaining_calls))
    outer_timeout = turn_timeout_seconds + 30.0
    try:
        return await asyncio.wait_for(
            session.send_turn(user_message, turn_index=turn_index),
            timeout=outer_timeout,
        )
    except TimeoutError:
        return TurnOutcome.timeout(
            f"Agent turn {turn_index} exceeded outer {turn_timeout_seconds:.0f}s deadline"
        )


async def run_multiverse_episode(
    *,
    task: MultiVerseCaseInput,
    server: MultiVerseServerHandle,
    session: HarnessSession,
    runtime: RolloutRuntime,
    harness_name: str,
    extra: Mapping[str, Any] | None = None,
    max_mt_turns: int = DEFAULT_MAX_MT_TURNS,
    max_model_calls: int = MAX_MODEL_CALLS_ALLOWED,
    turn_timeout_seconds: float = TURN_TIMEOUT_SECONDS,
) -> CaseResult:
    """Execute one ST/IF/MT/MTIF MultiVerse task against a live harness session."""
    add_multiverse_to_syspath(server.multiverse_root)
    from multiverse.execution.prompts import (
        MULTI_TURN_ACTION_FOLLOWUP_USER_PROMPT,
        USER_GOALS_USER_SIMULATOR_SYSTEM_PROMPT,
    )

    rollout_selection = resolve_rollout_model(runtime.model, extra=extra)
    user_sim_selection = resolve_user_simulator_model(extra=extra)
    raw_user_sim_temp = (extra or {}).get("user_simulator_temperature")
    user_sim_temp = float(raw_user_sim_temp) if isinstance(raw_user_sim_temp, (int, float)) else None
    system_prompt, initial_user_prompt = build_multiverse_prompts(
        task, model_name=rollout_selection.model_id
    )

    all_model_calls: list[NormalizedModelCall] = []
    dialogue_turns: list[dict[str, Any]] = []
    final_response = ""
    termination_reason = "completed"
    termination_error: str | None = None
    total_rollout_ms = 0.0
    total_model_calls = 0

    loop = asyncio.get_running_loop()

    with runtime.trace.stage(
        f"multiverse.{harness_name}",
        inputs={
            "task_id": task.task_id,
            "setting": task.setting,
            "harness": harness_name,
            "model": rollout_selection.canonical,
            "user_simulator_model": user_sim_selection.canonical,
            "services": task.available_services,
        },
    ) as stage:
        if not task.is_multiturn:
            t0 = loop.time()
            outcome = await _run_single_turn(
                session=session,
                user_message=initial_user_prompt,
                turn_index=0,
                remaining_calls=max_model_calls,
                turn_timeout_seconds=turn_timeout_seconds,
            )
            total_rollout_ms += (loop.time() - t0) * 1000.0
            all_model_calls.extend(outcome.model_calls)
            total_model_calls += max(len(outcome.model_calls), 1)
            final_response = outcome.response_text
            termination_reason = outcome.termination_reason
            termination_error = outcome.termination_error
            if total_model_calls > max_model_calls and termination_reason == "completed":
                termination_reason = "model_call_budget"
                termination_error = (
                    f"{harness_name} exceeded MAX_MODEL_CALLS_ALLOWED "
                    f"({max_model_calls}): used {total_model_calls}"
                )
            dialogue_turns.append(
                {
                    "user": initial_user_prompt,
                    "assistant": outcome.response_text,
                    "model_calls": _serialize_turn_model_calls(outcome.model_calls),
                    "tool_calls": [
                        {
                            "name": tc.name,
                            "arguments": tc.arguments,
                            "call_id": tc.call_id,
                            "output": tc.output,
                        }
                        for mc in outcome.model_calls
                        for tc in mc.tool_calls
                    ],
                }
            )
        else:
            briefing = _build_user_sim_briefing(task)
            user_sim_turns: list[tuple[str, str]] = [("user", task.query)]
            next_user_msg = initial_user_prompt

            for turn_idx in range(max_mt_turns):
                if total_model_calls >= max_model_calls:
                    termination_reason = "model_call_budget"
                    termination_error = (
                        f"{harness_name} reached MAX_MODEL_CALLS_ALLOWED "
                        f"({max_model_calls}) before turn {turn_idx}"
                    )
                    break

                t0 = loop.time()
                outcome = await _run_single_turn(
                    session=session,
                    user_message=next_user_msg,
                    turn_index=turn_idx,
                    remaining_calls=max_model_calls - total_model_calls,
                    turn_timeout_seconds=turn_timeout_seconds,
                )
                total_rollout_ms += (loop.time() - t0) * 1000.0

                all_model_calls.extend(outcome.model_calls)
                total_model_calls += max(len(outcome.model_calls), 1)
                final_response = outcome.response_text
                termination_reason = outcome.termination_reason
                termination_error = outcome.termination_error
                dialogue_turns.append(
                    {
                        "user": next_user_msg,
                        "assistant": outcome.response_text,
                        "model_calls": _serialize_turn_model_calls(outcome.model_calls),
                        "tool_calls": [
                            {
                                "name": tc.name,
                                "arguments": tc.arguments,
                                "call_id": tc.call_id,
                                "output": tc.output,
                            }
                            for mc in outcome.model_calls
                            for tc in mc.tool_calls
                        ],
                    }
                )
                if total_model_calls > max_model_calls and termination_reason == "completed":
                    termination_reason = "model_call_budget"
                    termination_error = (
                        f"{harness_name} exceeded MAX_MODEL_CALLS_ALLOWED "
                        f"({max_model_calls}): used {total_model_calls}"
                    )
                    break
                if termination_reason != "completed":
                    break

                # Query reticent user simulator (strictly outside candidate trace & rollout timer)
                user_sim_turns.append(("agent", outcome.response_text or "(empty response)"))
                flattened = _flatten_user_sim_dialogue(briefing, user_sim_turns)
                sim_reply = await _invoke_user_simulator(
                    selection=user_sim_selection,
                    system_prompt=USER_GOALS_USER_SIMULATOR_SYSTEM_PROMPT,
                    user_prompt=flattened,
                    temperature=user_sim_temp,
                )
                if not sim_reply or "</completed>" in sim_reply:
                    break
                user_sim_turns.append(("user", sim_reply))
                next_user_msg = MULTI_TURN_ACTION_FOLLOWUP_USER_PROMPT.format(sim_reply)

        final_db_state = await server.fetch_db_state()
        call_log = await server.fetch_call_log()
        db_diff = server.compute_db_diff(final_db_state)

        replay_trace(runtime.trace, all_model_calls, trusted_call_log=call_log)

        execution_trace = _build_execution_trace_json(
            dialogue_turns=dialogue_turns,
            trusted_call_log=call_log,
        )
        verifier_votes = int((extra or {}).get("verifier_votes", 1))

        output = {
            "task_id": task.task_id,
            "setting": task.setting,
            "harness": harness_name,
            "model": rollout_selection.canonical,
            "user_simulator_model": user_sim_selection.canonical,
            "final_response": final_response[:32000],
            "turns": len(dialogue_turns),
            "num_model_calls": total_model_calls,
            "num_tool_calls": len(call_log),
            "termination_reason": termination_reason,
            "termination_error": termination_error,
            "db_diff": db_diff,
            "execution_trace": execution_trace[:120000],
            "verifier_votes": verifier_votes,
        }
        stage.output(
            {
                "turns": len(dialogue_turns),
                "num_model_calls": total_model_calls,
                "num_tool_calls": len(call_log),
                "termination_reason": termination_reason,
            }
        )

        context: dict[str, Any] = {
            "beaker_rollout_duration_ms": max(total_rollout_ms, 0.1),
            "system_prompt_chars": len(system_prompt),
        }
        init_gz = encode_json_gz_b64(server.initial_db_state)
        final_gz = encode_json_gz_b64(final_db_state)
        if len(init_gz) + len(final_gz) <= MAX_COMPRESSED_DB_B64_CHARS:
            context["initial_db_state_gz_b64"] = init_gz
            context["final_db_state_gz_b64"] = final_gz

        return CaseResult(
            output=output,
            output_kind="record",
            context=context,
        )


__all__ = [
    "DEFAULT_MAX_MT_TURNS",
    "HarnessSession",
    "LLM_CALL_TIMEOUT_SECONDS",
    "MAX_MODEL_CALLS_ALLOWED",
    "SCOREABLE_TERMINATION_REASONS",
    "TURN_TIMEOUT_SECONDS",
    "TurnOutcome",
    "build_multiverse_prompts",
    "extract_task_date",
    "format_js_date_string",
    "invoke_native_chat_model",
    "run_multiverse_episode",
]

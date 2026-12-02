"""Harness-agnostic ST/IF/MT/MTIF episode runner with MultiVerse user simulator."""

from __future__ import annotations

import asyncio
import json
import os
from dataclasses import dataclass, field
from typing import Any, Mapping, Protocol

from beaker import CaseResult, RetryableCaseError, RolloutRuntime
from openai import APIConnectionError, APITimeoutError, AsyncOpenAI, InternalServerError, RateLimitError

from .data import MultiVerseCaseInput
from .models import (
    ModelSelection,
    is_gpt6_model,
    provider_api_key,
    provider_base_url,
    resolve_rollout_model,
    resolve_user_simulator_model,
)
from .runtime import add_multiverse_to_syspath
from .server import MultiVerseServerHandle, encode_json_gz_b64
from .tracing import NormalizedModelCall, replay_trace

MAX_MODEL_CALLS_ALLOWED = 320
DEFAULT_MAX_MT_TURNS = 20
MAX_COMPRESSED_DB_B64_CHARS = 3_500_000


@dataclass
class TurnOutcome:
    """Normalized output of one harness turn (which may include many internal tool calls)."""

    response_text: str
    model_calls: list[NormalizedModelCall] = field(default_factory=list)
    termination_reason: str = "completed"
    termination_error: str | None = None
    extra_stats: dict[str, Any] = field(default_factory=dict)


class HarnessSession(Protocol):
    """Per-case persistent session implemented by each harness adapter."""

    async def send_turn(self, user_message: str, *, turn_index: int) -> TurnOutcome:
        ...

    async def close(self) -> None:
        ...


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


def _make_user_sim_client(selection: ModelSelection) -> tuple[AsyncOpenAI, str]:
    api_key = provider_api_key(selection.provider)
    base_url = provider_base_url(selection.provider)
    # In hosted Beaker runs, automatic provider routing proxies standard hosts even
    # when no customer provider key is stored; AsyncOpenAI still requires a non-empty token.
    client_kwargs: dict[str, Any] = {
        "api_key": api_key or os.environ.get("OPENAI_API_KEY") or "beaker-proxy-placeholder",
        "timeout": 180.0,
    }
    if base_url:
        client_kwargs["base_url"] = base_url
    return AsyncOpenAI(**client_kwargs), selection.model_id


async def _invoke_user_simulator(
    *,
    selection: ModelSelection,
    system_prompt: str,
    user_prompt: str,
) -> str:
    client, model_id = _make_user_sim_client(selection)
    kwargs: dict[str, Any] = {
        "model": model_id,
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ],
    }
    if not is_gpt6_model(model_id):
        kwargs["temperature"] = 0.0

    last_exc: Exception | None = None
    async with client:
        for attempt in range(4):
            try:
                response = await client.chat.completions.create(**kwargs)
                return (response.choices[0].message.content or "").strip()
            except (RateLimitError, APITimeoutError, APIConnectionError, InternalServerError) as exc:
                last_exc = exc
                await asyncio.sleep(min(2.0 * (2**attempt), 20.0))
    raise RetryableCaseError(f"User simulator transient failure after retries: {last_exc}")


def _build_execution_trace_json(
    *,
    dialogue_turns: list[dict[str, Any]],
    trusted_call_log: list[dict[str, Any]],
) -> str:
    """Build a compact JSON execution trace consumed by the instruction-following verifier."""
    messages: list[dict[str, Any]] = []
    for turn in dialogue_turns:
        messages.append({"role": "user", "text": turn["user"]})
        parts: list[dict[str, Any]] = []
        for tool in turn.get("tool_calls", []):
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
        if turn.get("assistant"):
            parts.append({"type": "text", "text": turn["assistant"]})
        messages.append({"role": "assistant", "parts": parts})

    if not any(turn.get("tool_calls") for turn in dialogue_turns) and trusted_call_log:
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


async def run_multiverse_episode(
    *,
    task: MultiVerseCaseInput,
    server: MultiVerseServerHandle,
    session: HarnessSession,
    runtime: RolloutRuntime,
    harness_name: str,
    extra: Mapping[str, Any] | None = None,
    max_mt_turns: int = DEFAULT_MAX_MT_TURNS,
) -> CaseResult:
    """Execute one ST/IF/MT/MTIF MultiVerse task against a live harness session."""
    add_multiverse_to_syspath(server.multiverse_root)
    from multiverse.execution.prompts import (
        MULTI_TURN_ACTION_FOLLOWUP_USER_PROMPT,
        USER_GOALS_USER_SIMULATOR_SYSTEM_PROMPT,
    )

    rollout_selection = resolve_rollout_model(runtime.model, extra=extra)
    user_sim_selection = resolve_user_simulator_model(extra=extra)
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
            "services": task.available_services,
        },
    ) as stage:
        if not task.is_multiturn:
            t0 = loop.time()
            outcome = await session.send_turn(initial_user_prompt, turn_index=0)
            total_rollout_ms += (loop.time() - t0) * 1000.0
            all_model_calls.extend(outcome.model_calls)
            total_model_calls += max(len(outcome.model_calls), 1)
            final_response = outcome.response_text
            termination_reason = outcome.termination_reason
            termination_error = outcome.termination_error
            dialogue_turns.append(
                {
                    "user": initial_user_prompt,
                    "assistant": outcome.response_text,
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
                if total_model_calls >= MAX_MODEL_CALLS_ALLOWED:
                    termination_reason = "max_model_calls_exceeded"
                    break

                t0 = loop.time()
                outcome = await session.send_turn(next_user_msg, turn_index=turn_idx)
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
                if outcome.termination_reason != "completed":
                    break

                # Query reticent user simulator (strictly outside candidate trace & rollout timer)
                user_sim_turns.append(("agent", outcome.response_text or "(empty response)"))
                flattened = _flatten_user_sim_dialogue(briefing, user_sim_turns)
                sim_reply = await _invoke_user_simulator(
                    selection=user_sim_selection,
                    system_prompt=USER_GOALS_USER_SIMULATOR_SYSTEM_PROMPT,
                    user_prompt=flattened,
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

"""Replay normalized harness model and tool spans into Beaker's runtime.trace."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from beaker.tracing import Trace


@dataclass
class NormalizedToolCall:
    name: str
    arguments: Any = field(default_factory=dict)
    call_id: str | None = None
    output: Any = None
    is_error: bool = False
    duration_ms: float | None = None


@dataclass
class NormalizedModelCall:
    provider: str
    model: str
    input_messages: list[dict[str, Any]] = field(default_factory=list)
    output_message: dict[str, Any] = field(default_factory=dict)
    input_tokens: int = 0
    output_tokens: int = 0
    cached_input_tokens: int = 0
    cache_write_input_tokens: int = 0
    duration_ms: float | None = None
    tool_calls: list[NormalizedToolCall] = field(default_factory=list)


def replay_trace(
    trace: Trace,
    model_calls: list[NormalizedModelCall],
    *,
    trusted_call_log: list[dict[str, Any]] | None = None,
) -> None:
    """Emit Beaker model_call and tool_call spans for a candidate harness rollout.

    If a harness does not report individual tool outputs natively, falls back to
    the trusted MultiVerse server call_log so Beaker sees actual tool executions.
    """
    any_native_tools = any(call.tool_calls for call in model_calls)
    for model_call in model_calls:
        with trace.model_call(
            operation="chat",
            provider=model_call.provider,
            model=model_call.model,
            input_messages=model_call.input_messages,
        ) as span:
            span.output(model_call.output_message)
            if (
                model_call.input_tokens
                or model_call.output_tokens
                or model_call.cached_input_tokens
                or model_call.cache_write_input_tokens
            ):
                usage_kwargs: dict[str, int] = {
                    "input_tokens": int(model_call.input_tokens),
                    "output_tokens": int(model_call.output_tokens),
                }
                if model_call.cached_input_tokens:
                    usage_kwargs["cached_input_tokens"] = int(model_call.cached_input_tokens)
                if model_call.cache_write_input_tokens:
                    usage_kwargs["cache_write_input_tokens"] = int(
                        model_call.cache_write_input_tokens
                    )
                span.usage(**usage_kwargs)
            if model_call.duration_ms is not None:
                span.attribute("harness.duration_ms", float(model_call.duration_ms))

        for tool in model_call.tool_calls:
            with trace.tool_call(
                tool.name,
                arguments=tool.arguments,
                call_id=tool.call_id,
            ) as tool_span:
                tool_span.output(tool.output)
                if tool.is_error:
                    tool_span.attribute("tool.is_error", True)
                if tool.duration_ms is not None:
                    tool_span.attribute("tool.duration_ms", float(tool.duration_ms))

    if not any_native_tools and trusted_call_log:
        for idx, entry in enumerate(trusted_call_log):
            tool_name = str(
                entry.get("tool_name")
                or entry.get("name")
                or f"{entry.get('toolset', 'multiverse')}.{entry.get('tool', 'unknown')}"
            )
            call_id = str(entry.get("call_id") or entry.get("id") or f"trusted-{idx}")
            args = entry.get("arguments") or entry.get("args") or {}
            out = entry.get("result") if "result" in entry else entry.get("response")
            with trace.tool_call(tool_name, arguments=args, call_id=call_id) as tool_span:
                tool_span.output(out)
                if entry.get("error"):
                    tool_span.attribute("tool.is_error", True)

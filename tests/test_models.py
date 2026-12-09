"""Unit tests for beaker_multiverse.models."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from beaker_multiverse.models import (
    DEFAULT_MODEL,
    DEFAULT_SCORER_MODEL,
    DEFAULT_USER_SIMULATOR_MODEL,
    ModelSelection,
    build_multiverse_model_policy,
    build_opencode_model_options,
    build_openhands_llm_config,
    default_user_simulator_temperature,
    default_verifier_temperature,
    multiverse_model_policy_json,
    parse_model_spec,
    provider_base_url,
    resolve_model_capabilities,
    resolve_rollout_model,
    resolve_user_simulator_model,
    supports_temperature,
)


def test_defaults_and_resolution():
    assert DEFAULT_MODEL == "openai:gpt-6-luna"
    assert DEFAULT_SCORER_MODEL == "google:gemini-3.1-pro-preview"
    assert DEFAULT_USER_SIMULATOR_MODEL == "google:gemini-3.6-flash"

    us = resolve_user_simulator_model()
    assert us == ModelSelection(provider="google", model_id="gemini-3.6-flash")
    assert us.canonical == "google:gemini-3.6-flash"

    us_override = resolve_user_simulator_model(extra={"user_simulator_model": "gemini:gemini-3.8-flash"})
    assert us_override == ModelSelection(provider="google", model_id="gemini-3.8-flash")

    rollout = resolve_rollout_model("anthropic:claude-opus-5-5", extra={"agent_model": "openai:gpt-6-luna"})
    assert rollout == ModelSelection(provider="anthropic", model_id="claude-opus-5-5")


@pytest.mark.parametrize(
    ("model_id", "expected"),
    [
        ("gpt-6-luna", False),
        ("gpt-6-astra", False),
        ("gpt-6.1-sol", False),
        ("gpt-5.4", False),
        ("o3-mini", False),
        ("gemini-4-argon", False),
        ("gemini-4-carbon", False),
        ("claude-opus-5-5", False),
        ("claude-sonnet-5-5", False),
        ("claude-fable-5-1", False),
        ("claude-opus-4-7", False),
        ("claude-opus-4-8", False),
        ("moonshotai/kimi-k3", False),
        ("kimi-k3.1-pro", False),
        ("gemini-3.6-flash", True),
        ("gemini-3.8-flash", True),
        ("gemini-3.5-flash-lite", True),
        ("gemini-3.1-pro-preview", True),
        ("claude-sonnet-4-6", True),
        ("gpt-4.1", True),
    ],
)
def test_supports_temperature(model_id: str, expected: bool):
    assert supports_temperature(model_id) is expected


def test_default_temperatures():
    assert default_user_simulator_temperature("gemini-3.6-flash") == 1.0
    assert default_user_simulator_temperature("gemini-3.8-flash") == 1.0
    assert default_user_simulator_temperature("gemini-4-argon") is None
    assert default_user_simulator_temperature("gpt-6-luna") is None
    assert default_user_simulator_temperature("gpt-4.1") == 0.0

    assert default_verifier_temperature("gemini-3.1-pro-preview") == 1.0
    assert default_verifier_temperature("gemini-3.6-flash") == 1.0
    assert default_verifier_temperature("gemini-4-argon") is None
    assert default_verifier_temperature("gpt-6-luna") is None
    assert default_verifier_temperature("claude-opus-5-5") is None
    assert default_verifier_temperature("claude-opus-4-7") is None
    assert default_verifier_temperature("gpt-4.1") == 0.0


def test_provider_base_url_uses_native_defaults():
    clean_env: dict[str, str] = {}
    assert provider_base_url("openai", clean_env) is None
    assert provider_base_url("google", clean_env) is None
    assert provider_base_url("anthropic", clean_env) is None
    assert provider_base_url("openrouter", clean_env) == "https://openrouter.ai/api/v1"

    override_env = {
        "OPENAI_BASE_URL": "https://proxy.example/v1/",
        "GEMINI_BASE_URL": "https://gemini-proxy.example/",
        "ANTHROPIC_BASE_URL": "https://anthropic-proxy.example/",
    }
    assert provider_base_url("openai", override_env) == "https://proxy.example/v1"
    assert provider_base_url("google", override_env) == "https://gemini-proxy.example"
    assert provider_base_url("anthropic", override_env) == "https://anthropic-proxy.example"


def test_gpt6_luna_capabilities_and_registry_lookup(tmp_path: Path):
    luna = parse_model_spec("openai:gpt-6-luna")
    caps = resolve_model_capabilities(luna)
    assert caps.context_window == 1_050_000
    assert caps.max_output_tokens == 128_000
    assert caps.max_input_tokens == 922_000
    assert caps.supports_sampling is False
    assert caps.thinking_efforts == ("low", "medium", "high", "xhigh", "max")

    # Verify upstream registry JSON lookup takes precedence when present
    cfg_dir = tmp_path / "multiverse" / "model_registry" / "configs"
    cfg_dir.mkdir(parents=True)
    (cfg_dir / "custom-model.json").write_text(
        json.dumps(
            {
                "name": "custom-model",
                "provider": "openai",
                "whole_toolset_discovery": True,
                "capabilities": {
                    "context_window": 500_000,
                    "max_input_tokens": 400_000,
                    "max_output_tokens": 64_000,
                    "supports_sampling": False,
                    "thinking_efforts": ["low", "high"],
                },
            }
        ),
        encoding="utf-8",
    )
    custom = resolve_model_capabilities(parse_model_spec("openai:custom-model"), multiverse_root=tmp_path)
    assert custom.context_window == 500_000
    assert custom.max_input_tokens == 400_000
    assert custom.max_output_tokens == 64_000
    assert custom.supports_sampling is False
    assert custom.thinking_efforts == ("low", "high")
    assert custom.whole_toolset_discovery is True


def test_model_policy_builder_and_harness_configs():
    luna = parse_model_spec("openai:gpt-6-luna")
    policy = build_multiverse_model_policy(luna, harness="openclaw")
    assert policy["version"] == 1
    entry = policy["models"]["gpt-6-luna"]
    assert entry["provider"] == "openai"
    assert entry["supportsSampling"] is False
    assert entry["contextWindow"] == 1_050_000
    assert entry["maxTokens"] == 128_000
    assert entry["thinkingLevel"] == "high"
    assert "requestTemperature" not in entry
    assert entry["smallOptions"]["reasoningEffort"] == "low"

    raw = multiverse_model_policy_json(luna, harness="opencode")
    parsed = json.loads(raw)
    assert parsed["version"] == 1
    assert "thinkingLevel" not in parsed["models"]["gpt-6-luna"]

    oh_openai = build_openhands_llm_config(luna)
    assert oh_openai["api_mode"] == "responses"
    assert oh_openai["reasoning_effort"] == "high"
    assert oh_openai["temperature"] is None
    assert oh_openai["drop_params"] is True
    assert oh_openai["max_input_tokens"] == 922_000
    assert oh_openai["max_output_tokens"] == 128_000
    assert oh_openai["capability_overrides"]["supports_responses_api"] is True
    assert oh_openai["capability_overrides"]["supports_reasoning_effort"] is True

    oh_claude = build_openhands_llm_config(parse_model_spec("anthropic:claude-opus-5-5"))
    assert oh_claude["reasoning_effort"] is None
    assert oh_claude["extended_thinking_budget"] == 0
    assert oh_claude["litellm_extra_body"]["thinking"]["type"] == "adaptive"
    assert oh_claude["litellm_extra_body"]["output_config"]["effort"] == "high"

    assert build_opencode_model_options(luna) == {"reasoningEffort": "high"}
    assert build_opencode_model_options(parse_model_spec("google:gemini-3.6-flash")) == {
        "thinkingConfig": {"thinkingLevel": "high", "includeThoughts": True}
    }
    assert build_opencode_model_options(parse_model_spec("anthropic:claude-opus-5-5")) == {
        "thinking": {"type": "adaptive", "display": "summarized"},
        "effort": "high",
    }
    assert build_opencode_model_options(parse_model_spec("openrouter:deepseek/deepseek-v4.1-flash")) == {
        "reasoning": {"effort": "high"}
    }

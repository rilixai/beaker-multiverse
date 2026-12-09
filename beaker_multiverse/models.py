"""Model selection, provider normalization, capability resolution, and harness model policy."""

from __future__ import annotations

import json
import os
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping

from .runtime import add_multiverse_to_syspath

DEFAULT_MODEL = "openai:gpt-6-luna"
DEFAULT_USER_SIMULATOR_MODEL = "google:gemini-3.6-flash"
DEFAULT_SCORER_MODEL = "google:gemini-3.1-pro-preview"
DEFAULT_THINKING_LEVEL = "high"

PROVIDER_ENV_KEYS: dict[str, tuple[str, ...]] = {
    "openai": ("OPENAI_API_KEY",),
    "anthropic": ("ANTHROPIC_API_KEY",),
    "google": ("GEMINI_API_KEY", "GOOGLE_API_KEY"),
    "openrouter": ("OPENROUTER_API_KEY",),
}

PROVIDER_BASE_URL_ENV_KEYS: dict[str, tuple[str, ...]] = {
    "openai": ("OPENAI_BASE_URL",),
    "anthropic": ("ANTHROPIC_BASE_URL",),
    "google": ("GEMINI_BASE_URL", "GOOGLE_GEMINI_BASE_URL"),
    "openrouter": ("OPENROUTER_BASE_URL",),
}

PROVIDER_ALIASES: dict[str, str] = {
    "openai": "openai",
    "anthropic": "anthropic",
    "google": "google",
    "gemini": "google",
    "openrouter": "openrouter",
}

_CLAUDE_5_RE = re.compile(r"^claude-(?:sonnet|opus|haiku|fable|mythos)-5(?:$|[.-])")
_CLAUDE_4_7_PLUS_RE = re.compile(r"^claude-opus-4-[789](?:$|[.-])")
_CLAUDE_ADAPTIVE_RE = re.compile(r"^claude-(?:sonnet|opus|haiku|fable|mythos)-(?:4-[6789]|5)(?:$|[.-])")


@dataclass(frozen=True)
class ModelSelection:
    """Canonical provider + model_id pair used across all 4 harnesses."""

    provider: str
    model_id: str

    @property
    def canonical(self) -> str:
        return f"{self.provider}:{self.model_id}"

    @property
    def slash_ref(self) -> str:
        return f"{self.provider}/{self.model_id}"

    @property
    def bare_id(self) -> str:
        return self.model_id.rsplit("/", 1)[-1].strip().lower()

    @property
    def litellm_model(self) -> str:
        if self.provider == "google":
            return f"gemini/{self.model_id}"
        if self.provider == "openrouter":
            return f"openrouter/{self.model_id}"
        return f"{self.provider}/{self.model_id}"


@dataclass(frozen=True)
class ModelCapabilities:
    context_window: int
    max_output_tokens: int
    max_input_tokens: int | None = None
    supports_sampling: bool = True
    supports_thinking: bool = True
    thinking_efforts: tuple[str, ...] = ("low", "medium", "high")
    adaptive_thinking: str | None = None
    whole_toolset_discovery: bool = False

    @property
    def effective_max_input_tokens(self) -> int:
        if self.max_input_tokens is not None:
            return self.max_input_tokens
        return max(self.context_window - self.max_output_tokens, self.context_window // 2)


def _bare_lower(model_id: str) -> str:
    return model_id.strip().lower().split("/")[-1].split(":")[-1]


def parse_model_spec(spec: str) -> ModelSelection:
    raw = spec.strip()
    if not raw:
        raise ValueError("Model specification must be a nonempty string")
    if ":" in raw:
        prefix, _, rest = raw.partition(":")
        provider = PROVIDER_ALIASES.get(prefix.strip().lower())
        if provider is None:
            raise ValueError(f"Unsupported model provider {prefix!r} in {spec!r}")
        model_id = rest.strip()
    elif "/" in raw:
        prefix, _, rest = raw.partition("/")
        provider = PROVIDER_ALIASES.get(prefix.strip().lower())
        if provider is not None:
            model_id = rest.strip()
        else:
            provider = "openrouter"
            model_id = raw
    else:
        provider = "openai"
        model_id = raw
    if not model_id:
        raise ValueError(f"Missing model ID in {spec!r}")
    return ModelSelection(provider=provider, model_id=model_id)


def resolve_rollout_model(
    runtime_model: str | None,
    *,
    extra: Mapping[str, Any] | None = None,
    default: str = DEFAULT_MODEL,
) -> ModelSelection:
    """Resolve the agent rollout model from Beaker runtime.model, launch extra, or default."""
    if runtime_model and runtime_model.strip():
        return parse_model_spec(runtime_model)
    if extra:
        configured = extra.get("agent_model")
        if isinstance(configured, str) and configured.strip():
            return parse_model_spec(configured)
    return parse_model_spec(default)


def resolve_user_simulator_model(
    extra: Mapping[str, Any] | None = None,
    *,
    default: str = DEFAULT_USER_SIMULATOR_MODEL,
) -> ModelSelection:
    if extra:
        configured = extra.get("user_simulator_model")
        if isinstance(configured, str) and configured.strip():
            return parse_model_spec(configured)
    return parse_model_spec(default)


def is_gpt6_model(model_id: str) -> bool:
    """OpenAI reasoning / GPT-5 / GPT-6 models reject explicit temperature."""
    bare = _bare_lower(model_id)
    return bare.startswith("gpt-6") or bare.startswith("gpt-5") or bare.startswith(("o1", "o3", "o4"))


def supports_temperature(model_id: str) -> bool:
    """Return False for model families that reject explicit temperature (Beaker NO_TEMPERATURE)."""
    bare = _bare_lower(model_id)
    if is_gpt6_model(bare):
        return False
    if bare.startswith("gemini-4") or bare.startswith("kimi-k3"):
        return False
    if _CLAUDE_5_RE.match(bare) or _CLAUDE_4_7_PLUS_RE.match(bare):
        return False
    return True


def default_user_simulator_temperature(model_id: str) -> float | None:
    """Upstream MultiVerse runs Gemini Flash user simulator at temperature=1.0."""
    if not supports_temperature(model_id):
        return None
    bare = _bare_lower(model_id)
    if bare.startswith("gemini"):
        return 1.0
    return 0.0


def default_verifier_temperature(model_id: str) -> float | None:
    """Match upstream MultiVerse (Gemini 3.x verifier temp=1.0) while respecting NO_TEMPERATURE."""
    if not supports_temperature(model_id):
        return None
    bare = _bare_lower(model_id)
    if bare.startswith("gemini-3"):
        return 1.0
    return 0.0


def resolve_model_capabilities(
    selection: ModelSelection,
    multiverse_root: Path | None = None,
) -> ModelCapabilities:
    """Resolve unified context window, output cap, sampling, and thinking metadata."""
    if multiverse_root is not None:
        configs_dir = multiverse_root / "multiverse" / "model_registry" / "configs"
        if configs_dir.is_dir():
            for path in sorted(configs_dir.glob("*.json")):
                if path.name.startswith("_"):
                    continue
                try:
                    data = json.loads(path.read_text(encoding="utf-8"))
                except (OSError, json.JSONDecodeError):
                    continue
                if data.get("model_id") == selection.model_id or data.get("name") == selection.model_id:
                    caps = data.get("capabilities") or {}
                    ctx = caps.get("context_window")
                    out = caps.get("max_output_tokens")
                    if isinstance(ctx, int) and isinstance(out, int):
                        max_in = caps.get("max_input_tokens")
                        efforts = caps.get("thinking_efforts")
                        adaptive: str | None = None
                        if caps.get("adaptive_thinking_required"):
                            adaptive = "required"
                        elif caps.get("adaptive_thinking_supported"):
                            adaptive = "supported"
                        return ModelCapabilities(
                            context_window=ctx,
                            max_output_tokens=out,
                            max_input_tokens=max_in if isinstance(max_in, int) else None,
                            supports_sampling=bool(caps.get("supports_sampling", supports_temperature(selection.model_id))),
                            supports_thinking=bool(caps.get("supports_thinking", True)),
                            thinking_efforts=tuple(efforts) if isinstance(efforts, list) and efforts else ("low", "medium", "high"),
                            adaptive_thinking=adaptive,
                            whole_toolset_discovery=bool(data.get("whole_toolset_discovery", False)),
                        )

    bare = selection.bare_id
    temp_ok = supports_temperature(bare)

    if bare.startswith("gpt-6"):
        # Align with Beaker catalog & MultiVerse GPT-6 family (gpt-6-luna / gpt-6-astra / gpt-6.1-sol).
        return ModelCapabilities(
            context_window=1_050_000,
            max_output_tokens=128_000,
            max_input_tokens=922_000,
            supports_sampling=False,
            supports_thinking=True,
            thinking_efforts=("low", "medium", "high", "xhigh", "max"),
            whole_toolset_discovery=True,
        )
    if bare.startswith("gpt-5"):
        return ModelCapabilities(
            context_window=400_000,
            max_output_tokens=128_000,
            max_input_tokens=272_000,
            supports_sampling=False,
            supports_thinking=True,
            thinking_efforts=("low", "medium", "high", "xhigh"),
        )
    if bare.startswith(("o1", "o3", "o4")):
        return ModelCapabilities(
            context_window=200_000,
            max_output_tokens=100_000,
            supports_sampling=False,
            supports_thinking=True,
            thinking_efforts=("low", "medium", "high"),
        )
    if "gemini" in bare:
        efforts = ("minimal", "low", "medium", "high") if "3.6-flash" in bare or "3.5-flash-lite" in bare else ("low", "medium", "high")
        return ModelCapabilities(
            context_window=1_048_576,
            max_output_tokens=65_536,
            supports_sampling=temp_ok,
            supports_thinking=True,
            thinking_efforts=efforts,
            whole_toolset_discovery=True,
        )
    if "claude" in bare:
        if _CLAUDE_5_RE.match(bare):
            return ModelCapabilities(
                context_window=1_000_000,
                max_output_tokens=128_000,
                supports_sampling=False,
                supports_thinking=True,
                thinking_efforts=("low", "medium", "high", "xhigh", "max"),
                adaptive_thinking="required",
            )
        adaptive = "supported" if _CLAUDE_ADAPTIVE_RE.match(bare) else None
        return ModelCapabilities(
            context_window=200_000,
            max_output_tokens=64_000,
            supports_sampling=temp_ok,
            supports_thinking=True,
            thinking_efforts=("low", "medium", "high"),
            adaptive_thinking=adaptive,
        )
    if "deepseek" in bare:
        return ModelCapabilities(
            context_window=1_000_000,
            max_output_tokens=131_072,
            supports_sampling=temp_ok,
            supports_thinking=True,
        )
    if "kimi" in bare:
        return ModelCapabilities(
            context_window=1_048_576,
            max_output_tokens=65_535,
            supports_sampling=temp_ok,
            supports_thinking=True,
        )
    return ModelCapabilities(
        context_window=200_000,
        max_output_tokens=32_768,
        supports_sampling=temp_ok,
        supports_thinking=True,
    )


def provider_api_key(provider: str, env: Mapping[str, str] | None = None) -> str | None:
    source = os.environ if env is None else env
    for key_name in PROVIDER_ENV_KEYS.get(provider, ()):
        val = source.get(key_name, "").strip()
        if val:
            return val
    return None


def provider_base_url(provider: str, env: Mapping[str, str] | None = None) -> str | None:
    """Return an explicit base URL override, or OpenRouter's default API base.

    For native providers (`openai`, `anthropic`, `google`), returns `None` unless
    explicitly overridden via environment variables so callers use each provider's
    native endpoint supported by Beaker's transparent provider proxy.
    """
    source = os.environ if env is None else env
    for key_name in PROVIDER_BASE_URL_ENV_KEYS.get(provider, ()):
        val = source.get(key_name, "").strip()
        if val:
            return val.rstrip("/")
    if provider == "openrouter":
        return "https://openrouter.ai/api/v1"
    return None


def build_multiverse_model_policy(
    selection: ModelSelection | None = None,
    multiverse_root: Path | None = None,
    *,
    harness: str = "",
    thinking_level: str = DEFAULT_THINKING_LEVEL,
) -> dict[str, Any]:
    """Build real upstream-compatible version-1 MULTIVERSE_MODEL_POLICY JSON.

    Pulls all registered MultiVerse models from `harness_artifacts.build_model_policy()`
    when `multiverse_root` is available, and ensures `selection` (e.g., `gpt-6-luna`
    or `gemini-3.6-flash`) has an explicit, accurate policy entry rather than relying
    on the unit-test fixture `docker/assets/fixtures/model-policy.json`.
    """
    models: dict[str, dict[str, Any]] = {}
    if multiverse_root is not None:
        try:
            add_multiverse_to_syspath(multiverse_root)
            from multiverse.model_registry.harness_artifacts import build_model_policy

            upstream_policy = build_model_policy()
            if isinstance(upstream_policy, dict) and isinstance(upstream_policy.get("models"), dict):
                models = {k: dict(v) for k, v in upstream_policy["models"].items() if isinstance(v, dict)}
        except Exception:  # noqa: BLE001
            models = {}

    if selection is not None:
        caps = resolve_model_capabilities(selection, multiverse_root)
        key = selection.bare_id
        entry = dict(models.get(key) or {})
        entry["provider"] = selection.provider
        if key != selection.model_id:
            entry["wireId"] = selection.model_id
        if not caps.supports_sampling:
            entry["supportsSampling"] = False
        else:
            entry.pop("supportsSampling", None)
        if caps.thinking_efforts:
            entry["thinkingEfforts"] = list(caps.thinking_efforts)
        if caps.adaptive_thinking:
            entry["adaptiveThinking"] = caps.adaptive_thinking
        if selection.provider == "openai" and selection.bare_id.startswith("gpt-6"):
            entry.setdefault(
                "smallOptions",
                {"store": False, "forceReasoning": True, "reasoningEffort": "low"},
            )
        entry["contextWindow"] = caps.context_window
        entry["maxTokens"] = caps.max_output_tokens
        entry["reasoning"] = bool(caps.supports_thinking)

        if harness.lower() == "openclaw":
            entry["thinkingLevel"] = thinking_level if caps.supports_thinking else "off"
            if caps.supports_sampling and not (selection.provider == "anthropic" and caps.supports_thinking):
                entry.setdefault("requestTemperature", 1.0)
            else:
                entry.pop("requestTemperature", None)
            if selection.provider == "anthropic" and caps.supports_thinking:
                entry["preserveThinking"] = True

        models[key] = entry

    return {
        "version": 1,
        "models": {k: models[k] for k in sorted(models)},
    }


def multiverse_model_policy_json(
    selection: ModelSelection | None = None,
    multiverse_root: Path | None = None,
    *,
    harness: str = "",
    thinking_level: str = DEFAULT_THINKING_LEVEL,
) -> str:
    return json.dumps(
        build_multiverse_model_policy(
            selection,
            multiverse_root,
            harness=harness,
            thinking_level=thinking_level,
        ),
        separators=(",", ":"),
    )


def build_openhands_llm_config(
    selection: ModelSelection,
    multiverse_root: Path | None = None,
    *,
    thinking_level: str = DEFAULT_THINKING_LEVEL,
) -> dict[str, Any]:
    """Upstream-aligned OpenHands `LLM` kwargs + capability_overrides for any provider."""
    caps = resolve_model_capabilities(selection, multiverse_root)
    kwargs: dict[str, Any] = {
        "timeout": 240,
        "num_retries": 10,
        "retry_min_wait": 1,
        "retry_max_wait": 30,
        "max_input_tokens": caps.effective_max_input_tokens,
        "max_output_tokens": caps.max_output_tokens,
    }
    if not caps.supports_sampling:
        kwargs["temperature"] = None
        kwargs["top_p"] = None
        kwargs["drop_params"] = True

    if selection.provider == "openai":
        kwargs["api_mode"] = "responses"
        kwargs["reasoning_effort"] = thinking_level if caps.supports_thinking else None
        kwargs["capability_overrides"] = {
            "supports_responses_api": True,
            "supports_reasoning_effort": bool(caps.supports_thinking),
            "supports_sampling_params": bool(caps.supports_sampling),
            "supports_prompt_cache_retention": False,
            "supports_vision": True,
        }
    elif selection.provider == "anthropic":
        if caps.adaptive_thinking:
            kwargs["reasoning_effort"] = None
            kwargs["extended_thinking_budget"] = 0
            kwargs["litellm_extra_body"] = {
                "thinking": {"type": "adaptive", "display": "summarized"},
                "output_config": {"effort": thinking_level},
            }
        else:
            kwargs["reasoning_effort"] = None
            kwargs["extended_thinking_budget"] = 16_384 if caps.supports_thinking else 0
    else:
        kwargs["reasoning_effort"] = thinking_level if caps.supports_thinking else None

    return kwargs


def build_opencode_model_options(
    selection: ModelSelection,
    multiverse_root: Path | None = None,
    *,
    thinking_level: str = DEFAULT_THINKING_LEVEL,
) -> dict[str, Any]:
    """Upstream-aligned provider-native `options` block for OpenCode `opencode.json`."""
    caps = resolve_model_capabilities(selection, multiverse_root)
    if not caps.supports_thinking:
        return {}
    if selection.provider == "openai":
        return {"reasoningEffort": thinking_level}
    if selection.provider == "google":
        return {
            "thinkingConfig": {
                "thinkingLevel": thinking_level,
                "includeThoughts": True,
            }
        }
    if selection.provider == "anthropic":
        if caps.adaptive_thinking:
            return {
                "thinking": {"type": "adaptive", "display": "summarized"},
                "effort": thinking_level,
            }
        return {"thinking": {"type": "enabled", "budgetTokens": 16_384}}
    if selection.provider == "openrouter":
        return {"reasoning": {"effort": thinking_level}}
    return {}

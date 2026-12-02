"""Model selection, provider normalization, and capability resolution."""

from __future__ import annotations

import json
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping

DEFAULT_MODEL = "openai:gpt-6-luna"

PROVIDER_ENV_KEYS: dict[str, tuple[str, ...]] = {
    "openai": ("OPENAI_API_KEY",),
    "anthropic": ("ANTHROPIC_API_KEY",),
    "google": ("GEMINI_API_KEY", "GOOGLE_API_KEY"),
    "openrouter": ("OPENROUTER_API_KEY",),
}

PROVIDER_ALIASES: dict[str, str] = {
    "openai": "openai",
    "anthropic": "anthropic",
    "google": "google",
    "gemini": "google",
    "openrouter": "openrouter",
}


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
    default: str = DEFAULT_MODEL,
) -> ModelSelection:
    if extra:
        configured = extra.get("user_simulator_model")
        if isinstance(configured, str) and configured.strip():
            return parse_model_spec(configured)
    return parse_model_spec(default)


def is_gpt6_model(model_id: str) -> bool:
    """GPT-6 family models (e.g. gpt-6-luna, gpt-6-astra) reject explicit temperature."""
    lowered = model_id.strip().lower()
    bare = lowered.split("/")[-1].split(":")[-1]
    return bare.startswith("gpt-6") or bare.startswith("gpt-5") or bare.startswith(("o1", "o3", "o4"))


def resolve_model_capabilities(
    selection: ModelSelection,
    multiverse_root: Path | None = None,
) -> ModelCapabilities:
    """Look up context_window and max_output_tokens for harnesses like OpenCode."""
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
                        return ModelCapabilities(context_window=ctx, max_output_tokens=out)

    lowered = selection.model_id.lower()
    if "gemini" in lowered:
        return ModelCapabilities(context_window=1_048_576, max_output_tokens=65_536)
    if "claude" in lowered:
        return ModelCapabilities(context_window=200_000, max_output_tokens=64_000)
    if "gpt-6" in lowered:
        return ModelCapabilities(context_window=400_000, max_output_tokens=128_000)
    if "gpt-5" in lowered:
        return ModelCapabilities(context_window=400_000, max_output_tokens=128_000)
    return ModelCapabilities(context_window=200_000, max_output_tokens=32_768)


def provider_api_key(provider: str, env: Mapping[str, str] | None = None) -> str | None:
    source = os.environ if env is None else env
    for key_name in PROVIDER_ENV_KEYS.get(provider, ()):
        val = source.get(key_name, "").strip()
        if val:
            return val
    return None


def provider_base_url(provider: str) -> str | None:
    if provider == "openrouter":
        return "https://openrouter.ai/api/v1"
    if provider == "google":
        return "https://generativelanguage.googleapis.com/v1beta/openai/"
    if provider == "anthropic":
        return "https://api.anthropic.com/v1/"
    return None

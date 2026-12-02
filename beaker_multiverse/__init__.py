"""Shared MultiVerse (v1.1.0) evaluation core for Beaker agent harness optimization."""

from __future__ import annotations

from .conversation import (
    HarnessSession,
    TurnOutcome,
    run_multiverse_episode,
)
from .data import MultiVerseCaseInput, MultiVerseExpected, MultiVerseRow, MultiVerseSetup
from .models import (
    DEFAULT_MODEL,
    ModelCapabilities,
    ModelSelection,
    is_gpt6_model,
    resolve_model_capabilities,
    resolve_rollout_model,
)
from .runtime import (
    API_V1_1_0_SHA256,
    MULTIVERSE_API_VERSION,
    MULTIVERSE_PINNED_COMMIT,
    MULTIVERSE_REPO_URL,
    add_multiverse_to_syspath,
    ensure_multiverse_checkout,
)
from .scoring import score_multiverse_case
from .server import MultiVerseServerHandle
from .tracing import NormalizedModelCall, NormalizedToolCall, replay_trace

__all__ = [
    "API_V1_1_0_SHA256",
    "DEFAULT_MODEL",
    "HarnessSession",
    "ModelCapabilities",
    "ModelSelection",
    "MULTIVERSE_API_VERSION",
    "MULTIVERSE_PINNED_COMMIT",
    "MULTIVERSE_REPO_URL",
    "MultiVerseCaseInput",
    "MultiVerseExpected",
    "MultiVerseRow",
    "MultiVerseServerHandle",
    "MultiVerseSetup",
    "NormalizedModelCall",
    "NormalizedToolCall",
    "TurnOutcome",
    "add_multiverse_to_syspath",
    "ensure_multiverse_checkout",
    "is_gpt6_model",
    "replay_trace",
    "resolve_model_capabilities",
    "resolve_rollout_model",
    "run_multiverse_episode",
    "score_multiverse_case",
]

# beaker-multiverse

Shared [MultiVerse (`v1.1.0`)](https://multiverse-benchmark.com/) benchmark evaluation core for optimizing open-source agent harnesses on [Beaker](https://beaker.ai).

Used as a pinned Python dependency by harness forks (`rilixai/software-agent-sdk`, `rilixai/pi`, `rilixai/opencode`, `rilixai/openclaw`). Each harness repository still owns its own `.beaker/beaker.yaml`, `.beaker/beaker_integration.py`, Beaker agent, and editable `repository(...)` surface.

## Components

- `beaker_multiverse.runtime`: Downloads and SHA-256 verifies pinned `google-deepmind/MultiVerse` (`api_runtime/v1.1.0`) once per host/VM.
- `beaker_multiverse.data`: Typed `MultiVerseRow` schema and `MultiVerseSetup` (`RunSetup`) with canary stripping.
- `beaker_multiverse.server`: Per-case standalone `multiverse.tool_server.harness_server` subprocess manager (process-reserved ephemeral REST + MCP + authenticated Control ports with bind-collision retry, isolated DB & `freezegun` clock per case).
- `beaker_multiverse.conversation`: Harness-agnostic `ST`/`IF`/`MT`/`MTIF` episode runner with MultiVerse's reticent user simulator (default `google:gemini-3.6-flash` at `temperature=1.0`, native provider endpoints compatible with Beaker's hosted proxy), pure harness rollout timer, 320 model-call cap enforcement, and trace replay.
- `beaker_multiverse.errors`: Upstream-aligned error classification (`scoreable_model` vs `transient_infra` vs `setup_infra`) and `AsyncModelCallWatchdog` for mid-turn 320 model-call budget and 900s turn-deadline enforcement.
- `beaker_multiverse.scoring`: Controller-side isolated `final_assertion` execution + official MultiVerse LLM verifiers (`dblevel`, `final_response`, `instruction`) routed through Beaker's `scoring_inference_target()` with multi-provider temperature handling, scoreable-failure 0.0 short-circuiting, and blended objective (`0.5 * overall_pass + 0.5 * applicable_check_rate`, default 1 vote).
- `beaker_multiverse.models`: Canonical `provider:model_id` resolution (default rollout `openai:gpt-6-luna`, default scorer `google:gemini-3.1-pro-preview`, default user simulator `google:gemini-3.6-flash`), unified context windows, upstream-aligned `MULTIVERSE_MODEL_POLICY` builder, and OpenHands/OpenCode provider-native option builders.
- `scripts/build_multiverse_datasets.py`: Deterministic stratified `train`/`test` dataset builder & uploader for `multiverse-v1.1.0-st-if` and `multiverse-v1.1.0-full` (pilot + full tiers).

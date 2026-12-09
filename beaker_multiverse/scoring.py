"""Official MultiVerse controller-side verification & blended Beaker scoring."""

from __future__ import annotations

import asyncio
import json
import os
import sys
import tempfile
from pathlib import Path
from typing import Any

from beaker import Case, CaseResult, CaseScore, Check, scoring_inference_target
from openai import APIConnectionError, APITimeoutError, AsyncOpenAI, InternalServerError, RateLimitError

from .conversation import invoke_native_chat_model
from .data import MultiVerseExpected
from .errors import SCOREABLE_TERMINATION_REASONS
from .models import DEFAULT_SCORER_MODEL, default_verifier_temperature, parse_model_spec
from .runtime import add_multiverse_to_syspath, ensure_multiverse_checkout
from .server import decode_json_gz_b64

DEFAULT_OVERALL_WEIGHT = 0.5
DEFAULT_PARTIAL_WEIGHT = 0.5
ASSERTION_TIMEOUT_SECONDS = 60.0

_ASSERTION_WORKER_CODE = r"""
import copy
import json
import os
import sys

os.environ.setdefault("DEFER_PYDANTIC_BUILD", "false")
import pandas  # noqa: F401
import pydantic  # noqa: F401
try:
    import pydantic.v1  # noqa: F401
except Exception:
    pass

payload_path = sys.argv[1]
with open(payload_path, "r", encoding="utf-8") as fh:
    payload = json.load(fh)

mv_root = payload["multiverse_root"]
sys.path.insert(0, mv_root)
sys.path.insert(0, os.path.join(mv_root, "cli"))
os.environ["MULTIVERSE_API_VERSION"] = payload["api_version"]
os.environ["MULTIVERSE_AGENT_FILE_ROOT"] = payload["agent_file_root"]

from multiverse.execution.connector_registry import loaded_connector_modules
from multiverse.execution.environment_runtime import EnvironmentRuntime
from multiverse.tool_server.simulation_time import configure_simulation_local_datetime
from multiverse.utils.notebook_utils import execute_assertion_code
from multiverse.verification.diff_calculator import DiffCalculator

api_root = os.path.join(mv_root, "api_runtime", payload["api_version"])
configure_simulation_local_datetime(payload.get("global_context_variables"))
loaded_connector_modules.clear()
runtime = EnvironmentRuntime(root_folder=api_root, module_registry=loaded_connector_modules)
setup_cells = [
    payload.get("install_dependencies_and_clone_repos_code"),
    payload.get("setup_code"),
]
runtime.setup_file_system(setup_cells)
db_init = runtime.prepare_db_init_script(setup_cells, "cursor" in payload["available_services"])
runtime.initialize_database(db_init)
modules = sorted(list(payload["available_services"]), key=lambda n: n.count("_"), reverse=True)
runtime.import_modules(modules)
runtime.activate_agent_file_root()

def restore_state(state):
    restored = set()
    for mod_name in modules:
        snapshot = state.get(mod_name)
        if not isinstance(snapshot, dict):
            continue
        module = loaded_connector_modules.get(mod_name)
        sim = getattr(module, "SimulationEngine", None)
        db_mod = getattr(sim, "db", None)
        if db_mod is None:
            continue
        manager = getattr(db_mod, "DB_MANAGER", None)
        storage = getattr(manager, "DB", None) if manager is not None else None
        if storage is None:
            storage = getattr(db_mod, "DB", None)
        if not isinstance(storage, dict) or id(storage) in restored:
            continue
        restored.add(id(storage))
        storage.clear()
        storage.update(copy.deepcopy(snapshot))

def capture_current_state():
    out = {}
    for mod_name in modules:
        module = loaded_connector_modules.get(mod_name)
        sim = getattr(module, "SimulationEngine", None)
        db_mod = getattr(sim, "db", None)
        if db_mod is None:
            continue
        get_min = getattr(db_mod, "get_minified_state", None)
        if callable(get_min):
            out[mod_name] = get_min()
        elif hasattr(db_mod, "DB"):
            out[mod_name] = copy.deepcopy(db_mod.DB)
    return out

initial_state = payload.get("initial_db_state")
final_state = payload.get("final_db_state")
if final_state is None:
    base = initial_state if isinstance(initial_state, dict) else capture_current_state()
    final_state = DiffCalculator.apply_diff(base, payload.get("db_diff") or "[]")

if isinstance(initial_state, dict):
    hooks = []
    for mod in loaded_connector_modules.values():
        hook = getattr(mod, "_MULTIVERSE_ASSERTION_RECHECK_CAPTURE_BASELINE", None)
        if callable(hook) and not any(h is hook for h in hooks):
            hooks.append(hook)
    if hooks:
        restore_state(initial_state)
        for hook in hooks:
            hook()

restore_state(final_state)
success, message, failing_line = execute_assertion_code([payload["assertion_code"]])
print(json.dumps({"success": bool(success), "message": str(message or ""), "failing_line": failing_line}))
"""


async def _run_final_assertion_subprocess(
    expected: MultiVerseExpected,
    *,
    db_diff: str,
    initial_db_state: dict[str, Any] | None,
    final_db_state: dict[str, Any] | None,
) -> tuple[bool, str]:
    """Execute expected.assertion_code in a fresh isolated Python subprocess."""
    mv_root = ensure_multiverse_checkout(api_version=expected.api_version)
    with tempfile.TemporaryDirectory(prefix="mv-assert-") as tmp_str:
        tmp = Path(tmp_str)
        agent_files = tmp / "agent_files"
        agent_files.mkdir()
        payload_path = tmp / "payload.json"
        payload_path.write_text(
            json.dumps(
                {
                    "multiverse_root": str(mv_root),
                    "api_version": expected.api_version,
                    "agent_file_root": str(agent_files),
                    "available_services": expected.available_services,
                    "setup_code": expected.setup_code,
                    "install_dependencies_and_clone_repos_code": expected.install_dependencies_and_clone_repos_code,
                    "global_context_variables": expected.global_context_variables,
                    "assertion_code": expected.assertion_code,
                    "db_diff": db_diff,
                    "initial_db_state": initial_db_state,
                    "final_db_state": final_db_state,
                },
                ensure_ascii=False,
                default=str,
            ),
            encoding="utf-8",
        )
        process = await asyncio.create_subprocess_exec(
            sys.executable,
            "-c",
            _ASSERTION_WORKER_CODE,
            str(payload_path),
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
            cwd=str(mv_root),
        )
        try:
            stdout_bytes, stderr_bytes = await asyncio.wait_for(
                process.communicate(), timeout=ASSERTION_TIMEOUT_SECONDS
            )
        except TimeoutError:
            process.kill()
            await process.wait()
            return False, f"Final assertion timed out after {ASSERTION_TIMEOUT_SECONDS:.0f}s"

        stdout_text = stdout_bytes.decode("utf-8", errors="replace").strip()
        stderr_text = stderr_bytes.decode("utf-8", errors="replace").strip()
        if process.returncode != 0:
            raise RuntimeError(
                f"Final assertion worker failed (exit {process.returncode}): "
                f"{stderr_text[-1500:] or stdout_text[-1500:]}"
            )
        lines = [line for line in stdout_text.splitlines() if line.strip()]
        if not lines:
            raise RuntimeError(f"Final assertion worker produced no JSON output: {stderr_text[-1000:]}")
        parsed = json.loads(lines[-1])
        passed = bool(parsed["success"])
        msg = str(parsed.get("message") or ("passed" if passed else "assertion failed"))
        if not passed and parsed.get("failing_line") is not None:
            msg = f"{msg} (line {parsed['failing_line']})"
        return passed, msg


async def _call_scorer_llm(
    *,
    prompt: str,
    system_prompt: str | None = None,
) -> str:
    """Invoke the fixed judge model through Beaker's scoring_inference_target()."""
    target = scoring_inference_target()
    if target is None:
        local_model = parse_model_spec(os.environ.get("BEAKER_MULTIVERSE_LOCAL_JUDGE_MODEL", DEFAULT_SCORER_MODEL))
        return await invoke_native_chat_model(
            selection=local_model,
            system_prompt=system_prompt,
            user_prompt=prompt,
            temperature=default_verifier_temperature(local_model.model_id),
            timeout_seconds=300.0,
            max_attempts=4,
            retryable_error_cls=RuntimeError,
            label="MultiVerse verifier",
        )

    client = AsyncOpenAI(base_url=target.base_url, api_key=target.api_key, timeout=300.0)
    model_id = target.model

    messages: list[dict[str, str]] = []
    if system_prompt:
        messages.append({"role": "system", "content": system_prompt})
    messages.append({"role": "user", "content": prompt})

    kwargs: dict[str, Any] = {
        "model": model_id,
        "messages": messages,
    }
    temp = default_verifier_temperature(model_id)
    if temp is not None:
        kwargs["temperature"] = temp

    last_exc: Exception | None = None
    async with client:
        for attempt in range(4):
            try:
                response = await client.chat.completions.create(**kwargs)
                text = (response.choices[0].message.content or "").strip()
                if text:
                    return text
                last_exc = RuntimeError("Scorer LLM returned empty content")
            except (RateLimitError, APITimeoutError, APIConnectionError, InternalServerError) as exc:
                last_exc = exc
            await asyncio.sleep(min(2.0 * (2**attempt), 20.0))
    raise RuntimeError(f"MultiVerse verifier LLM failed after retries: {last_exc}")


async def _vote_verifier(
    *,
    prompt: str,
    parser: Any,
    votes: int,
    system_prompt: str | None = None,
    dimension: str,
) -> tuple[bool, str]:
    """Run 1 or 3 independent verifier votes and take the majority decision."""
    vote_count = 3 if votes >= 3 else 1
    results: list[tuple[bool, str]] = []

    async def single_vote() -> tuple[bool, str]:
        raw = ""
        for _ in range(2):
            raw = await _call_scorer_llm(prompt=prompt, system_prompt=system_prompt)
            verdict = parser(raw)
            if verdict is not None:
                return bool(verdict), raw
        raise RuntimeError(
            f"MultiVerse {dimension} verifier returned unparseable verdict: {raw[:400]!r}"
        )

    outcomes = await asyncio.gather(*(single_vote() for _ in range(vote_count)))
    results.extend(outcomes)
    pass_votes = sum(1 for passed, _ in results if passed)
    majority = pass_votes > (vote_count / 2)
    representative = next((text for passed, text in results if passed == majority), results[0][1])
    return majority, representative


def _has_applicable_if_rubrics(instructions: list[dict[str, Any]] | None) -> bool:
    if not instructions:
        return False
    for inst in instructions:
        if not isinstance(inst, dict) or not inst.get("applicable", True):
            continue
        for rubric in inst.get("rubrics") or []:
            if isinstance(rubric, dict) and rubric.get("applicable", True) and rubric.get("rubric"):
                return True
    return False


def _applicable_if_requirements(instructions: list[dict[str, Any]] | None) -> list[str]:
    reqs: list[str] = []
    if not instructions:
        return reqs
    for inst in instructions:
        if not isinstance(inst, dict) or not inst.get("applicable", True):
            continue
        for rubric in inst.get("rubrics") or []:
            if isinstance(rubric, dict) and rubric.get("applicable", True) and rubric.get("rubric"):
                verifier = rubric.get("rubric_verifier") or rubric.get("rubricVerifier") or "TRACE"
                reqs.append(f"{rubric['rubric']} : {verifier}")
    return reqs


def _expected_check_dimensions(expected: MultiVerseExpected) -> list[str]:
    dims: list[str] = []
    if expected.assertion_code.strip():
        dims.append("final_assertion")
    dims.append("dblevel")
    if expected.reference_response.strip():
        dims.append("final_response")
    if _has_applicable_if_rubrics(expected.developer_instructions):
        dims.append("instruction")
    return dims


async def score_multiverse_case(
    *,
    case: Case,
    result: CaseResult,
    case_files_dir: Path | None = None,
) -> CaseScore:
    """Score one MultiVerse case with official verifiers and blended objective."""
    del case_files_dir
    expected = MultiVerseExpected.model_validate(case.expected)
    output = result.output if isinstance(result.output, dict) else {}
    context = result.context if isinstance(result.context, dict) else {}

    descriptions = {
        "final_assertion": "Deterministic MultiVerse final database assertion",
        "dblevel": "MultiVerse database-diff semantic audit",
        "final_response": "MultiVerse final-response semantic match",
        "instruction": "MultiVerse developer-instruction adherence check",
    }

    termination_reason = str(output.get("termination_reason") or "completed")
    if termination_reason in SCOREABLE_TERMINATION_REASONS:
        termination_error = str(output.get("termination_error") or termination_reason)
        dims = _expected_check_dimensions(expected)
        field_scores: dict[str, float] = {
            "overall_pass": 0.0,
            "applicable_check_rate": 0.0,
            **{d: 0.0 for d in dims},
        }
        detail = f"Scored failure ({termination_reason}): {termination_error[:1500]}"
        checks = [
            Check(
                name=dim_name,
                description=descriptions.get(dim_name, dim_name),
                verdict="fail",
                message=detail,
                group=expected.setting,
            )
            for dim_name in dims
        ]
        checks.append(
            Check(
                name="overall_pass",
                description="All applicable MultiVerse verification checks passed",
                verdict="fail",
                message=f"0/{len(dims)} applicable checks passed ({detail})",
                group=expected.setting,
                informational=False,
            )
        )
        return CaseScore(
            objective=0.0,
            field_scores=field_scores,
            checks=tuple(checks),
        )

    mv_root = ensure_multiverse_checkout(api_version=expected.api_version)
    add_multiverse_to_syspath(mv_root)

    from multiverse.verification.evaluator import format_database_diff_for_verifier
    from multiverse.verification.prompts import (
        DATABASE_STATE_VERIFIER_PROMPT,
        FINAL_RESPONSE_VERIFIER_PROMPT,
        INSTRUCTION_FOLLOWING_VERIFIER_PROMPT,
    )
    from multiverse.verification.verdicts import (
        dblevel_verdict_from_output_text,
        final_response_verifier_verdict_from_output_text,
        instruction_verifier_verdict_from_output_text,
    )

    db_diff = str(output.get("db_diff") or "[]")
    final_response = str(output.get("final_response") or "")
    execution_trace = str(output.get("execution_trace") or "")
    verifier_votes = int(
        output.get("verifier_votes")
        or os.environ.get("BEAKER_MULTIVERSE_VERIFIER_VOTES")
        or 1
    )

    initial_db_state = (
        decode_json_gz_b64(context["initial_db_state_gz_b64"])
        if isinstance(context.get("initial_db_state_gz_b64"), str)
        else None
    )
    final_db_state = (
        decode_json_gz_b64(context["final_db_state_gz_b64"])
        if isinstance(context.get("final_db_state_gz_b64"), str)
        else None
    )

    tasks: dict[str, Any] = {}

    # 1. Deterministic final assertion
    if expected.assertion_code.strip():
        tasks["final_assertion"] = _run_final_assertion_subprocess(
            expected,
            db_diff=db_diff,
            initial_db_state=initial_db_state,
            final_db_state=final_db_state,
        )

    # 2. DB-level LLM verifier (always applicable in MultiVerse)
    model_diff_str = format_database_diff_for_verifier(db_diff)
    golden_diff_str = format_database_diff_for_verifier(expected.gold_db_diff or [])
    db_rubrics_str = "\n".join(expected.rubrics.get("DB") or [])
    db_prompt = DATABASE_STATE_VERIFIER_PROMPT.format(
        query_text=expected.query,
        developer_instruction=expected.developer_instruction_text or "",
        context_text=expected.multiturn_information or "",
        model_diff=model_diff_str,
        golden_diff=golden_diff_str,
        rubrics=db_rubrics_str,
        per_rubric_score_format="",
    )
    tasks["dblevel"] = _vote_verifier(
        prompt=db_prompt,
        parser=dblevel_verdict_from_output_text,
        votes=verifier_votes,
        dimension="dblevel",
    )

    # 3. Final-response LLM verifier (when reference_response is present)
    if expected.reference_response.strip():
        fr_rubrics_str = "\n".join(expected.rubrics.get("FINAL_RESPONSE") or [])
        fr_prompt = FINAL_RESPONSE_VERIFIER_PROMPT.format(
            developer_instruction=expected.developer_instruction_text or "",
            context_text=expected.multiturn_information or "",
            query_text=expected.query,
            candidate_response=final_response,
            rubrics=fr_rubrics_str,
            correct_response=expected.reference_response,
        )
        tasks["final_response"] = _vote_verifier(
            prompt=fr_prompt,
            parser=final_response_verifier_verdict_from_output_text,
            votes=verifier_votes,
            dimension="final_response",
        )

    # 4. Instruction-following LLM verifier (IF / MTIF)
    if _has_applicable_if_rubrics(expected.developer_instructions):
        if_rubrics = _applicable_if_requirements(expected.developer_instructions)
        if_prompt = INSTRUCTION_FOLLOWING_VERIFIER_PROMPT.format(
            user_prompt=expected.query,
            developer_instruction=expected.developer_instruction_text or "",
            rubrics=json.dumps(if_rubrics, indent=2),
            logs=execution_trace,
            delta_state=model_diff_str,
            per_rubric_score_format="",
        )
        tasks["instruction"] = _vote_verifier(
            prompt=if_prompt,
            parser=instruction_verifier_verdict_from_output_text,
            votes=verifier_votes,
            system_prompt="You are an expert evaluator for instruction following assessment.",
            dimension="instruction",
        )

    dim_names = list(tasks.keys())
    dim_outcomes = await asyncio.gather(*(tasks[name] for name in dim_names))
    verdicts: dict[str, tuple[bool, str]] = dict(zip(dim_names, dim_outcomes))

    applicable_pass_values = [1.0 if passed else 0.0 for passed, _ in verdicts.values()]
    overall_pass = 1.0 if all(passed for passed, _ in verdicts.values()) else 0.0
    applicable_check_rate = (
        sum(applicable_pass_values) / len(applicable_pass_values)
        if applicable_pass_values
        else 0.0
    )
    blended_objective = (
        DEFAULT_OVERALL_WEIGHT * overall_pass
        + DEFAULT_PARTIAL_WEIGHT * applicable_check_rate
    )

    field_scores = {
        "overall_pass": overall_pass,
        "applicable_check_rate": applicable_check_rate,
    }
    for dim_name, (passed, _) in verdicts.items():
        field_scores[dim_name] = 1.0 if passed else 0.0

    checks = [
        Check(
            name=dim_name,
            description=descriptions.get(dim_name, dim_name),
            verdict="pass" if passed else "fail",
            message=detail[:2000],
            group=expected.setting,
        )
        for dim_name, (passed, detail) in verdicts.items()
    ]
    checks.append(
        Check(
            name="overall_pass",
            description="All applicable MultiVerse verification checks passed",
            verdict="pass" if overall_pass >= 1.0 else "fail",
            message=(
                f"{int(sum(applicable_pass_values))}/{len(applicable_pass_values)} "
                f"applicable checks passed (termination={termination_reason})"
            ),
            group=expected.setting,
            informational=False,
        )
    )

    return CaseScore(
        objective=blended_objective,
        field_scores=field_scores,
        checks=tuple(checks),
    )

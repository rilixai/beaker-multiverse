#!/usr/bin/env python3
"""Build and optionally upload deterministic MultiVerse v1.1.0 datasets for Beaker.

Creates two dataset families from hf://datasets/google/MultiVerse@v1.1.0:
  - st-if: ST + IF (200 total -> pilot 20/20, full 100/100)
  - full:  ST + IF + MT + MTIF (400 total -> pilot 40/40, full 200/200)

Always strips contamination_canary and keeps verification fields strictly in `expected`.
Stages JSONL only in an OS-managed temporary directory during upload.
"""

from __future__ import annotations

import argparse
import json
import random
import subprocess
import tempfile
from pathlib import Path
from typing import Any

import pyarrow.parquet as pq
from huggingface_hub import hf_hub_download

from beaker_multiverse.data import MultiVerseCaseInput, MultiVerseExpected, MultiVerseRow
from beaker_multiverse.runtime import MULTIVERSE_API_VERSION, add_multiverse_to_syspath

SETTINGS_BY_FAMILY: dict[str, tuple[str, ...]] = {
    "st-if": ("ST", "IF"),
    "full": ("ST", "IF", "MT", "MTIF"),
}


def _load_setting_rows(setting: str, *, revision: str = MULTIVERSE_API_VERSION) -> list[MultiVerseRow]:
    add_multiverse_to_syspath()
    from multiverse.execution.task_preparation import prepare_task
    from multiverse.schema.task_schema import task_from_row

    parquet_path = hf_hub_download(
        repo_id="google/MultiVerse",
        filename=f"data/{setting}/validation-00000-of-00001.parquet",
        repo_type="dataset",
        revision=revision,
    )
    table = pq.read_table(parquet_path)
    rows: list[MultiVerseRow] = []
    for raw_row in table.to_pylist():
        task = task_from_row(raw_row)
        # Strip canary before building any case payload.
        task.pop("contamination_canary", None)
        prepared = prepare_task(task)
        task_id = str(task.get("task_id") or raw_row.get("task_id"))
        env_config = task.get("environment_config") or {}
        init = env_config.get("initialization") or {}
        verification = task.get("verification") or {}
        user_sim_meta = dict(prepared.user_simulation_metadata or {})
        additional_data = user_sim_meta.get("additional_data")

        expected_checks = ["dblevel"]
        if prepared.final_assertion_cells:
            expected_checks.insert(0, "final_assertion")
        ref_resp = str(verification.get("reference_response") or "")
        if ref_resp.strip():
            expected_checks.append("final_response")
        if prepared.developer_instructions and any(
            isinstance(chunk, dict)
            and chunk.get("applicable", True)
            and any(
                isinstance(r, dict) and r.get("applicable", True) and r.get("rubric")
                for r in (chunk.get("rubrics") or [])
            )
            for chunk in prepared.developer_instructions
        ):
            expected_checks.append("instruction")

        case_input = MultiVerseCaseInput(
            task_id=task_id,
            setting=setting,  # type: ignore[arg-type]
            api_version=revision,
            query=str(prepared.query_text or ""),
            available_services=list(prepared.modules),
            setup_code=str(init.get("setup_code") or ""),
            install_dependencies_and_clone_repos_code=init.get("install_dependencies_and_clone_repos_code"),
            global_context_variables=prepared.global_context_variables,
            additional_data=additional_data,
            developer_instruction_text=prepared.developer_instruction_text,
            is_multiturn=bool(prepared.is_multiturn_sample),
            is_cursor=bool(prepared.is_cursor_sample),
            user_simulation_metadata=user_sim_meta if prepared.is_multiturn_sample else {},
        )
        expected = MultiVerseExpected(
            task_id=task_id,
            setting=setting,  # type: ignore[arg-type]
            api_version=revision,
            query=str(prepared.query_text or ""),
            available_services=list(prepared.modules),
            setup_code=str(init.get("setup_code") or ""),
            install_dependencies_and_clone_repos_code=init.get("install_dependencies_and_clone_repos_code"),
            global_context_variables=prepared.global_context_variables,
            assertion_code="\n\n".join(prepared.final_assertion_cells),
            gold_db_diff=verification.get("gold_db_diff"),
            reference_response=ref_resp,
            rubrics=prepared.rubrics,
            developer_instructions=prepared.developer_instructions,
            developer_instruction_text=prepared.developer_instruction_text,
            multiturn_information=prepared.multiturn_information,
            expected_checks=expected_checks,
        )
        rows.append(
            MultiVerseRow(
                task_id=task_id,
                setting=setting,  # type: ignore[arg-type]
                api_version=revision,
                task_input=case_input,
                expected=expected,
            )
        )
    return rows


def build_stratified_splits(
    family: str,
    *,
    per_setting_train: int,
    per_setting_test: int,
    seed: int = 20261202,
    revision: str = MULTIVERSE_API_VERSION,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    settings = SETTINGS_BY_FAMILY[family]
    train_rows: list[dict[str, Any]] = []
    test_rows: list[dict[str, Any]] = []
    for setting in settings:
        rows = _load_setting_rows(setting, revision=revision)
        rows.sort(key=lambda r: r.task_id)
        rng = random.Random(f"{seed}:{setting}")
        rng.shuffle(rows)
        needed = per_setting_train + per_setting_test
        if len(rows) < needed:
            raise ValueError(f"Setting {setting} has {len(rows)} tasks, need {needed}")
        train_rows.extend(r.model_dump(mode="json") for r in rows[:per_setting_train])
        test_rows.extend(r.model_dump(mode="json") for r in rows[per_setting_train:needed])
    return train_rows, test_rows


def upload_dataset(
    *,
    dataset_name: str,
    agent_key: str,
    train_rows: list[dict[str, Any]],
    test_rows: list[dict[str, Any]],
    beaker_cmd: list[str],
) -> dict[str, Any]:
    with tempfile.TemporaryDirectory(prefix=f"beaker-mv-{dataset_name}-") as tmp_str:
        dataset_dir = Path(tmp_str)
        for split_name, rows in (("train", train_rows), ("test", test_rows)):
            out_path = dataset_dir / f"{split_name}.jsonl"
            with out_path.open("w", encoding="utf-8") as fh:
                for row in rows:
                    fh.write(json.dumps(row, ensure_ascii=False) + "\n")

        cmd = [
            *beaker_cmd,
            "dataset",
            "upload",
            str(dataset_dir),
            "--name",
            dataset_name,
            "--total-count",
            str(len(train_rows) + len(test_rows)),
            "--split",
            f"train={len(train_rows)}",
            "--split",
            f"test={len(test_rows)}",
            "--agent",
            agent_key,
            "--json",
        ]
        completed = subprocess.run(cmd, check=True, capture_output=True, text=True)
        return json.loads(completed.stdout)


def main() -> None:
    parser = argparse.ArgumentParser(description="Build/upload MultiVerse v1.1.0 datasets for Beaker")
    parser.add_argument("--family", choices=("st-if", "full"), required=True)
    parser.add_argument("--tier", choices=("pilot", "full"), default="pilot")
    parser.add_argument("--seed", type=int, default=20261202)
    parser.add_argument("--agent", default=None, help="If set, upload directly to this Beaker agent")
    parser.add_argument("--name", default=None, help="Override Beaker dataset name")
    parser.add_argument("--beaker-bin", default="beaker", help="Beaker CLI command (or 'uvx --from beaker-sdk beaker')")
    args = parser.parse_args()

    per_setting = 10 if args.tier == "pilot" else 50
    dataset_name = args.name or (
        f"multiverse-v1.1.0-{args.family}-pilot" if args.tier == "pilot" else f"multiverse-v1.1.0-{args.family}"
    )

    train_rows, test_rows = build_stratified_splits(
        args.family,
        per_setting_train=per_setting,
        per_setting_test=per_setting,
        seed=args.seed,
    )
    print(
        f"Built {dataset_name}: train={len(train_rows)}, test={len(test_rows)} "
        f"(settings={SETTINGS_BY_FAMILY[args.family]})"
    )
    if args.agent:
        artifact = upload_dataset(
            dataset_name=dataset_name,
            agent_key=args.agent,
            train_rows=train_rows,
            test_rows=test_rows,
            beaker_cmd=args.beaker_bin.split(),
        )
        print(json.dumps(artifact, indent=2))


if __name__ == "__main__":
    main()

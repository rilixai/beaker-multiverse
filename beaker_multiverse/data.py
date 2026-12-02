"""Typed MultiVerse dataset rows and Beaker RunSetup lifecycle."""

from __future__ import annotations

from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from typing import Any, Literal

from beaker import Case, RepositoryRunSetupResult, RunSetup, SetupRuntime
from pydantic import BaseModel, Field

from .runtime import MULTIVERSE_API_VERSION, ensure_multiverse_checkout

SettingName = Literal["ST", "IF", "MT", "MTIF"]


class MultiVerseCaseInput(BaseModel):
    """Agent- and environment-visible task inputs (no verification/canary fields)."""

    task_id: str
    setting: SettingName
    api_version: str = MULTIVERSE_API_VERSION
    query: str
    available_services: list[str]
    setup_code: str = ""
    install_dependencies_and_clone_repos_code: str | None = None
    global_context_variables: str | None = None
    additional_data: str | None = None
    developer_instruction_text: str | None = None
    is_multiturn: bool = False
    is_cursor: bool = False
    user_simulation_metadata: dict[str, Any] = Field(default_factory=dict)


class MultiVerseExpected(BaseModel):
    """Trusted controller-only verification targets (never passed to candidate code)."""

    task_id: str
    setting: SettingName
    api_version: str = MULTIVERSE_API_VERSION
    query: str
    available_services: list[str]
    setup_code: str = ""
    install_dependencies_and_clone_repos_code: str | None = None
    global_context_variables: str | None = None
    assertion_code: str = ""
    gold_db_diff: Any = None
    reference_response: str = ""
    rubrics: dict[str, list[str]] = Field(default_factory=dict)
    developer_instructions: list[dict[str, Any]] | None = None
    developer_instruction_text: str | None = None
    multiturn_information: str | None = None
    expected_checks: list[str] = Field(default_factory=list)


class MultiVerseRow(BaseModel):
    """One Beaker dataset row exported from google/MultiVerse@v1.1.0."""

    task_id: str
    setting: SettingName
    api_version: str = MULTIVERSE_API_VERSION
    task_input: MultiVerseCaseInput
    expected: MultiVerseExpected


class MultiVerseSetup(RunSetup):
    """Shared Beaker RunSetup for all MultiVerse harness integrations."""

    row_model = MultiVerseRow

    @asynccontextmanager
    async def prepare_run(self, *, runtime: SetupRuntime) -> AsyncIterator[dict[str, Any]]:
        ensure_multiverse_checkout(api_version=MULTIVERSE_API_VERSION)
        yield {"repository": RepositoryRunSetupResult()}

    async def load_cases(
        self, row: MultiVerseRow, *, runtime: SetupRuntime
    ) -> AsyncIterator[Case]:
        case_id = f"{row.setting}_{row.task_id}"
        yield Case(
            id=case_id,
            input=row.task_input.model_dump(mode="json"),
            expected=row.expected.model_dump(mode="json"),
        )

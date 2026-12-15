"""Unit tests for beaker_multiverse.server port reservation and bind-collision retry."""

from __future__ import annotations

from pathlib import Path
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from beaker_multiverse.data import MultiVerseCaseInput
from beaker_multiverse.server import (
    MultiVerseServerHandle,
    _RESERVED_PORTS,
    _allocate_port_triple,
    _build_sanitized_sample_payload,
    _is_port_bind_conflict,
    _release_ports,
    _rewrite_content_runtime_paths,
)


def test_allocate_port_triple_reserves_unique_ports_across_calls():
    triples = [_allocate_port_triple() for _ in range(10)]
    flat = [p for triple in triples for p in triple]
    try:
        assert len(flat) == 30
        assert len(set(flat)) == 30
        assert all(p in _RESERVED_PORTS for p in flat)
    finally:
        _release_ports(*flat)
    assert all(p not in _RESERVED_PORTS for p in flat)


def test_is_port_bind_conflict():
    assert _is_port_bind_conflict("harness_server exited early (code 3): [Errno 98] address already in use")
    assert _is_port_bind_conflict("OSError: EADDRINUSE")
    assert not _is_port_bind_conflict("ImportError: no module named foo")


@pytest.mark.asyncio
async def test_server_retries_on_errno98_and_rewrites_sample_json(tmp_path: Path):
    task = MultiVerseCaseInput(
        task_id="task-port-race",
        setting="ST",
        query="test",
        available_services=["contacts"],
    )
    spawn_calls: list[dict[str, object]] = []

    class DummyProc:
        def __init__(self, pid: int) -> None:
            self.pid = pid
            self.returncode: int | None = 0

        async def wait(self) -> int:
            return 0

    async def fake_exec(*cmd: str, **kwargs: object) -> DummyProc:
        sample_idx = cmd.index("--sample") + 1
        sample_path = Path(cmd[sample_idx])
        assert sample_path.is_file(), "sample.json must be rewritten before each retry attempt"
        # Simulate --delete-sample-after-load removing sample.json during attempt 1
        sample_path.unlink()
        port_idx = cmd.index("--port") + 1
        spawn_calls.append({"port": int(cmd[port_idx])})
        return DummyProc(pid=10000 + len(spawn_calls))

    wait_attempts = 0

    async def fake_wait_ready(self: MultiVerseServerHandle) -> None:
        nonlocal wait_attempts
        wait_attempts += 1
        if wait_attempts == 1:
            raise RuntimeError("MultiVerse harness_server exited early (code 3): [Errno 98] address already in use")

    with (
        patch("beaker_multiverse.server.ensure_multiverse_checkout", return_value=tmp_path),
        patch("beaker_multiverse.server.add_multiverse_to_syspath"),
        patch("beaker_multiverse.server.asyncio.create_subprocess_exec", side_effect=fake_exec),
        patch.object(MultiVerseServerHandle, "_wait_until_ready", fake_wait_ready),
        patch.object(MultiVerseServerHandle, "fetch_db_state", new=AsyncMock(return_value={"contacts": {}})),
        patch("beaker_multiverse.server.asyncio.sleep", new=AsyncMock()),
    ):
        async with MultiVerseServerHandle(task, max_bind_attempts=3) as srv:
            assert len(spawn_calls) == 2
            assert spawn_calls[0]["port"] != spawn_calls[1]["port"]
            assert srv.initial_db_state == {"contacts": {}}
            active_ports = (srv.rest_port, srv.mcp_port, srv.control_port)
            assert all(p in _RESERVED_PORTS for p in active_ports)

    assert all(p not in _RESERVED_PORTS for p in active_ports)


def test_rewrite_content_runtime_paths_rewrites_existing_subdirs(tmp_path: Path):
    dbs_dir = tmp_path / "DBs"
    schemas_dir = tmp_path / "Schemas"
    dbs_dir.mkdir()
    schemas_dir.mkdir()

    setup_code = (
        "contacts.SimulationEngine.db.load_state('/content/DBs/ContactsDefaultDB.json')\n"
        "p = os.path.join('/content/DBs', 'Other.json')\n"
        's = "/content/Schemas/contacts.json"\n'
        "absent = '/content/WS_DATA/file.txt'\n"
        "lookalike = '/content/DBs_backup/ContactsDefaultDB.json'\n"
    )
    rewritten = _rewrite_content_runtime_paths(setup_code, tmp_path)

    assert f"load_state('{dbs_dir}/ContactsDefaultDB.json')" in rewritten
    assert f"os.path.join('{dbs_dir}', 'Other.json')" in rewritten
    assert f'"{schemas_dir}/contacts.json"' in rewritten
    assert "'/content/WS_DATA/file.txt'" in rewritten
    assert "'/content/DBs_backup/ContactsDefaultDB.json'" in rewritten
    assert _rewrite_content_runtime_paths(setup_code, None) == setup_code


def test_build_sanitized_sample_payload_rewrites_colab_db_paths(tmp_path: Path):
    runtime_dir = tmp_path / "api_runtime" / "v1.1.0"
    dbs_dir = runtime_dir / "DBs"
    dbs_dir.mkdir(parents=True)

    task = MultiVerseCaseInput(
        task_id="MT_2jjezgq7mtjl2p4cccpg49uoq2qkzmgn",
        setting="MT",
        query="Check contacts",
        available_services=["contacts"],
        setup_code="contacts.SimulationEngine.db.load_state('/content/DBs/ContactsDefaultDB.json')",
        install_dependencies_and_clone_repos_code="ls /content/DBs/ContactsDefaultDB.json",
    )

    payload = _build_sanitized_sample_payload(task, runtime_dir=runtime_dir)
    init = payload["environment_config"]["initialization"]
    assert init["setup_code"] == f"contacts.SimulationEngine.db.load_state('{dbs_dir}/ContactsDefaultDB.json')"
    assert init["install_dependencies_and_clone_repos_code"] == f"ls {dbs_dir}/ContactsDefaultDB.json"

    # Backward-compatible when runtime_dir is omitted
    raw_payload = _build_sanitized_sample_payload(task)
    assert raw_payload["environment_config"]["initialization"]["setup_code"] == task.setup_code

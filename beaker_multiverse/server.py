"""Per-case standalone MultiVerse tool server lifecycle (MCP + REST + Control)."""

from __future__ import annotations

import asyncio
import base64
import gzip
import json
import os
import random
import re
import secrets
import signal
import socket
import sys
import tempfile
import threading
from pathlib import Path
from typing import Any

import httpx

from .data import MultiVerseCaseInput
from .runtime import MULTIVERSE_API_VERSION, add_multiverse_to_syspath, ensure_multiverse_checkout

_PORTS_LOCK = threading.Lock()
_RESERVED_PORTS: set[int] = set()
_PORT_BIND_ERROR_MARKERS = ("address already in use", "errno 98", "eaddrinuse")
_CONTENT_RUNTIME_SUBDIRS = ("DBs", "Schemas", "WS_DATA")


def _rewrite_content_runtime_paths(code: str, runtime_dir: Path | None) -> str:
    """Rewrite hardcoded `/content/{DBs,Schemas,WS_DATA}` paths to the extracted runtime dir."""
    if not code or runtime_dir is None:
        return code
    rewritten = code
    for subdir in _CONTENT_RUNTIME_SUBDIRS:
        target_dir = runtime_dir / subdir
        if target_dir.is_dir():
            rewritten = re.sub(
                rf"/content/{subdir}(?=/|['\"\s]|$)",
                lambda _, target=str(target_dir): target,
                rewritten,
            )
    return rewritten


def _allocate_port_triple() -> tuple[int, int, int]:
    """Reserve 3 distinct ephemeral localhost ports simultaneously (eliminates in-process TOCTOU)."""
    with _PORTS_LOCK:
        for _ in range(64):
            sockets: list[socket.socket] = []
            ports: list[int] = []
            try:
                for _ in range(3):
                    sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
                    sock.bind(("127.0.0.1", 0))
                    port = int(sock.getsockname()[1])
                    sockets.append(sock)
                    ports.append(port)
                if len(set(ports)) == 3 and not any(p in _RESERVED_PORTS for p in ports):
                    _RESERVED_PORTS.update(ports)
                    return ports[0], ports[1], ports[2]
            finally:
                for sock in sockets:
                    sock.close()
    raise RuntimeError("Failed to allocate 3 distinct ephemeral localhost ports for MultiVerse server")


def _release_ports(*ports: int) -> None:
    with _PORTS_LOCK:
        for port in ports:
            if port > 0:
                _RESERVED_PORTS.discard(port)


def _is_port_bind_conflict(error_text: str) -> bool:
    low = (error_text or "").lower()
    return any(marker in low for marker in _PORT_BIND_ERROR_MARKERS)


def _build_sanitized_sample_payload(
    task: MultiVerseCaseInput,
    *,
    runtime_dir: Path | None = None,
) -> dict[str, Any]:
    """Build the minimal sample JSON accepted by harness_server.py without answer keys."""
    setup_code = _rewrite_content_runtime_paths(task.setup_code, runtime_dir)
    init_block: dict[str, Any] = {"setup_code": setup_code}
    if task.install_dependencies_and_clone_repos_code:
        init_block["install_dependencies_and_clone_repos_code"] = _rewrite_content_runtime_paths(
            task.install_dependencies_and_clone_repos_code,
            runtime_dir,
        )
    env_config: dict[str, Any] = {
        "available_services": [{"connector": svc} for svc in task.available_services],
        "initialization": init_block,
    }
    if task.developer_instruction_text:
        env_config["developer_instruction"] = {
            "instruction_text": task.developer_instruction_text,
        }
    user_sim = dict(task.user_simulation_metadata or {})
    user_sim.setdefault("query", task.query)
    if task.global_context_variables is not None:
        user_sim.setdefault("global_context_variables", task.global_context_variables)
    return {
        "task_id": task.task_id,
        "user_simulation_metadata": user_sim,
        "environment_config": env_config,
    }


def _tail_file(path: Path, max_bytes: int = 4000) -> str:
    if not path.is_file():
        return ""
    data = path.read_bytes()
    if len(data) > max_bytes:
        data = data[-max_bytes:]
    return data.decode("utf-8", errors="replace").strip()


def encode_json_gz_b64(payload: Any) -> str:
    raw = json.dumps(payload, ensure_ascii=False, separators=(",", ":"), default=str).encode("utf-8")
    compressed = gzip.compress(raw, compresslevel=6)
    return base64.b64encode(compressed).decode("ascii")


def decode_json_gz_b64(encoded: str) -> Any:
    raw = gzip.decompress(base64.b64decode(encoded.encode("ascii")))
    return json.loads(raw.decode("utf-8"))


async def _terminate_process_group(process: asyncio.subprocess.Process) -> None:
    if process.returncode is not None:
        return
    try:
        os.killpg(process.pid, signal.SIGTERM)
    except ProcessLookupError:
        return
    try:
        await asyncio.wait_for(process.wait(), timeout=5.0)
    except TimeoutError:
        try:
            os.killpg(process.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
        try:
            await asyncio.wait_for(process.wait(), timeout=5.0)
        except TimeoutError:
            pass


class MultiVerseServerHandle:
    """Async context manager running one isolated harness_server.py process per case."""

    def __init__(
        self,
        task: MultiVerseCaseInput,
        *,
        action_model: str = "",
        harness_type: str = "",
        startup_timeout: float = 90.0,
        max_bind_attempts: int = 5,
    ) -> None:
        self.task = task
        self.action_model = action_model
        self.harness_type = harness_type
        self.startup_timeout = startup_timeout
        self.max_bind_attempts = max(1, max_bind_attempts)

        self.multiverse_root: Path | None = None
        self.rest_port: int = 0
        self.mcp_port: int = 0
        self.control_port: int = 0
        self._control_token: str = ""
        self._temp_dir: tempfile.TemporaryDirectory[str] | None = None
        self.agent_file_root: Path | None = None
        self._log_path: Path | None = None
        self._log_handle: Any = None
        self._process: asyncio.subprocess.Process | None = None
        self._client: httpx.AsyncClient | None = None
        self.initial_db_state: dict[str, Any] = {}

    @property
    def rest_url(self) -> str:
        return f"http://127.0.0.1:{self.rest_port}"

    @property
    def mcp_url(self) -> str:
        return f"http://127.0.0.1:{self.mcp_port}/mcp"

    @property
    def sse_url(self) -> str:
        return f"http://127.0.0.1:{self.mcp_port}/sse"

    @property
    def control_url(self) -> str:
        return f"http://127.0.0.1:{self.control_port}"

    async def _stop_attempt_resources(self) -> None:
        if self._client is not None:
            try:
                await self._client.aclose()
            finally:
                self._client = None
        if self._process is not None:
            try:
                await _terminate_process_group(self._process)
            finally:
                self._process = None
        if self._log_handle is not None:
            try:
                self._log_handle.close()
            finally:
                self._log_handle = None
        _release_ports(self.rest_port, self.mcp_port, self.control_port)
        self.rest_port = 0
        self.mcp_port = 0
        self.control_port = 0

    async def __aenter__(self) -> MultiVerseServerHandle:
        self.multiverse_root = ensure_multiverse_checkout(api_version=self.task.api_version)
        add_multiverse_to_syspath(self.multiverse_root)

        self._control_token = secrets.token_hex(16)
        self._temp_dir = tempfile.TemporaryDirectory(prefix=f"mv-srv-{self.task.task_id[:12]}-")
        work_dir = Path(self._temp_dir.name)
        self.agent_file_root = work_dir / "agent_files"
        self.agent_file_root.mkdir(parents=True, exist_ok=True)

        token_path = work_dir / "control_token"
        token_path.write_text(self._control_token, encoding="utf-8")
        os.chmod(token_path, 0o600)

        api_version = self.task.api_version or MULTIVERSE_API_VERSION
        runtime_dir = self.multiverse_root / "api_runtime" / api_version
        sample_json = json.dumps(
            _build_sanitized_sample_payload(self.task, runtime_dir=runtime_dir),
            ensure_ascii=False,
        )
        api_root = runtime_dir / "APIs"
        env = dict(os.environ)
        existing_py = env.get("PYTHONPATH", "")
        py_parts = [str(self.multiverse_root), str(self.multiverse_root / "cli")]
        if existing_py:
            py_parts.append(existing_py)
        env["PYTHONPATH"] = os.pathsep.join(py_parts)
        env["MULTIVERSE_API_VERSION"] = self.task.api_version or MULTIVERSE_API_VERSION
        env["MULTIVERSE_AGENT_FILE_ROOT"] = str(self.agent_file_root)
        env["MULTIVERSE_ACTION_MODEL"] = self.action_model
        if self.harness_type:
            env["MULTIVERSE_HARNESS_TYPE"] = self.harness_type
        else:
            env.pop("MULTIVERSE_HARNESS_TYPE", None)
        env.setdefault("LOG_LEVEL", "WARNING")

        try:
            for attempt in range(1, self.max_bind_attempts + 1):
                self.rest_port, self.mcp_port, self.control_port = _allocate_port_triple()
                # Rewrite sample.json on every attempt because --delete-sample-after-load removes it.
                sample_path = work_dir / "sample.json"
                sample_path.write_text(sample_json, encoding="utf-8")

                self._log_path = work_dir / f"harness_server_attempt{attempt}.log"
                self._log_handle = self._log_path.open("wb")
                cmd = [
                    sys.executable,
                    "-m",
                    "multiverse.tool_server.harness_server",
                    "--api-version",
                    self.task.api_version or MULTIVERSE_API_VERSION,
                    "--api-root",
                    str(api_root),
                    "--sample",
                    str(sample_path),
                    "--delete-sample-after-load",
                    "--control-token-file",
                    str(token_path),
                    "--host",
                    "127.0.0.1",
                    "--port",
                    str(self.rest_port),
                    "--mcp-port",
                    str(self.mcp_port),
                    "--control-port",
                    str(self.control_port),
                ]
                try:
                    self._process = await asyncio.create_subprocess_exec(
                        *cmd,
                        cwd=str(self.multiverse_root),
                        env=env,
                        stdout=self._log_handle,
                        stderr=asyncio.subprocess.STDOUT,
                        start_new_session=True,
                    )
                    self._client = httpx.AsyncClient(
                        timeout=httpx.Timeout(60.0, connect=5.0),
                        headers={"X-Control-Token": self._control_token},
                    )
                    await self._wait_until_ready()
                    self.initial_db_state = await self.fetch_db_state()
                    return self
                except RuntimeError as exc:
                    if attempt < self.max_bind_attempts and _is_port_bind_conflict(str(exc)):
                        await self._stop_attempt_resources()
                        await asyncio.sleep(0.1 * attempt + random.uniform(0.02, 0.12))
                        continue
                    raise
            raise RuntimeError("Exhausted port-bind retries starting MultiVerse harness_server")
        except BaseException:
            await self.close()
            raise

    async def _wait_until_ready(self) -> None:
        assert self._client is not None
        assert self._process is not None
        loop = asyncio.get_running_loop()
        deadline = loop.time() + self.startup_timeout
        last_error = ""
        while loop.time() < deadline:
            if self._process.returncode is not None:
                log_tail = _tail_file(self._log_path) if self._log_path else ""
                raise RuntimeError(
                    f"MultiVerse harness_server exited early (code {self._process.returncode}): {log_tail}"
                )
            try:
                health_resp = await self._client.get(f"{self.control_url}/_control/health")
                if health_resp.status_code == 200:
                    # Also verify REST app and MCP port are accepting TCP connections
                    rest_resp = await self._client.get(f"{self.rest_url}/discover")
                    if rest_resp.status_code == 200 and self._tcp_open(self.mcp_port):
                        return
            except Exception as exc:  # noqa: BLE001
                last_error = str(exc)
            await asyncio.sleep(0.25)

        log_tail = _tail_file(self._log_path) if self._log_path else ""
        raise RuntimeError(
            f"MultiVerse harness_server timed out after {self.startup_timeout:.0f}s "
            f"(last_error={last_error!r}): {log_tail}"
        )

    @staticmethod
    def _tcp_open(port: int) -> bool:
        try:
            with socket.create_connection(("127.0.0.1", port), timeout=0.25):
                return True
        except OSError:
            return False

    async def fetch_db_state(self) -> dict[str, Any]:
        """Snapshot every loaded service's DB state through the authenticated control plane."""
        assert self._client is not None
        state: dict[str, Any] = {}
        for module_name in self.task.available_services:
            resp = await self._client.get(f"{self.control_url}/{module_name}/_db_state")
            if resp.status_code == 404:
                continue
            resp.raise_for_status()
            state[module_name] = resp.json()
        return state

    async def fetch_call_log(self) -> list[dict[str, Any]]:
        """Retrieve the server-verified tool-call audit log."""
        assert self._client is not None
        resp = await self._client.get(f"{self.control_url}/_control/call_log")
        resp.raise_for_status()
        payload = resp.json()
        if isinstance(payload, list):
            return payload
        if isinstance(payload, dict) and isinstance(payload.get("calls"), list):
            return payload["calls"]
        return []

    def compute_db_diff(self, final_db_state: dict[str, Any]) -> str:
        from multiverse.verification.diff_calculator import DiffCalculator

        return DiffCalculator.calculate_database_diff(self.initial_db_state, final_db_state)

    async def close(self) -> None:
        await self._stop_attempt_resources()
        if self._temp_dir is not None:
            try:
                self._temp_dir.cleanup()
            finally:
                self._temp_dir = None

    async def __aexit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        await self.close()

"""On-demand Lazy MCP Broker speaking real JSON-RPC 2.0 over stdio.

Key engineering properties:
- **4 Meta-Tools Pattern**: exposes only ``broker_list_servers``, ``broker_list_tools``,
  ``broker_call_tool``, and ``broker_stop_server`` to the LLM, avoiding upfront schema bloat.
- **Persistent Atomic Tool Cache**: serves ``list_tools`` cold (0 subprocesses spawned)
  once cached; updates cache atomically via ``.tmp`` + ``os.replace``.
- **Singleflight Cold-Start Protection**: N concurrent ``call_tool`` calls against a cold
  MCP server spawn exactly 1 OS subprocess.
- **In-Flight-Aware Idle TTL Reaping**: never kills a server while calls are in flight;
  automatically reaps idle subprocesses after ``idle_ttl_s`` with process-tree cleanup.
"""

from __future__ import annotations

import asyncio
import json
import os
import subprocess
import sys
import time
from collections import deque
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from .singleflight import AsyncSingleflight, SingleflightStats

MCP_PROTOCOL_VERSION = "2024-11-05"
MAX_STDERR_LINES = 25


@dataclass(frozen=True, slots=True)
class MCPServerSpec:
    """Configuration for a stdio MCP child server."""

    name: str
    command: tuple[str, ...]
    description: str = ""
    env: dict[str, str] = field(default_factory=dict)
    cwd: str | None = None
    idle_ttl_s: float = 300.0
    startup_timeout_s: float = 15.0
    call_timeout_s: float = 30.0
    tags: tuple[str, ...] = ()


@dataclass(frozen=True, slots=True)
class ToolSchema:
    """Normalized MCP tool descriptor."""

    server: str
    name: str
    description: str
    input_schema: dict[str, Any]

    def to_dict(self) -> dict[str, Any]:
        return {
            "server": self.server,
            "name": self.name,
            "description": self.description,
            "inputSchema": self.input_schema,
        }


@dataclass(frozen=True, slots=True)
class BrokerStats:
    """Runtime observability snapshot for LazyMCPBroker."""

    registered_servers: int
    running_servers: dict[str, int | None]
    total_spawns: int
    total_reaps: int
    cache_hits: int
    cache_misses: int
    singleflight: SingleflightStats


class MCPProtocolError(RuntimeError):
    """Raised when an upstream MCP server returns an error or invalid response."""


class _StdioMCPClient:
    """Minimal, concurrent-safe JSON-RPC 2.0 client over stdio pipes."""

    def __init__(self, spec: MCPServerSpec) -> None:
        self.spec = spec
        self.proc: asyncio.subprocess.Process | None = None
        self._next_id = 1
        self._write_lock = asyncio.Lock()
        self._pending: dict[int, asyncio.Future[Any]] = {}
        self._stderr_tail: deque[str] = deque(maxlen=MAX_STDERR_LINES)
        self._stdout_task: asyncio.Task[None] | None = None
        self._stderr_task: asyncio.Task[None] | None = None
        self._closed = False

    @property
    def pid(self) -> int | None:
        return self.proc.pid if self.proc is not None else None

    @property
    def is_alive(self) -> bool:
        return self.proc is not None and self.proc.returncode is None and not self._closed

    @property
    def stderr_summary(self) -> str:
        return " | ".join(self._stderr_tail)

    async def start(self) -> None:
        merged_env = dict(os.environ)
        merged_env.update(self.spec.env)

        self.proc = await asyncio.create_subprocess_exec(
            *self.spec.command,
            stdin=asyncio.subprocess.PIPE,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
            env=merged_env,
            cwd=self.spec.cwd,
        )
        self._stdout_task = asyncio.create_task(self._read_stdout(), name=f"mcp-out:{self.spec.name}")
        self._stderr_task = asyncio.create_task(self._read_stderr(), name=f"mcp-err:{self.spec.name}")

        try:
            await self.request(
                "initialize",
                {
                    "protocolVersion": MCP_PROTOCOL_VERSION,
                    "capabilities": {},
                    "clientInfo": {"name": "py-agent-harness", "version": "0.1.0"},
                },
                timeout_s=self.spec.startup_timeout_s,
            )
            await self.notify("notifications/initialized", {})
        except Exception as exc:
            tail = self.stderr_summary
            await self.close()
            detail = f" (stderr: {tail})" if tail else ""
            raise MCPProtocolError(f"Failed to initialize MCP server '{self.spec.name}': {exc}{detail}") from exc

    async def notify(self, method: str, params: dict[str, Any] | None = None) -> None:
        payload: dict[str, Any] = {"jsonrpc": "2.0", "method": method}
        if params is not None:
            payload["params"] = params
        await self._send(payload)

    async def request(
        self,
        method: str,
        params: dict[str, Any] | None = None,
        *,
        timeout_s: float | None = None,
    ) -> Any:
        if not self.is_alive:
            raise MCPProtocolError(f"MCP server '{self.spec.name}' is not running")

        req_id = self._next_id
        self._next_id += 1
        loop = asyncio.get_running_loop()
        fut: asyncio.Future[Any] = loop.create_future()
        self._pending[req_id] = fut

        payload: dict[str, Any] = {"jsonrpc": "2.0", "id": req_id, "method": method}
        if params is not None:
            payload["params"] = params

        try:
            await self._send(payload)
            return await asyncio.wait_for(fut, timeout=timeout_s or self.spec.call_timeout_s)
        except TimeoutError as exc:
            self._pending.pop(req_id, None)
            raise TimeoutError(
                f"MCP request '{self.spec.name}.{method}' timed out after {timeout_s or self.spec.call_timeout_s:.2f}s"
            ) from exc
        except BaseException:
            self._pending.pop(req_id, None)
            raise

    async def _send(self, payload: dict[str, Any]) -> None:
        if self.proc is None or self.proc.stdin is None:
            raise MCPProtocolError(f"MCP server '{self.spec.name}' stdin is unavailable")
        raw = (json.dumps(payload, ensure_ascii=False, separators=(",", ":")) + "\n").encode("utf-8")
        async with self._write_lock:
            self.proc.stdin.write(raw)
            await self.proc.stdin.drain()

    async def _read_stdout(self) -> None:
        assert self.proc is not None and self.proc.stdout is not None
        try:
            while True:
                line = await self.proc.stdout.readline()
                if not line:
                    break
                text = line.decode("utf-8", errors="replace").strip()
                if not text:
                    continue
                try:
                    msg = json.loads(text)
                except json.JSONDecodeError:
                    continue
                req_id = msg.get("id")
                if req_id is None:
                    continue
                fut = self._pending.pop(req_id, None)
                if fut is None or fut.done():
                    continue
                if "error" in msg and msg["error"] is not None:
                    err = msg["error"]
                    code = err.get("code", -32000)
                    em = err.get("message", "unknown MCP error")
                    fut.set_exception(MCPProtocolError(f"JSON-RPC error {code}: {em}"))
                else:
                    fut.set_result(msg.get("result"))
        except asyncio.CancelledError:
            raise
        finally:
            self._fail_all_pending(
                MCPProtocolError(f"MCP server '{self.spec.name}' closed stdout unexpectedly")
            )

    async def _read_stderr(self) -> None:
        assert self.proc is not None and self.proc.stderr is not None
        try:
            while True:
                line = await self.proc.stderr.readline()
                if not line:
                    break
                text = line.decode("utf-8", errors="replace").strip()
                if text:
                    self._stderr_tail.append(text)
        except asyncio.CancelledError:
            raise

    def _fail_all_pending(self, exc: Exception) -> None:
        pending = list(self._pending.values())
        self._pending.clear()
        for fut in pending:
            if not fut.done():
                fut.set_exception(exc)

    async def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        self._fail_all_pending(MCPProtocolError(f"MCP server '{self.spec.name}' stopped"))

        proc = self.proc
        if proc is not None:
            if proc.stdin is not None:
                try:
                    proc.stdin.close()
                except Exception:
                    pass

            if proc.returncode is None:
                try:
                    await asyncio.wait_for(proc.wait(), timeout=0.8)
                except TimeoutError:
                    try:
                        proc.terminate()
                        await asyncio.wait_for(proc.wait(), timeout=0.8)
                    except TimeoutError:
                        await _force_kill_process_tree(proc)

        for task in (self._stdout_task, self._stderr_task):
            if task is not None and not task.done():
                task.cancel()
        tasks = [t for t in (self._stdout_task, self._stderr_task) if t is not None]
        if tasks:
            await asyncio.gather(*tasks, return_exceptions=True)


async def _force_kill_process_tree(proc: asyncio.subprocess.Process) -> None:
    """Ensure lingering child process trees are terminated cleanly across platforms."""
    if proc.returncode is not None:
        return
    if sys.platform == "win32" and proc.pid is not None:
        try:
            killer = await asyncio.create_subprocess_exec(
                "taskkill",
                "/PID",
                str(proc.pid),
                "/T",
                "/F",
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
            )
            await asyncio.wait_for(killer.wait(), timeout=2.0)
        except Exception:
            try:
                proc.kill()
            except ProcessLookupError:
                pass
    else:
        try:
            proc.kill()
        except ProcessLookupError:
            pass
    try:
        await asyncio.wait_for(proc.wait(), timeout=2.0)
    except TimeoutError:
        pass


@dataclass(slots=True)
class _ServerSession:
    client: _StdioMCPClient
    in_flight: int = 0
    started_at: float = field(default_factory=time.monotonic)
    last_used_at: float = field(default_factory=time.monotonic)
    idle_handle: asyncio.TimerHandle | None = None


class LazyMCPBroker:
    """Lazy-loading MCP gateway with Singleflight cold-start protection and idle TTL reaping."""

    def __init__(
        self,
        servers: list[MCPServerSpec] | None = None,
        *,
        cache_path: str | Path | None = None,
    ) -> None:
        self._specs: dict[str, MCPServerSpec] = {}
        for spec in servers or []:
            self.register(spec)
        self._cache_path = Path(cache_path) if cache_path is not None else None
        self._tool_cache: dict[str, list[dict[str, Any]]] = self._load_cache()
        self._sessions: dict[str, _ServerSession] = {}
        self._sf = AsyncSingleflight()
        self._total_spawns = 0
        self._total_reaps = 0
        self._cache_hits = 0
        self._cache_misses = 0

    async def __aenter__(self) -> LazyMCPBroker:
        return self

    async def __aexit__(self, *_: object) -> None:
        await self.aclose()

    def register(self, spec: MCPServerSpec) -> None:
        """Register an MCP server without starting its subprocess."""
        self._specs[spec.name] = spec

    def seed_tool_cache(self, server_name: str, tools: list[ToolSchema]) -> None:
        """Pre-populate cold schema cache so discovery never needs to spawn the server."""
        self._tool_cache[server_name] = [t.to_dict() for t in tools]
        self._save_cache()

    def list_servers(self) -> list[dict[str, Any]]:
        """List all registered servers along with live/cached status (0 subprocesses spawned)."""
        rows: list[dict[str, Any]] = []
        for name, spec in self._specs.items():
            sess = self._sessions.get(name)
            running = sess is not None and sess.client.is_alive
            rows.append(
                {
                    "name": name,
                    "description": spec.description,
                    "tags": list(spec.tags),
                    "running": running,
                    "pid": sess.client.pid if running and sess is not None else None,
                    "in_flight": sess.in_flight if running and sess is not None else 0,
                    "cached_tool_count": len(self._tool_cache.get(name, [])),
                    "idle_ttl_s": spec.idle_ttl_s,
                }
            )
        return rows

    async def list_tools(self, server_name: str, *, refresh: bool = False) -> list[ToolSchema]:
        """Return tool schemas from cache when warm, or lazily query the MCP server."""
        self._require_spec(server_name)
        if not refresh and server_name in self._tool_cache:
            self._cache_hits += 1
            return [self._schema_from_dict(server_name, d) for d in self._tool_cache[server_name]]

        self._cache_misses += 1
        session = await self._ensure_session(server_name)
        self._begin_use(session)
        try:
            result = await session.client.request("tools/list", {})
            raw_tools = result.get("tools", []) if isinstance(result, dict) else []
            schemas = [
                ToolSchema(
                    server=server_name,
                    name=str(item["name"]),
                    description=str(item.get("description", "")),
                    input_schema=dict(item.get("inputSchema", {})),
                )
                for item in raw_tools
            ]
            self._tool_cache[server_name] = [s.to_dict() for s in schemas]
            self._save_cache()
            return schemas
        finally:
            self._end_use(server_name, session)

    async def call_tool(
        self,
        server_name: str,
        tool_name: str,
        arguments: dict[str, Any] | None = None,
        *,
        timeout_s: float | None = None,
    ) -> Any:
        """Lazily spawn (via Singleflight) and invoke a tool on ``server_name``."""
        spec = self._require_spec(server_name)
        session = await self._ensure_session(server_name)
        self._begin_use(session)
        try:
            return await session.client.request(
                "tools/call",
                {"name": tool_name, "arguments": arguments or {}},
                timeout_s=timeout_s or spec.call_timeout_s,
            )
        except MCPProtocolError:
            if not session.client.is_alive:
                await self.stop_server(server_name, reason="crashed")
            raise
        finally:
            self._end_use(server_name, session)

    async def stop_server(self, server_name: str, *, reason: str = "manual") -> dict[str, Any]:
        """Gracefully stop a running MCP server and reap its process."""
        sess = self._sessions.pop(server_name, None)
        if sess is None:
            return {"server": server_name, "stopped": False, "reason": "not_running"}

        self._cancel_idle_timer(sess)
        pid = sess.client.pid
        await sess.client.close()
        self._total_reaps += 1
        return {"server": server_name, "stopped": True, "reason": reason, "pid": pid}

    async def aclose(self) -> None:
        """Stop all running child MCP servers."""
        names = list(self._sessions.keys())
        if names:
            await asyncio.gather(*(self.stop_server(n, reason="shutdown") for n in names))

    def stats(self) -> BrokerStats:
        """Return live broker metrics."""
        running = {
            name: sess.client.pid
            for name, sess in self._sessions.items()
            if sess.client.is_alive
        }
        return BrokerStats(
            registered_servers=len(self._specs),
            running_servers=running,
            total_spawns=self._total_spawns,
            total_reaps=self._total_reaps,
            cache_hits=self._cache_hits,
            cache_misses=self._cache_misses,
            singleflight=self._sf.stats(),
        )

    def meta_tool_schemas(self) -> list[dict[str, Any]]:
        """Return the 4 compact meta-tool JSON schemas for LLM prompt mounting."""
        return [
            {
                "name": "broker_list_servers",
                "description": "List available lazy MCP servers and their status.",
                "parameters": {"type": "object", "properties": {}},
            },
            {
                "name": "broker_list_tools",
                "description": "Inspect tool schemas for a specific MCP server (reads cache without spawning).",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "server": {"type": "string"},
                        "refresh": {"type": "boolean", "default": False},
                    },
                    "required": ["server"],
                },
            },
            {
                "name": "broker_call_tool",
                "description": "Lazily start (if needed) and invoke a tool on an MCP server.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "server": {"type": "string"},
                        "tool": {"type": "string"},
                        "arguments": {"type": "object"},
                    },
                    "required": ["server", "tool"],
                },
            },
            {
                "name": "broker_stop_server",
                "description": "Explicitly stop an idle MCP server to reclaim resources immediately.",
                "parameters": {
                    "type": "object",
                    "properties": {"server": {"type": "string"}},
                    "required": ["server"],
                },
            },
        ]

    def as_meta_tools(self) -> dict[str, Callable[[dict[str, Any]], Awaitable[str]]]:
        """Return async tool handlers directly compatible with BoundedAgentLoop."""

        async def _list_servers(_: dict[str, Any]) -> str:
            return json.dumps(self.list_servers(), ensure_ascii=False)

        async def _list_tools(args: dict[str, Any]) -> str:
            schemas = await self.list_tools(
                str(args["server"]),
                refresh=bool(args.get("refresh", False)),
            )
            return json.dumps([s.to_dict() for s in schemas], ensure_ascii=False)

        async def _call_tool(args: dict[str, Any]) -> str:
            res = await self.call_tool(
                str(args["server"]),
                str(args["tool"]),
                dict(args.get("arguments") or {}),
            )
            return json.dumps(res, ensure_ascii=False)

        async def _stop_server(args: dict[str, Any]) -> str:
            res = await self.stop_server(str(args["server"]), reason="tool_request")
            return json.dumps(res, ensure_ascii=False)

        return {
            "broker_list_servers": _list_servers,
            "broker_list_tools": _list_tools,
            "broker_call_tool": _call_tool,
            "broker_stop_server": _stop_server,
        }

    def _require_spec(self, server_name: str) -> MCPServerSpec:
        spec = self._specs.get(server_name)
        if spec is None:
            available = ", ".join(sorted(self._specs))
            raise KeyError(f"Unknown MCP server '{server_name}'. Registered: [{available}]")
        return spec

    async def _ensure_session(self, server_name: str) -> _ServerSession:
        existing = self._sessions.get(server_name)
        if existing is not None and existing.client.is_alive:
            return existing

        spec = self._require_spec(server_name)

        async def _spawn() -> _ServerSession:
            # Double-check after winning Singleflight
            live = self._sessions.get(server_name)
            if live is not None and live.client.is_alive:
                return live
            if live is not None:
                await self.stop_server(server_name, reason="stale")
            client = _StdioMCPClient(spec)
            await client.start()
            sess = _ServerSession(client=client)
            self._sessions[server_name] = sess
            self._total_spawns += 1
            return sess

        return await self._sf.do(f"connect:{server_name}", _spawn)

    def _begin_use(self, session: _ServerSession) -> None:
        self._cancel_idle_timer(session)
        session.in_flight += 1
        session.last_used_at = time.monotonic()

    def _end_use(self, server_name: str, session: _ServerSession) -> None:
        session.in_flight = max(0, session.in_flight - 1)
        session.last_used_at = time.monotonic()
        if session.in_flight == 0 and self._sessions.get(server_name) is session:
            self._schedule_idle_reap(server_name, session)

    def _cancel_idle_timer(self, session: _ServerSession) -> None:
        if session.idle_handle is not None:
            session.idle_handle.cancel()
            session.idle_handle = None

    def _schedule_idle_reap(self, server_name: str, session: _ServerSession) -> None:
        self._cancel_idle_timer(session)
        spec = self._specs.get(server_name)
        if spec is None or spec.idle_ttl_s <= 0:
            return
        loop = asyncio.get_running_loop()

        def _trigger_reap() -> None:
            if session.in_flight > 0 or self._sessions.get(server_name) is not session:
                return
            asyncio.create_task(self.stop_server(server_name, reason="idle_ttl"))

        session.idle_handle = loop.call_later(spec.idle_ttl_s, _trigger_reap)

    def _load_cache(self) -> dict[str, list[dict[str, Any]]]:
        if self._cache_path is None or not self._cache_path.exists():
            return {}
        try:
            raw = json.loads(self._cache_path.read_text(encoding="utf-8"))
            if isinstance(raw, dict):
                return raw
        except (OSError, json.JSONDecodeError):
            pass
        return {}

    def _save_cache(self) -> None:
        if self._cache_path is None:
            return
        self._cache_path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self._cache_path.with_name(f"{self._cache_path.name}.{os.getpid()}.{time.time_ns()}.tmp")
        tmp.write_text(json.dumps(self._tool_cache, ensure_ascii=False, indent=2), encoding="utf-8")
        os.replace(tmp, self._cache_path)

    @staticmethod
    def _schema_from_dict(server_name: str, data: dict[str, Any]) -> ToolSchema:
        return ToolSchema(
            server=server_name,
            name=str(data["name"]),
            description=str(data.get("description", "")),
            input_schema=dict(data.get("inputSchema", data.get("input_schema", {}))),
        )

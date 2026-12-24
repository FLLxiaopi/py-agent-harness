"""Zero-dependency JSON-RPC 2.0 stdio MCP server for tests, demos, and benchmarks.

Implements the core MCP stdio lifecycle:
- ``initialize``
- ``notifications/initialized``
- ``tools/list``
- ``tools/call``

Run directly via ``python -m examples.mock_mcp_server`` (communicates over stdin/stdout).
Optional environment variables:
- ``MOCK_MCP_STARTUP_DELAY_MS``: simulate realistic cold-start overhead (default: 0)
- ``MOCK_MCP_SERVER_LABEL``: label included in tool outputs (default: "demo-mcp")
"""

from __future__ import annotations

import json
import os
import sys
import time
from typing import Any

TOOLS: list[dict[str, Any]] = [
    {
        "name": "kv_get",
        "description": "Fetch a value from an in-memory key-value catalog.",
        "inputSchema": {
            "type": "object",
            "properties": {"key": {"type": "string", "description": "Catalog key to look up."}},
            "required": ["key"],
        },
    },
    {
        "name": "math_add",
        "description": "Add two numbers deterministically and return the sum plus server PID.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "a": {"type": "number"},
                "b": {"type": "number"},
                "delay_ms": {"type": "integer", "default": 0},
            },
            "required": ["a", "b"],
        },
    },
    {
        "name": "server_info",
        "description": "Return child process PID and label to verify Singleflight reuse.",
        "inputSchema": {"type": "object", "properties": {}},
    },
    {
        "name": "flaky_query",
        "description": "Always raises an upstream timeout error to test circuit breaking.",
        "inputSchema": {
            "type": "object",
            "properties": {"query": {"type": "string"}},
            "required": ["query"],
        },
    },
]

KV_STORE = {
    "service:orders": {"owner": "platform-team", "slo_p99_ms": 180, "tier": "critical"},
    "service:search": {"owner": "retrieval-team", "slo_p99_ms": 120, "tier": "high"},
    "policy:deploy": {"requires_hitl": True, "window_utc": "02:00-06:00"},
}


def _respond(msg_id: Any, *, result: Any = None, error: dict[str, Any] | None = None) -> None:
    payload: dict[str, Any] = {"jsonrpc": "2.0", "id": msg_id}
    if error is not None:
        payload["error"] = error
    else:
        payload["result"] = result
    sys.stdout.write(json.dumps(payload, ensure_ascii=False, separators=(",", ":")) + "\n")
    sys.stdout.flush()


def _handle_tool_call(name: str, args: dict[str, Any], label: str) -> dict[str, Any]:
    if name == "kv_get":
        key = str(args.get("key", ""))
        val = KV_STORE.get(key)
        if val is None:
            return {"content": [{"type": "text", "text": json.dumps({"found": False, "key": key})}]}
        return {"content": [{"type": "text", "text": json.dumps({"found": True, "key": key, "value": val})}]}

    if name == "math_add":
        delay_ms = int(args.get("delay_ms", 0))
        if delay_ms > 0:
            time.sleep(delay_ms / 1000.0)
        total = float(args["a"]) + float(args["b"])
        return {
            "content": [
                {
                    "type": "text",
                    "text": json.dumps({"sum": total, "pid": os.getpid(), "server": label}),
                }
            ]
        }

    if name == "server_info":
        return {
            "content": [
                {
                    "type": "text",
                    "text": json.dumps({"pid": os.getpid(), "server": label}),
                }
            ]
        }

    if name == "flaky_query":
        raise RuntimeError(f"upstream dependency unavailable for query={args.get('query', '')!r}")

    raise KeyError(f"unknown tool: {name}")


def main() -> None:
    startup_delay_ms = int(os.environ.get("MOCK_MCP_STARTUP_DELAY_MS", "0"))
    label = os.environ.get("MOCK_MCP_SERVER_LABEL", "demo-mcp")
    if startup_delay_ms > 0:
        time.sleep(startup_delay_ms / 1000.0)

    for raw_line in sys.stdin:
        line = raw_line.strip()
        if not line:
            continue
        try:
            req = json.loads(line)
        except json.JSONDecodeError:
            continue

        msg_id = req.get("id")
        method = req.get("method")
        params = req.get("params") or {}

        # Notifications do not carry an id and expect no reply
        if msg_id is None:
            continue

        try:
            if method == "initialize":
                _respond(
                    msg_id,
                    result={
                        "protocolVersion": "2024-11-05",
                        "capabilities": {"tools": {}},
                        "serverInfo": {"name": label, "version": "0.1.0"},
                    },
                )
            elif method == "tools/list":
                _respond(msg_id, result={"tools": TOOLS})
            elif method == "tools/call":
                res = _handle_tool_call(
                    str(params.get("name", "")),
                    dict(params.get("arguments") or {}),
                    label,
                )
                _respond(msg_id, result=res)
            else:
                _respond(msg_id, error={"code": -32601, "message": f"Method not found: {method}"})
        except Exception as exc:
            _respond(msg_id, error={"code": -32000, "message": str(exc)})


if __name__ == "__main__":
    main()

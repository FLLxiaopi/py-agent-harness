"""Offline real-HTTP integration tests for OpenAICompatClient + BoundedAgentLoop + LazyMCPBroker."""

from __future__ import annotations

import json
import sys
import tempfile
import threading
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from py_agent_harness import (  # noqa: E402
    BoundedAgentLoop,
    LazyMCPBroker,
    LoopBudget,
    LoopStatus,
    MCPServerSpec,
    OpenAICompatClient,
    OpenAICompatConfig,
    OpenAICompatError,
    PrefixCacheContextAssembler,
    format_openai_tools,
    parse_openai_response,
    serialize_messages_for_openai,
)
from py_agent_harness.openai_compat import httpx as maybe_httpx  # noqa: E402


class _MockOpenAIServer:
    """In-process local HTTP server speaking /v1/chat/completions for deterministic offline tests."""

    def __init__(self, script: list[tuple[int, dict[str, Any], dict[str, str]]]) -> None:
        self.script = list(script)
        self.received_requests: list[dict[str, Any]] = []
        self.received_headers: list[dict[str, str]] = []
        outer = self

        class _Handler(BaseHTTPRequestHandler):
            def do_POST(self) -> None:  # noqa: N802
                length = int(self.headers.get("Content-Length", "0"))
                raw = self.rfile.read(length).decode("utf-8")
                outer.received_requests.append(json.loads(raw))
                outer.received_headers.append({k.lower(): v for k, v in self.headers.items()})

                if not outer.script:
                    status, payload, extra_hdrs = 500, {"error": "script exhausted"}, {}
                else:
                    status, payload, extra_hdrs = outer.script.pop(0)

                body = json.dumps(payload).encode("utf-8")
                self.send_response(status)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                for hk, hv in extra_hdrs.items():
                    self.send_header(hk, hv)
                self.end_headers()
                self.wfile.write(body)

            def log_message(self, format: str, *args: object) -> None:  # noqa: A002
                return

        self._httpd = ThreadingHTTPServer(("127.0.0.1", 0), _Handler)
        self._thread = threading.Thread(target=self._httpd.serve_forever, daemon=True)

    @property
    def base_url(self) -> str:
        host, port = self._httpd.server_address
        return f"http://{host}:{port}/v1"

    def __enter__(self) -> _MockOpenAIServer:
        self._thread.start()
        return self

    def __exit__(self, *_: object) -> None:
        self._httpd.shutdown()
        self._httpd.server_close()
        self._thread.join(timeout=2.0)


class TestOpenAICompatAdapter(unittest.IsolatedAsyncioTestCase):
    async def _run_full_http_plus_mcp_flow(self, *, force_stdlib: bool) -> None:
        script = [
            # Turn 1: model requests broker_call_tool -> catalog-mcp.math_add
            (
                200,
                {
                    "id": "chatcmpl-1",
                    "choices": [
                        {
                            "index": 0,
                            "message": {
                                "role": "assistant",
                                "content": None,
                                "tool_calls": [
                                    {
                                        "id": "call_math_1",
                                        "type": "function",
                                        "function": {
                                            "name": "broker_call_tool",
                                            "arguments": json.dumps(
                                                {
                                                    "server": "catalog-mcp",
                                                    "tool": "math_add",
                                                    "arguments": {"a": 180, "b": 40},
                                                }
                                            ),
                                        },
                                    }
                                ],
                            },
                            "finish_reason": "tool_calls",
                        }
                    ],
                    "usage": {"prompt_tokens": 120, "completion_tokens": 30},
                },
                {},
            ),
            # Turn 2: model consumes tool output and replies
            (
                200,
                {
                    "id": "chatcmpl-2",
                    "choices": [
                        {
                            "index": 0,
                            "message": {"role": "assistant", "content": "Threshold is 220ms."},
                            "finish_reason": "stop",
                        }
                    ],
                    "usage": {"prompt_tokens": 190, "completion_tokens": 12},
                },
                {},
            ),
        ]

        with tempfile.TemporaryDirectory() as tmp, _MockOpenAIServer(script) as srv:
            spec = MCPServerSpec(
                name="catalog-mcp",
                command=(sys.executable, "-m", "examples.mock_mcp_server"),
                cwd=str(ROOT),
                idle_ttl_s=5.0,
            )
            async with LazyMCPBroker([spec], cache_path=Path(tmp) / "cache.json") as broker:
                cfg = OpenAICompatConfig(
                    base_url=srv.base_url,
                    model="deepseek-chat",
                    api_key="test-bearer-token-xyz",
                    timeout_s=5.0,
                    max_retries=1,
                )
                async with OpenAICompatClient(
                    cfg,
                    tools=broker.meta_tool_schemas(),
                    force_stdlib=force_stdlib,
                ) as client:
                    runner = BoundedAgentLoop(
                        llm_fn=client,
                        tools=broker.as_meta_tools(),
                        budget=LoopBudget(max_steps=4, total_timeout_s=10.0),
                        context_assembler=PrefixCacheContextAssembler(),
                        max_context_tokens=4096,
                    )
                    res = await runner.run(
                        [{"role": "user", "content": "Add 180 and 40"}],
                        static_system={"role": "system", "content": "Use lazy broker."},
                    )

            self.assertEqual(res.status, LoopStatus.OK)
            self.assertEqual(res.answer, "Threshold is 220ms.")
            self.assertEqual(res.steps_executed, 2)
            self.assertEqual(res.total_prompt_tokens, 310)
            self.assertEqual(res.total_completion_tokens, 42)

            # Verify wire protocol compliance on both HTTP requests
            self.assertEqual(len(srv.received_requests), 2)
            self.assertEqual(
                srv.received_headers[0]["authorization"],
                "Bearer test-bearer-token-xyz",
            )
            self.assertEqual(len(srv.received_requests[0]["tools"]), 4)
            self.assertEqual(srv.received_requests[0]["tools"][0]["type"], "function")

            # Turn 2 must carry properly serialized assistant.tool_calls (JSON string arguments) + tool output
            turn2_msgs = srv.received_requests[1]["messages"]
            asst_msg = [m for m in turn2_msgs if m["role"] == "assistant"][0]
            self.assertIsInstance(asst_msg["tool_calls"][0]["function"]["arguments"], str)
            tool_msg = [m for m in turn2_msgs if m["role"] == "tool"][0]
            self.assertEqual(tool_msg["tool_call_id"], "call_math_1")
            self.assertIn("220.0", tool_msg["content"])

    async def test_e2e_real_http_stdlib_fallback(self) -> None:
        await self._run_full_http_plus_mcp_flow(force_stdlib=True)

    async def test_e2e_real_http_httpx_if_available(self) -> None:
        if maybe_httpx is None:
            self.skipTest("httpx not installed in environment")
        await self._run_full_http_plus_mcp_flow(force_stdlib=False)

    async def test_retries_on_429_and_503_then_succeeds(self) -> None:
        script = [
            (429, {"error": "rate limited"}, {"Retry-After": "0.02"}),
            (503, {"error": "backend busy"}, {}),
            (
                200,
                {
                    "choices": [{"message": {"role": "assistant", "content": "recovered"}}],
                    "usage": {"prompt_tokens": 10, "completion_tokens": 5},
                },
                {},
            ),
        ]
        with _MockOpenAIServer(script) as srv:
            cfg = OpenAICompatConfig(
                base_url=srv.base_url,
                model="local-model",
                max_retries=2,
                retry_base_delay_s=0.02,
            )
            async with OpenAICompatClient(cfg, force_stdlib=True) as client:
                resp = await client([{"role": "user", "content": "hi"}])
            self.assertEqual(resp.content, "recovered")
            self.assertEqual(len(srv.received_requests), 3)

    async def test_401_fails_fast_without_leaking_api_key(self) -> None:
        secret = "sk-super-secret-do-not-leak-999"
        script = [(401, {"error": {"message": "invalid api key"}}, {})]
        with _MockOpenAIServer(script) as srv:
            cfg = OpenAICompatConfig(
                base_url=srv.base_url,
                model="deepseek-chat",
                api_key=secret,
                max_retries=3,
                retry_base_delay_s=0.01,
            )
            async with OpenAICompatClient(cfg, force_stdlib=True) as client:
                with self.assertRaises(OpenAICompatError) as ctx:
                    await client([{"role": "user", "content": "hi"}])
            self.assertEqual(ctx.exception.status_code, 401)
            self.assertNotIn(secret, str(ctx.exception))
            self.assertEqual(len(srv.received_requests), 1)  # did NOT retry 401

    def test_malformed_tool_arguments_and_wire_helpers(self) -> None:
        parsed = parse_openai_response(
            {
                "choices": [
                    {
                        "message": {
                            "role": "assistant",
                            "content": None,
                            "tool_calls": [
                                {
                                    "id": "bad_1",
                                    "type": "function",
                                    "function": {"name": "kv_get", "arguments": "{broken_json"},
                                }
                            ],
                        }
                    }
                ]
            }
        )
        self.assertEqual(parsed.content, "")
        self.assertEqual(len(parsed.tool_calls), 1)
        self.assertIn("_parse_error", parsed.tool_calls[0].arguments)

        wire = serialize_messages_for_openai(
            [
                {
                    "role": "assistant",
                    "content": "",
                    "tool_calls": [{"id": "c1", "name": "ping", "arguments": {"x": 1}}],
                }
            ]
        )
        self.assertEqual(wire[0]["tool_calls"][0]["function"]["arguments"], '{"x":1}')

        tools = format_openai_tools([{"name": "t1", "description": "d1", "parameters": {"type": "object"}}])
        self.assertEqual(tools[0]["type"], "function")
        self.assertEqual(tools[0]["function"]["name"], "t1")


if __name__ == "__main__":
    unittest.main()

"""Integration tests for LazyMCPBroker over real JSON-RPC 2.0 stdio subprocesses."""

from __future__ import annotations

import asyncio
import json
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from py_agent_harness import LazyMCPBroker, MCPServerSpec, ToolSchema  # noqa: E402


def _make_spec(
    name: str = "demo",
    *,
    idle_ttl_s: float = 5.0,
    startup_delay_ms: int = 40,
    call_timeout_s: float = 5.0,
) -> MCPServerSpec:
    return MCPServerSpec(
        name=name,
        description="Stdio JSON-RPC 2.0 test server",
        command=(sys.executable, "-m", "examples.mock_mcp_server"),
        cwd=str(ROOT),
        env={
            "MOCK_MCP_STARTUP_DELAY_MS": str(startup_delay_ms),
            "MOCK_MCP_SERVER_LABEL": name,
        },
        idle_ttl_s=idle_ttl_s,
        call_timeout_s=call_timeout_s,
        tags=("test",),
    )


class TestLazyMCPBroker(unittest.IsolatedAsyncioTestCase):
    async def test_cold_discovery_spawns_zero_subprocesses(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            cache_path = Path(tmp) / "tool-cache.json"
            async with LazyMCPBroker([_make_spec("cold-srv")], cache_path=cache_path) as broker:
                broker.seed_tool_cache(
                    "cold-srv",
                    [ToolSchema("cold-srv", "kv_get", "Lookup key", {"type": "object"})],
                )
                servers = broker.list_servers()
                self.assertEqual(len(servers), 1)
                self.assertFalse(servers[0]["running"])
                self.assertEqual(servers[0]["cached_tool_count"], 1)

                tools = await broker.list_tools("cold-srv")
                self.assertEqual([t.name for t in tools], ["kv_get"])
                self.assertEqual(broker.stats().total_spawns, 0)
                self.assertEqual(broker.stats().cache_hits, 1)

    async def test_singleflight_cold_start_spawns_only_one_subprocess(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            async with LazyMCPBroker(
                [_make_spec("sf-srv", startup_delay_ms=80)],
                cache_path=Path(tmp) / "tool-cache.json",
            ) as broker:
                results = await asyncio.gather(
                    *(broker.call_tool("sf-srv", "math_add", {"a": i, "b": 2}) for i in range(25))
                )
                payloads = [json.loads(r["content"][0]["text"]) for r in results]
                sums = [p["sum"] for p in payloads]
                pids = {p["pid"] for p in payloads}

                self.assertEqual(sums, [float(i + 2) for i in range(25)])
                self.assertEqual(len(pids), 1)

                stats = broker.stats()
                self.assertEqual(stats.total_spawns, 1)
                self.assertEqual(stats.singleflight.executions, 1)
                self.assertEqual(stats.singleflight.deduped_calls, 24)

    async def test_atomic_tool_cache_persists_across_restarts(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            cache_path = Path(tmp) / "tool-cache.json"
            async with LazyMCPBroker([_make_spec("cache-srv")], cache_path=cache_path) as b1:
                tools_1 = await b1.list_tools("cache-srv", refresh=True)
                self.assertGreaterEqual(len(tools_1), 4)
                self.assertEqual(b1.stats().total_spawns, 1)

            # New broker instance reads persisted atomic cache without spawning
            async with LazyMCPBroker([_make_spec("cache-srv")], cache_path=cache_path) as b2:
                tools_2 = await b2.list_tools("cache-srv")
                self.assertEqual({t.name for t in tools_2}, {t.name for t in tools_1})
                self.assertEqual(b2.stats().total_spawns, 0)
                self.assertEqual(b2.stats().cache_hits, 1)

    async def test_idle_ttl_respects_in_flight_calls_and_reaps_afterward(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            spec = _make_spec("ttl-srv", idle_ttl_s=0.25, startup_delay_ms=20)
            async with LazyMCPBroker([spec], cache_path=Path(tmp) / "cache.json") as broker:
                # In-flight call lasts 400ms (> 250ms idle_ttl): must NOT be killed mid-flight
                res = await broker.call_tool("ttl-srv", "math_add", {"a": 7, "b": 8, "delay_ms": 400})
                self.assertEqual(json.loads(res["content"][0]["text"])["sum"], 15.0)
                self.assertIn("ttl-srv", broker.stats().running_servers)

                # Wait past idle_ttl_s so reaper shuts down child cleanly
                await asyncio.sleep(0.45)
                stats = broker.stats()
                self.assertEqual(stats.running_servers, {})
                self.assertEqual(stats.total_reaps, 1)

    async def test_timeout_and_unknown_server_errors(self) -> None:
        async with LazyMCPBroker([_make_spec("timeout-srv", call_timeout_s=0.15)]) as broker:
            with self.assertRaises(KeyError):
                await broker.call_tool("nonexistent", "math_add", {"a": 1, "b": 1})

            with self.assertRaises(TimeoutError):
                await broker.call_tool(
                    "timeout-srv",
                    "math_add",
                    {"a": 1, "b": 2, "delay_ms": 600},
                    timeout_s=0.15,
                )

    async def test_meta_tools_adapter_full_lifecycle(self) -> None:
        async with LazyMCPBroker([_make_spec("meta-srv", startup_delay_ms=10)]) as broker:
            handlers = broker.as_meta_tools()
            self.assertEqual(len(broker.meta_tool_schemas()), 4)

            srvs = json.loads(await handlers["broker_list_servers"]({}))
            self.assertEqual(srvs[0]["name"], "meta-srv")
            self.assertFalse(srvs[0]["running"])

            call_out = json.loads(
                await handlers["broker_call_tool"](
                    {"server": "meta-srv", "tool": "kv_get", "arguments": {"key": "service:orders"}}
                )
            )
            val = json.loads(call_out["content"][0]["text"])
            self.assertTrue(val["found"])
            self.assertEqual(val["value"]["tier"], "critical")

            stop_out = json.loads(await handlers["broker_stop_server"]({"server": "meta-srv"}))
            self.assertTrue(stop_out["stopped"])
            self.assertEqual(broker.stats().running_servers, {})


if __name__ == "__main__":
    unittest.main()

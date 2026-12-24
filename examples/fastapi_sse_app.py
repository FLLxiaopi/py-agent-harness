"""Optional FastAPI + AsyncIO SSE streaming reference adapter.

Demonstrates production serving patterns on top of py-agent-harness:
- Lifespan-managed ``LazyMCPBroker`` (clean child process reaping on shutdown).
- Per-session generation token (``generation_id``) that supersedes stale streams on rapid user re-sends.
- Cooperative disconnect detection (``request.is_disconnected()``) propagating ``CancelledError`` cleanly.

Install optional dependencies to run:
    pip install "py-agent-harness[server]"
    uvicorn examples.fastapi_sse_app:app --host 0.0.0.0 --port 8000
"""

from __future__ import annotations

import asyncio
import json
import sys
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

from py_agent_harness import (
    BoundedAgentLoop,
    LLMResponse,
    LazyMCPBroker,
    LoopBudget,
    MCPServerSpec,
    PrefixCacheContextAssembler,
    ToolCall,
)

try:
    from fastapi import FastAPI, Request
    from fastapi.responses import StreamingResponse
    from pydantic import BaseModel, Field
except ImportError as exc:  # pragma: no cover - optional server extra
    raise ImportError(
        "FastAPI server example requires optional extras: pip install 'py-agent-harness[server]'"
    ) from exc


ROOT = Path(__file__).resolve().parents[1]


class RunRequest(BaseModel):
    session_id: str = Field(..., min_length=1, max_length=64)
    prompt: str = Field(..., min_length=1, max_length=4000)


class SessionGenerationGuard:
    """Cancels in-flight tasks for the same session_id when a newer turn supersedes it."""

    def __init__(self) -> None:
        self._generations: dict[str, int] = {}
        self._active_tasks: dict[str, asyncio.Task[Any]] = {}

    def begin(self, session_id: str, task: asyncio.Task[Any]) -> int:
        prev = self._active_tasks.get(session_id)
        if prev is not None and not prev.done():
            prev.cancel()
        gen = self._generations.get(session_id, 0) + 1
        self._generations[session_id] = gen
        self._active_tasks[session_id] = task
        return gen

    def is_current(self, session_id: str, generation: int) -> bool:
        return self._generations.get(session_id) == generation


broker = LazyMCPBroker(
    servers=[
        MCPServerSpec(
            name="catalog-mcp",
            description="Sample stdio MCP server",
            command=(sys.executable, "-m", "examples.mock_mcp_server"),
            cwd=str(ROOT),
            idle_ttl_s=120.0,
        )
    ]
)
guard = SessionGenerationGuard()


@asynccontextmanager
async def lifespan(_: FastAPI) -> AsyncIterator[None]:
    try:
        yield
    finally:
        await broker.aclose()


app = FastAPI(title="py-agent-harness SSE Demo", version="0.2.0", lifespan=lifespan)


@app.get("/healthz")
async def healthz() -> dict[str, Any]:
    s = broker.stats()
    return {
        "status": "ok",
        "registered_servers": s.registered_servers,
        "running_servers": s.running_servers,
        "total_spawns": s.total_spawns,
        "total_reaps": s.total_reaps,
    }


def _sse(event: str, data: dict[str, Any]) -> str:
    return f"event: {event}\ndata: {json.dumps(data, ensure_ascii=False)}\n\n"


@app.post("/v1/agent/stream")
async def stream_agent(body: RunRequest, request: Request) -> StreamingResponse:
    """Stream Agent execution events over SSE with disconnect cancellation and generation fencing."""

    async def _run_loop() -> dict[str, Any]:
        step_counter = 0

        async def stub_llm(_: list[dict[str, Any]]) -> LLMResponse:
            nonlocal step_counter
            step_counter += 1
            if step_counter == 1:
                return LLMResponse(
                    content="Querying catalog-mcp lazily.",
                    tool_calls=[
                        ToolCall(
                            id="s1",
                            name="broker_call_tool",
                            arguments={
                                "server": "catalog-mcp",
                                "tool": "server_info",
                                "arguments": {},
                            },
                        )
                    ],
                    prompt_tokens=150,
                    completion_tokens=24,
                )
            return LLMResponse(
                content=f"Processed prompt safely: {body.prompt}",
                prompt_tokens=210,
                completion_tokens=28,
            )

        runner = BoundedAgentLoop(
            llm_fn=stub_llm,
            tools=broker.as_meta_tools(),
            budget=LoopBudget(max_steps=4, total_timeout_s=15.0),
            context_assembler=PrefixCacheContextAssembler(),
            max_context_tokens=2048,
        )
        res = await runner.run(
            [{"role": "user", "content": body.prompt}],
            static_system={"role": "system", "content": "Production-safe agent harness."},
        )
        return {
            "status": res.status.value,
            "answer": res.answer,
            "steps": res.steps_executed,
            "latency_ms": res.total_latency_ms,
        }

    task = asyncio.create_task(_run_loop())
    gen_id = guard.begin(body.session_id, task)

    async def _event_stream() -> AsyncIterator[str]:
        yield _sse("meta", {"session_id": body.session_id, "generation_id": gen_id})
        try:
            while not task.done():
                if await request.is_disconnected():
                    task.cancel()
                    return
                await asyncio.sleep(0.05)

            try:
                result = await task
            except asyncio.CancelledError:
                if not guard.is_current(body.session_id, gen_id):
                    yield _sse("superseded", {"generation_id": gen_id})
                    return
                raise
            if not guard.is_current(body.session_id, gen_id):
                yield _sse("superseded", {"generation_id": gen_id})
                return
            yield _sse("final", {"generation_id": gen_id, **result})
        except asyncio.CancelledError:
            if not task.done():
                task.cancel()
            raise

    return StreamingResponse(_event_stream(), media_type="text/event-stream")

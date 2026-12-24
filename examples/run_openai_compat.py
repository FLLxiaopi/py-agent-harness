"""Connect py-agent-harness to DeepSeek, Ollama, vLLM, or any OpenAI-compatible API.

Examples:
    # 1) DeepSeek API
    export OPENAI_BASE_URL="https://api.deepseek.com/v1"
    export OPENAI_MODEL="deepseek-chat"
    export OPENAI_API_KEY="sk-..."
    PYTHONPATH=src python -m examples.run_openai_compat

    # 2) Local Ollama (no API key required)
    export OPENAI_BASE_URL="http://127.0.0.1:11434/v1"
    export OPENAI_MODEL="qwen2.5:7b"
    PYTHONPATH=src python -m examples.run_openai_compat

    # 3) Local vLLM / SGLang
    export OPENAI_BASE_URL="http://127.0.0.1:8000/v1"
    export OPENAI_MODEL="Qwen/Qwen2.5-14B-Instruct"
    PYTHONPATH=src python -m examples.run_openai_compat
"""

from __future__ import annotations

import argparse
import asyncio
import sys
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from py_agent_harness import (  # noqa: E402
    BoundedAgentLoop,
    HITLApprovalHook,
    LazyMCPBroker,
    LoopBudget,
    MCPServerSpec,
    OpenAICompatClient,
    OpenAICompatConfig,
    PolicyGuardHook,
    PrefixCacheContextAssembler,
    ToolCall,
)

STATIC_SYSTEM_PROMPT = {
    "role": "system",
    "content": (
        "You are an operations reliability assistant. "
        "Use broker_list_servers / broker_list_tools / broker_call_tool lazily to inspect "
        "service catalog entries and perform exact arithmetic. Never guess numbers."
    ),
}


def _is_local_url(base_url: str) -> bool:
    host = (urlparse(base_url).hostname or "").lower()
    return host in {"localhost", "127.0.0.1", "::1"}


async def run_live(prompt: str, *, auto_approve_hitl: bool = False) -> None:
    config = OpenAICompatConfig.from_env(
        default_base_url="https://api.deepseek.com/v1",
        default_model="deepseek-chat",
    )

    if not config.api_key and not _is_local_url(config.base_url):
        print(
            "Missing API key for remote endpoint.\n"
            "Set OPENAI_API_KEY (or DEEPSEEK_API_KEY), or point OPENAI_BASE_URL to local "
            "Ollama/vLLM (e.g. http://127.0.0.1:11434/v1).",
            file=sys.stderr,
        )
        raise SystemExit(2)

    spec = MCPServerSpec(
        name="catalog-mcp",
        description="Local stdio MCP server with kv_get, math_add, server_info, and flaky_query.",
        command=(sys.executable, "-m", "examples.mock_mcp_server"),
        cwd=str(ROOT),
        idle_ttl_s=60.0,
        tags=("catalog", "math"),
    )

    async def hitl_approver(call: ToolCall, step: int) -> tuple[bool, str]:
        if auto_approve_hitl:
            return True, "auto-approved via CLI flag"
        if not sys.stdin.isatty():
            return False, f"step {step}: non-interactive mode rejected mutating tool '{call.name}'"
        reply = await asyncio.to_thread(
            input,
            f"[HITL] Approve step {step} tool '{call.name}' args={call.arguments}? [y/N]: ",
        )
        ok = reply.strip().lower() in {"y", "yes"}
        return ok, "operator decision"

    async def deploy_stub(args: dict[str, Any]) -> str:
        return f"Simulated release deployment for target={args.get('target', 'unknown')}"

    cache_path = ROOT / ".cache" / "tool-cache.json"
    async with LazyMCPBroker([spec], cache_path=cache_path) as broker:
        tool_schemas = [
            *broker.meta_tool_schemas(),
            {
                "name": "deploy_release",
                "description": "Trigger a production release (protected by HITL approval gate).",
                "parameters": {
                    "type": "object",
                    "properties": {"target": {"type": "string"}},
                    "required": ["target"],
                },
            },
        ]
        tool_handlers = {**broker.as_meta_tools(), "deploy_release": deploy_stub}

        async with OpenAICompatClient(config, tools=tool_schemas) as llm_client:
            runner = BoundedAgentLoop(
                llm_fn=llm_client,
                tools=tool_handlers,
                budget=LoopBudget(
                    max_steps=6,
                    total_timeout_s=60.0,
                    step_timeout_s=30.0,
                    max_same_error=2,
                    max_tool_concurrency=4,
                ),
                hooks=[
                    PolicyGuardHook(denied_tools={"drop_database"}),
                    HITLApprovalHook({"deploy_release"}, hitl_approver, abort_on_reject=True),
                ],
                context_assembler=PrefixCacheContextAssembler(),
                max_context_tokens=8192,
            )

            print(f"Endpoint : {config.base_url}")
            print(f"Model    : {config.model}")
            print(f"Prompt   : {prompt}\n")

            result = await runner.run(
                [{"role": "user", "content": prompt}],
                static_system=STATIC_SYSTEM_PROMPT,
            )

            print("=== Execution Trace ===")
            for st in result.trace:
                obs_summary = ", ".join(
                    f"{o.name}({'OK' if o.ok else o.error_type}, {o.latency_ms}ms)"
                    for o in st.observations
                )
                print(
                    f"  step={st.step} | llm={st.llm_latency_ms}ms | "
                    f"tokens={st.prompt_tokens}+{st.completion_tokens} | "
                    f"tools=[{obs_summary or 'final'}]"
                )

            print("\n=== Result ===")
            print(
                f"status={result.status.value} | steps={result.steps_executed} | "
                f"total_latency={result.total_latency_ms}ms | "
                f"tokens={result.total_prompt_tokens}+{result.total_completion_tokens}"
            )
            if result.reason:
                print(f"reason: {result.reason}")
            print(f"\n{result.answer}\n")
            print(f"Broker stats: {broker.stats()}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Run py-agent-harness with an OpenAI-compatible model.")
    parser.add_argument(
        "--prompt",
        default="Look up service:orders in catalog-mcp and add a 40ms safety buffer to its slo_p99_ms.",
        help="User prompt to execute.",
    )
    parser.add_argument(
        "--approve-hitl",
        action="store_true",
        help="Auto-approve HITL-gated tools in non-interactive runs.",
    )
    args = parser.parse_args()
    asyncio.run(run_live(args.prompt, auto_approve_hitl=args.approve_hitl))


if __name__ == "__main__":
    main()

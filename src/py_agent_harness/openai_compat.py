"""OpenAI-compatible Chat Completions adapter for BoundedAgentLoop.

Works out of the box with any ``/v1/chat/completions`` endpoint:
- DeepSeek API (``https://api.deepseek.com/v1``)
- Local vLLM / SGLang (``http://127.0.0.1:8000/v1``)
- Local Ollama (``http://127.0.0.1:11434/v1``)
- OpenAI / Azure / Qwen / Moonshot / OpenRouter

Zero hard dependencies: uses ``httpx.AsyncClient`` when installed for pooled async I/O,
and transparently falls back to ``asyncio.to_thread`` + ``urllib.request`` otherwise.
"""

from __future__ import annotations

import asyncio
import json
import os
import random
import urllib.error
import urllib.request
from dataclasses import dataclass, field
from typing import Any

from .bounded_loop import LLMResponse, ToolCall

try:
    import httpx
except ImportError:  # pragma: no cover - tested explicitly via force_stdlib
    httpx = None  # type: ignore[assignment]


RETRYABLE_HTTP_STATUS = frozenset({408, 429, 500, 502, 503, 504})


class OpenAICompatError(RuntimeError):
    """Raised when an OpenAI-compatible endpoint fails after retries or returns invalid data."""

    def __init__(self, message: str, *, status_code: int | None = None) -> None:
        super().__init__(message)
        self.status_code = status_code


@dataclass(frozen=True, slots=True)
class OpenAICompatConfig:
    """Configuration for connecting to an OpenAI-compatible chat completions API."""

    base_url: str = "https://api.deepseek.com/v1"
    model: str = "deepseek-chat"
    api_key: str = ""
    timeout_s: float = 30.0
    max_retries: int = 2
    retry_base_delay_s: float = 0.4
    temperature: float | None = 0.0
    max_tokens: int | None = None
    extra_headers: dict[str, str] = field(default_factory=dict)
    extra_body: dict[str, Any] = field(default_factory=dict)

    @classmethod
    def from_env(
        cls,
        *,
        default_base_url: str = "https://api.deepseek.com/v1",
        default_model: str = "deepseek-chat",
    ) -> OpenAICompatConfig:
        """Build config from standard environment variables without hardcoding secrets.

        Reads ``OPENAI_BASE_URL`` (fallback ``DEEPSEEK_BASE_URL``), ``OPENAI_MODEL``,
        and ``OPENAI_API_KEY`` (fallback ``DEEPSEEK_API_KEY``).
        """
        base_url = (
            os.environ.get("OPENAI_BASE_URL")
            or os.environ.get("DEEPSEEK_BASE_URL")
            or default_base_url
        )
        model = os.environ.get("OPENAI_MODEL") or default_model
        api_key = os.environ.get("OPENAI_API_KEY") or os.environ.get("DEEPSEEK_API_KEY") or ""
        timeout_s = float(os.environ.get("OPENAI_TIMEOUT_S", "30.0"))
        return cls(
            base_url=base_url.rstrip("/"),
            model=model,
            api_key=api_key,
            timeout_s=timeout_s,
        )


def format_openai_tools(tool_schemas: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Convert compact ``{name, description, parameters}`` schemas to OpenAI ``tools`` format."""
    formatted: list[dict[str, Any]] = []
    for item in tool_schemas:
        if item.get("type") == "function" and "function" in item:
            formatted.append(item)
            continue
        formatted.append(
            {
                "type": "function",
                "function": {
                    "name": item["name"],
                    "description": item.get("description", ""),
                    "parameters": item.get("parameters") or item.get("inputSchema") or {
                        "type": "object",
                        "properties": {},
                    },
                },
            }
        )
    return formatted


def serialize_messages_for_openai(messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Normalize BoundedAgentLoop message history into strict OpenAI Chat Completions wire format.

    Notably converts internal ``tool_calls`` dicts into ``{id, type: 'function', function: {name, arguments}}``
    where ``arguments`` is guaranteed to be a JSON string as required by OpenAI/DeepSeek/vLLM.
    """
    wire: list[dict[str, Any]] = []
    for msg in messages:
        role = msg["role"]
        if role == "assistant" and msg.get("tool_calls"):
            wire_tcs = []
            for tc in msg["tool_calls"]:
                if tc.get("type") == "function" and "function" in tc:
                    wire_tcs.append(tc)
                    continue
                raw_args = tc.get("arguments", {})
                args_str = (
                    raw_args
                    if isinstance(raw_args, str)
                    else json.dumps(raw_args, ensure_ascii=False, separators=(",", ":"))
                )
                wire_tcs.append(
                    {
                        "id": str(tc["id"]),
                        "type": "function",
                        "function": {"name": str(tc["name"]), "arguments": args_str},
                    }
                )
            wire.append(
                {
                    "role": "assistant",
                    "content": msg.get("content") or None,
                    "tool_calls": wire_tcs,
                }
            )
        elif role == "tool":
            wire.append(
                {
                    "role": "tool",
                    "tool_call_id": str(msg["tool_call_id"]),
                    "content": str(msg.get("content", "")),
                }
            )
        else:
            wire.append({"role": role, "content": str(msg.get("content", ""))})
    return wire


def parse_openai_response(data: dict[str, Any]) -> LLMResponse:
    """Parse an OpenAI-compatible ``/chat/completions`` JSON payload into ``LLMResponse``."""
    choices = data.get("choices")
    if not isinstance(choices, list) or not choices:
        raise OpenAICompatError("Invalid completion payload: missing non-empty 'choices'")

    message = choices[0].get("message") or {}
    content = message.get("content")
    text = "" if content is None else str(content)

    parsed_calls: list[ToolCall] = []
    for idx, raw_tc in enumerate(message.get("tool_calls") or []):
        fn_block = raw_tc.get("function") or {}
        name = str(fn_block.get("name") or raw_tc.get("name") or "")
        tc_id = str(raw_tc.get("id") or f"call_{idx}")
        raw_args = fn_block.get("arguments", raw_tc.get("arguments", "{}"))
        args = _safe_parse_arguments(raw_args)
        parsed_calls.append(ToolCall(id=tc_id, name=name, arguments=args))

    usage = data.get("usage") or {}
    return LLMResponse(
        content=text,
        tool_calls=parsed_calls,
        prompt_tokens=int(usage.get("prompt_tokens") or 0),
        completion_tokens=int(usage.get("completion_tokens") or 0),
    )


def _safe_parse_arguments(raw_args: Any) -> dict[str, Any]:
    if isinstance(raw_args, dict):
        return raw_args
    if raw_args is None or raw_args == "":
        return {}
    if isinstance(raw_args, str):
        try:
            decoded = json.loads(raw_args)
            return decoded if isinstance(decoded, dict) else {"value": decoded}
        except json.JSONDecodeError as exc:
            # Never crash the entire Agent loop on malformed model JSON; surface it so hooks/tools recover.
            return {"_raw_arguments": raw_args, "_parse_error": str(exc)}
    return {"value": raw_args}


class OpenAICompatClient:
    """Async callable adapter turning any OpenAI-compatible server into a BoundedAgentLoop ``llm_fn``."""

    def __init__(
        self,
        config: OpenAICompatConfig,
        *,
        tools: list[dict[str, Any]] | None = None,
        tool_choice: str | dict[str, Any] | None = "auto",
        force_stdlib: bool = False,
    ) -> None:
        self.config = config
        self._endpoint = f"{config.base_url.rstrip('/')}/chat/completions"
        self._openai_tools = format_openai_tools(tools) if tools else None
        self._tool_choice = tool_choice
        self._use_httpx = (httpx is not None) and (not force_stdlib)
        self._httpx_client: Any = None

    async def __aenter__(self) -> OpenAICompatClient:
        if self._use_httpx and self._httpx_client is None:
            self._httpx_client = httpx.AsyncClient(timeout=self.config.timeout_s)
        return self

    async def __aexit__(self, *_: object) -> None:
        await self.aclose()

    async def aclose(self) -> None:
        if self._httpx_client is not None:
            await self._httpx_client.aclose()
            self._httpx_client = None

    async def __call__(self, messages: list[dict[str, Any]]) -> LLMResponse:
        """Invoke ``/chat/completions`` with retry on transient 429/5xx errors."""
        payload = self._build_payload(messages)
        headers = self._build_headers()

        attempt = 0
        while True:
            attempt += 1
            try:
                status, body_text, retry_after = await self._post_json(payload, headers)
            except asyncio.CancelledError:
                raise
            except Exception as exc:
                if attempt <= self.config.max_retries:
                    await asyncio.sleep(self._backoff_delay(attempt, retry_after=None))
                    continue
                raise OpenAICompatError(
                    f"Transport error calling {self._endpoint}: {type(exc).__name__}: {exc}"
                ) from exc

            if 200 <= status < 300:
                try:
                    data = json.loads(body_text)
                except json.JSONDecodeError as exc:
                    raise OpenAICompatError(
                        f"Endpoint returned non-JSON body (HTTP {status}): {body_text[:200]}",
                        status_code=status,
                    ) from exc
                return parse_openai_response(data)

            if status in RETRYABLE_HTTP_STATUS and attempt <= self.config.max_retries:
                await asyncio.sleep(self._backoff_delay(attempt, retry_after=retry_after))
                continue

            # Never include Authorization headers or API key in error output
            snippet = body_text[:300].replace("\n", " ")
            raise OpenAICompatError(
                f"HTTP {status} from {self._endpoint}: {snippet}",
                status_code=status,
            )

    def _build_headers(self) -> dict[str, str]:
        headers = {
            "Content-Type": "application/json",
            "Accept": "application/json",
            **self.config.extra_headers,
        }
        if self.config.api_key:
            headers["Authorization"] = f"Bearer {self.config.api_key}"
        return headers

    def _build_payload(self, messages: list[dict[str, Any]]) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "model": self.config.model,
            "messages": serialize_messages_for_openai(messages),
        }
        if self.config.temperature is not None:
            payload["temperature"] = self.config.temperature
        if self.config.max_tokens is not None:
            payload["max_tokens"] = self.config.max_tokens
        if self._openai_tools:
            payload["tools"] = self._openai_tools
            if self._tool_choice is not None:
                payload["tool_choice"] = self._tool_choice
        if self.config.extra_body:
            payload.update(self.config.extra_body)
        return payload

    def _backoff_delay(self, attempt: int, *, retry_after: float | None) -> float:
        if retry_after is not None and retry_after > 0:
            return min(retry_after, 5.0)
        base = self.config.retry_base_delay_s * (2 ** (attempt - 1))
        jitter = random.uniform(0.0, base * 0.25)
        return min(base + jitter, 5.0)

    async def _post_json(
        self,
        payload: dict[str, Any],
        headers: dict[str, str],
    ) -> tuple[int, str, float | None]:
        if self._use_httpx:
            client = self._httpx_client
            ephemeral = client is None
            if ephemeral:
                client = httpx.AsyncClient(timeout=self.config.timeout_s)
            try:
                resp = await client.post(self._endpoint, json=payload, headers=headers)
                retry_after = _parse_retry_after(resp.headers.get("retry-after"))
                return resp.status_code, resp.text, retry_after
            finally:
                if ephemeral:
                    await client.aclose()

        return await asyncio.to_thread(self._post_json_stdlib, payload, headers)

    def _post_json_stdlib(
        self,
        payload: dict[str, Any],
        headers: dict[str, str],
    ) -> tuple[int, str, float | None]:
        raw = json.dumps(payload, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
        req = urllib.request.Request(self._endpoint, data=raw, headers=headers, method="POST")
        try:
            with urllib.request.urlopen(req, timeout=self.config.timeout_s) as resp:
                body = resp.read().decode("utf-8", errors="replace")
                retry_after = _parse_retry_after(resp.headers.get("Retry-After"))
                return int(resp.status), body, retry_after
        except urllib.error.HTTPError as err:
            body = err.read().decode("utf-8", errors="replace")
            retry_after = _parse_retry_after(err.headers.get("Retry-After") if err.headers else None)
            return int(err.code), body, retry_after


def _parse_retry_after(val: str | None) -> float | None:
    if not val:
        return None
    try:
        return float(val.strip())
    except ValueError:
        return None

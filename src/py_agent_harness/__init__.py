"""py-agent-harness: Minimal, production-minded AsyncIO Agent Harness primitives."""

from .bounded_loop import (
    BoundedAgentLoop,
    HITLApprovalHook,
    HookAction,
    HookDecision,
    LLMResponse,
    LoopBudget,
    LoopResult,
    LoopStatus,
    PolicyGuardHook,
    PreToolHook,
    StepTrace,
    ToolCall,
    ToolObservation,
)
from .context_budget import (
    AssembledContext,
    PrefixCacheContextAssembler,
    estimate_message_tokens,
)
from .lazy_mcp import (
    BrokerStats,
    LazyMCPBroker,
    MCPServerSpec,
    ToolSchema,
)
from .openai_compat import (
    OpenAICompatClient,
    OpenAICompatConfig,
    OpenAICompatError,
    format_openai_tools,
    parse_openai_response,
    serialize_messages_for_openai,
)
from .singleflight import AsyncSingleflight, SingleflightStats

__all__ = [
    "AssembledContext",
    "AsyncSingleflight",
    "BoundedAgentLoop",
    "BrokerStats",
    "HITLApprovalHook",
    "HookAction",
    "HookDecision",
    "LLMResponse",
    "LazyMCPBroker",
    "LoopBudget",
    "LoopResult",
    "LoopStatus",
    "MCPServerSpec",
    "OpenAICompatClient",
    "OpenAICompatConfig",
    "OpenAICompatError",
    "PolicyGuardHook",
    "PreToolHook",
    "PrefixCacheContextAssembler",
    "SingleflightStats",
    "StepTrace",
    "ToolCall",
    "ToolObservation",
    "ToolSchema",
    "estimate_message_tokens",
    "format_openai_tools",
    "parse_openai_response",
    "serialize_messages_for_openai",
]

__version__ = "0.1.0"

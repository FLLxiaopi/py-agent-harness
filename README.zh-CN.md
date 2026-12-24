# py-agent-harness

**[English](README.md) | 简体中文**

**面向生产可靠性的极简、零核心依赖 Python AsyncIO Agent Harness 运行时底座。**

[![Version: 0.2.0](https://img.shields.io/badge/version-0.2.0-blue.svg)](pyproject.toml)
[![Python 3.11+](https://img.shields.io/badge/python-3.11%2B-blue.svg)](https://www.python.org/)
[![Core Deps: Zero](https://img.shields.io/badge/core%20deps-0%20(stdlib%20only)-brightgreen.svg)](#快速开始零-api-key零装包)
[![License: MIT](https://img.shields.io/badge/license-MIT-green.svg)](LICENSE)

`py-agent-harness` 将真实生产级 AI Agent 后端工程中最核心的八块运行时原语提炼为纯净的 Python 标准库 `asyncio` 实现——**无需任何第三方 SDK、无需 API Key，几秒即可离线跑通全套 54 项单测与 5 组基准压测**，同时内置 OpenAI 兼容协议适配器，支持一键对接 DeepSeek、Ollama、vLLM 与 OpenAI：

1. **`LazyMCPBroker`** —— 真实 JSON-RPC 2.0 over stdio MCP 按需网关，仅向模型暴露 **4 个元工具**（`broker_list_servers`、`broker_list_tools`、`broker_call_tool`、`broker_stop_server`），配合**原子落盘的磁盘 Schema 缓存**与**感知在途请求的空闲 TTL 自动回收**。
2. **`AsyncSingleflight`** —— 取消安全的异步并发防重原语（带等待者引用计数）：防止冷启动雪崩，同时避免单个调用方取消（`CancelledError`）连坐击穿其他并发等待方。
3. **`BoundedAgentLoop`** —— 确定性受限 ReAct 执行循环，内置硬预算（`max_steps`、`total_timeout_s`、`step_timeout_s`、`max_same_error`）、`asyncio.Semaphore` 工具并发上限、结构化 `ToolObservation` 异常与超长输出隔离，以及每步耗时/Token 可观测追踪。
4. **`LifecycleHookBus`** —— 支持优先级的 4 阶段生命周期管道（`pre_turn` → `pre_tool` → `post_tool` → `post_turn`），**100% 向后兼容** v0.1 的 `PreToolHook` 列表（`PolicyGuardHook`、`HITLApprovalHook`），并内置 **`ToolOutputRedactorHook`**（凭证/密钥脱敏）与 **`OutputGuardrailHook`**。
5. **`OutputGuardrail`** —— 零额外模型调用的确定性出口护栏：自动剥离 `<tool_call>`、`<function_calls>`、`<think>` 等伪工具/思考标签，并基于 **`StepTrace`** 核验模型强行动承诺是否存在真实成功的工具证据（支持分句级否定防误杀、受预算约束的 1 次纠偏重试与安全降级/阻断）。
6. **`TurnDebouncer`** —— 双控会话消息防抖聚合池（`idle_window_s` 滑动空闲窗 + `max_wait_s` 防饿死上限）：支持**在途取消 + 原批保序放回重算**、`generation_id` 世代防串（旧 handle 立即返回 `SUPERSEDED`）、有界 `msg_id` 回调幂等去重，以及可插拔 **`DebounceStore`** 协议（默认内存，可平滑替换为 Redis/SQLite）。
7. **`PrefixCacheContextAssembler`** —— Prefix Cache 友好型上下文预算装配器：保证 `messages[0]` 逐字节恒定以维持推理引擎 KV Prefix Cache 命中率，同时按**不可拆分工具调用原子组（`assistant(tool_calls) + tool*`）**由旧到新裁剪历史，杜绝孤立 `tool` 消息导致的 HTTP 400 报错。
8. **`OpenAICompatClient`** —— 零强依赖 `/v1/chat/completions` 异步适配器（安装 `httpx` 时自动启用 `httpx.AsyncClient` 连接池，否则透明降级至 `asyncio.to_thread` + `urllib`），完整处理 `tool_calls` 协议序列化、模型畸形 JSON 参数容错恢复与 `429`/`5xx` 指数退避重试，无缝对接 **DeepSeek / Ollama / vLLM / OpenAI**。

---

## 为什么做这个底座（解决 5 类真实生产故障）

| 线上故障场景 | 朴素 Agent 实现的痛点 | `py-agent-harness` 解法 |
|---|---|---|
| **MCP Schema 膨胀与僵尸子进程** | 每次推理全量塞入 50~100+ 个工具定义白烧数千输入 Token 且稀释选工具准确率；常驻 stdio 子进程吃满内存且崩后残留僵尸进程。 | **4 元工具按需网关** + `.tmp`→`os.replace` 原子 `tool-cache.json`（冷态发现 0 子进程）+ 感知 `in_flight` 的 `idle_ttl_s` 自动回收 + 进程树清理（容器内配 `tini` PID 1）。 |
| **冷启动惊群与取消级联雪崩** | 50 个并发请求同时打来拉起 50 个重复 MCP 子进程；或粗糙共享 `Future` 导致 1 个前端断连取消把另外 49 个正常请求全炸掉。 | **`AsyncSingleflight`** 同 key 仅执行 **1** 次，靠 `asyncio.shield` + 同步引用计数清理实现“单人取消不连坐，全员取消才干净撤回底层任务”，异常传播且永不缓存失败。 |
| **死循环烧费、密钥泄漏与上下文 400** | 无界 `while True` 遇故障工具疯狂重试；工具吐出明文密钥直接喂给 LLM 和日志；暴力切片历史留下孤立 `tool` 消息引发 400。 | **`BoundedAgentLoop`** 焊死步数/总超时/连续同错熔断与输出截断，**`ToolOutputRedactorHook`** 在入账前脱敏凭证，高危写操作必过 **`HITLApprovalHook`**，配合 **`PrefixCacheContextAssembler`** 原子裁剪历史。 |
| **用户连发碎片消息与在途旧回复打架** | 用户 2 秒连发 5 条碎片消息或 Webhook 超时重推，朴素接口触发 5 次并发推理并吐出互相矛盾的乱序回复。 | **`TurnDebouncer`** 以 `(idle_window_s, max_wait_s)` 双控聚合 + `msg_id` 去重，新消息到达自动取消在途推理并将原批保序放回队列合并重算，旧 handle 立即返回 `SUPERSEDED` 杜绝串台。 |
| **伪工具标签泄漏与虚假承诺幻觉** | 模型把 `<tool_call>` / `<think>` 残留文本直接发给终端用户，或**根本没调退款/转人工工具却自信承诺“已为您办理”**。 | **`OutputGuardrail`** 清洗伪控制标签并对照 **`StepTrace`** 强校验工具成功证据（含可选输出内容正则匹配），缺失证据时触发受控纠偏重试或确定性安全降级兜底。 |

---

## 架构总览

```text
用户连发碎片消息 / IM 回调 / Webhook 重试
        │
        ▼
┌──────────────────────────────────────────────────────────────────────┐
│  TurnDebouncer (idle_window_s + max_wait_s + 可插拔 DebounceStore)    │
│  • 突发连发聚合 + msg_id 幂等去重 -> 1 份严格保序的 TurnBatch          │
│  • 在途新消息打断：cancel() + requeue_front + generation_id 世代递增  │
└───────────────────────────────────┬──────────────────────────────────┘
                                    │
                                    ▼
┌──────────────────────────────────────────────────────────────────────┐
│  BoundedAgentLoop + LifecycleHookBus（4 阶段生命周期管道）             │
│  [1] pre_turn  -> 水位检查 / 上下文改写 / 前置阻断                    │
│  [2] pre_tool  -> PolicyGuardHook / 参数改写 / HITLApprovalHook       │
│  [3] post_tool -> ToolOutputRedactorHook（密钥脱敏）/ 观测打点         │
│  [4] post_turn -> OutputGuardrailHook（标签清洗 + StepTrace 证据核验） │
│  • 硬预算与熔断：max_steps / total_timeout_s / max_same_error         │
└───────────┬──────────────────────────────────┬───────────────────────┘
            │                                  │
            ▼                                  ▼
┌────────────────────────────┐   ┌─────────────────────────────────────┐
│ PrefixCacheContextAssembler│   │ LazyMCPBroker (4 元工具按需网关)     │
│ • messages[0] 逐字节恒定    │   │ • 冷态发现 -> 读 tool-cache.json    │
│ • 原子组 (assistant+tool*) │   │ • 冷启动保护 -> AsyncSingleflight   │
└────────────────────────────┘   │ • in_flight 计数 + idle_ttl 自动回收│
                                 └─────────────────┬───────────────────┘
                                                   │ JSON-RPC 2.0 / stdio
                                                   ▼
                                 ┌─────────────────────────────────────┐
                                 │ MCP 子进程池                         │
                                 │ (每个活跃 Server 仅维护 1 个子进程)  │
                                 └─────────────────────────────────────┘
```

---

## 可复现本地压测数据

基于 Python 3.13（零外部依赖）通过 `python -m examples.benchmark` 实测采集：

| 评测场景 | 朴素基线方案 | `py-agent-harness` | 实测结果 |
|---|---:|---:|---|
| **前置工具 Schema Token 开销**（8 MCP 服务 × 8 工具 = 64 工具） | `6,881 tokens` | `231 tokens`（4 元工具） | **前置上下文压缩 -96.6%** |
| **冷启动高并发防穿透**（50 并发，120ms 启动延迟 MCP 子进程） | 拉起 50 个子进程 | **仅 1 个子进程**（`49 次合并`） | **总耗时 164.6ms · P95 164.1ms · 唯一 PID** |
| **重复故障工具熔断**（`max_steps=10`, `max_same_error=2`） | 白烧 10 轮 LLM 调用 | 第 **2** 步确定性熔断 | **`STUCK_ERROR` · 节省 8 次无效推理** |
| **连发防抖与在途打断重算**（5 条碎片 + 1 重复回调；在途补发） | 6 次 LLM 调用 · 回复冲突 | **1 次 LLM 调用** · 仅 **1** 份最终回复 | **调用削减 -83.3% · 5/5 零丢字 · 旧态 `SUPERSEDED`** |
| **虚假承诺与伪标签确定性拦截**（7,000 次评测基准） | 泄漏标签 / 瞎承诺办结 | **5/5 命中（100%）** · 否定句/实证 **0** 误杀 | **均值 8.85 μs/次 · 正常通过零额外模型调用** |

在本机 1 秒复现上述指标：

```bash
PYTHONPATH=src python -m examples.benchmark
```

---

## 快速开始（零 API Key、零装包）

仅需 **Python 3.11+**，核心模块与全套测试**零三方依赖**：

```bash
# 1. 运行全套单元测试 + 真实 stdio MCP 与本地 HTTP 集成测试（54 项）
PYTHONPATH=src python -W always -m unittest discover -s tests -v

# 2. 运行端到端演示（Lazy MCP、Singleflight、HITL、熔断、防抖、脱敏、出口证据护栏）
PYTHONPATH=src python -m examples.demo_e2e

# 3. 本地一键复现 5 组压测数据
PYTHONPATH=src python -m examples.benchmark
```

Windows PowerShell：

```powershell
$env:PYTHONPATH="src"
python -W always -m unittest discover -s tests -v
python -m examples.demo_e2e
python -m examples.benchmark
```

### 对接真实大模型（DeepSeek / 本地 Ollama / vLLM）

```bash
# DeepSeek API
export OPENAI_BASE_URL="https://api.deepseek.com/v1"
export OPENAI_MODEL="deepseek-chat"
export OPENAI_API_KEY="sk-..."
PYTHONPATH=src python -m examples.run_openai_compat

# 本地 Ollama（无需 Key）
export OPENAI_BASE_URL="http://127.0.0.1:11434/v1"
export OPENAI_MODEL="qwen2.5:7b"
PYTHONPATH=src python -m examples.run_openai_compat

# 本地 vLLM / SGLang
export OPENAI_BASE_URL="http://127.0.0.1:8000/v1"
export OPENAI_MODEL="Qwen/Qwen2.5-14B-Instruct"
PYTHONPATH=src python -m examples.run_openai_compat
```

### 可选：FastAPI SSE 流式服务 & Rootless Docker 镜像

```bash
pip install -e ".[server]"
uvicorn examples.fastapi_sse_app:app --host 0.0.0.0 --port 8000

# Rootless + tini PID 1 镜像（防止容器内 stdio MCP 残留僵尸进程）
docker build -t py-agent-harness .
docker run --rm py-agent-harness
```

---

## 关键工程设计取舍

- **为什么 `TurnDebouncer` 采用 `active_callers` + 持锁二次校验？**
  为防止长跑百万会话撑爆内存，空闲会话会被自动淘汰；若不做保护，并发 `submit()` 在锁外拿到即将被淘汰的 `_SessionState` 会把消息写进孤儿状态导致永久挂起。通过同步计数 `active_callers` + 持 `state_lock` 二次核验字典引用彻底消灭淘汰竞态，同时由 `exec_lock` 保障同一会话的取消清理与新世代执行严格串行。
- **为什么 `OutputGuardrail` 采用“分句局部前文窗口”做否定检测而非全文匹配？**
  全文否定检测极易被复合句绕过（例如：“我无法帮您改地址。不过已为您办理退款了！”）。将 `negation_pattern` 限定在当前分句的紧邻前文窗口内，既避免误杀诚实拒绝（“目前无法为您办理退款”），又封堵跨句绕过。
- **为什么纠偏反馈 `[GUARDRAIL_CORRECTION]` 使用 `user` 角色而非插入中间 `system` 消息？**
  主流 OpenAI 兼容引擎（vLLM/DeepSeek 等）常对对话中间的 `system` 消息返回 HTTP 400，且改动 `messages[0]` 会直接击穿 KV Prefix Cache。以尾部 `user` 消息追加纠偏反馈与 `PrefixCacheContextAssembler` 完全协同。
- **为什么 `AsyncSingleflight` 用同步引用计数而非在 `finally` 里 `await` 锁？**
  单线程 `asyncio` 中不含 `await` 的同步代码天然对事件循环原子执行。把飞行登记和 `waiters` 递减做成纯同步操作，可彻底免疫嵌套 `CancelledError` 打断清理逻辑的风险，同时配合 `asyncio.shield` 防止单调用方取消波及其他等待者。
- **为什么 `tool-cache.json` 采用 `.tmp` + `os.replace` 且容器引入 `tini`？**
  原子替换防止并发写或 `SIGKILL` 破坏缓存文件；`tini` 作为 PID 1 负责确定性转发 `SIGTERM` 并回收 `LazyMCPBroker` 派生的孤儿孙进程。

---

## 目录结构

```text
py-agent-harness/
├── src/py_agent_harness/
│   ├── singleflight.py       # 取消安全 AsyncSingleflight（等待者引用计数）
│   ├── lazy_mcp.py           # 真实 JSON-RPC 2.0 stdio LazyMCPBroker（4 元工具 + 空闲回收）
│   ├── bounded_loop.py       # BoundedAgentLoop + ExecutionTrace + 硬预算与熔断
│   ├── hooks.py              # 4 阶段 LifecycleHookBus + Policy/HITL/脱敏/护栏内置钩子
│   ├── output_guardrail.py   # 伪工具标签清洗 + 基于 StepTrace 的工具证据一致性核验
│   ├── turn_debouncer.py     # 双控 TurnDebouncer + 在途取消保序重算 + DebounceStore 协议
│   ├── context_budget.py     # Prefix-Cache 友好型原子工具轮上下文装配器
│   └── openai_compat.py      # 零依赖 / httpx 双栈 OpenAI 兼容协议适配器（DeepSeek/Ollama/vLLM）
├── examples/
│   ├── mock_mcp_server.py    # 零依赖 JSON-RPC 2.0 stdio MCP 示例服务端
│   ├── demo_e2e.py           # 零 Key 端到端演示（覆盖 v0.1 + v0.2 全链路）
│   ├── run_openai_compat.py  # DeepSeek / Ollama / vLLM 真实模型联调脚本
│   ├── benchmark.py          # 5 组可复现量化基准压测脚本
│   └── fastapi_sse_app.py    # 可选 FastAPI SSE 适配器（generation_id 防串 + 断连取消）
├── tests/                    # 54 项异步单测、真实 stdio MCP 与离线 HTTP 集成测试
├── Dockerfile                # Rootless Python 3.12 + tini PID 1
├── pyproject.toml            # PEP 621 打包配置（核心 0 依赖，可选 [http] / [server] / [dev]）
└── .github/workflows/ci.yml  # Linux + Windows × Python 3.11–3.13 CI 矩阵
```

---

## 明确非目标（务实工程边界）

- **不做重型状态图 DSL**：若业务需要跨天持久化人工挂起与时间旅行回放，应配合持久化状态引擎（如 LangGraph + Postgres Checkpointer 或 Temporal）。
- **不绑死特定厂商 LLM SDK**：`BoundedAgentLoop` 接收任意 `async def llm_fn(messages) -> LLMResponse` 可调用对象，与模型厂商 SDK 彻底解耦。
- **不替代内核级不可信代码沙箱**：若需执行不可信的模型生成代码，应在 Rootless 容器 + gVisor / Firecracker 隔离环境中运行工具节点，而不仅依赖应用层 Hook。

---

## 配套业务落地参考应用

查看 **[`ai-mock-interviewer`](https://github.com/FLLxiaopi/ai-mock-interviewer/blob/main/README.zh-CN.md)** —— 基于 `py-agent-harness` 构建的完整多角色 AI 模拟面试与 Evaluation Harness 业务应用（Planner / Interviewer / 独立 Judge 三角色状态机、按需挂载题库与 AST 受限代码评测双 stdio MCP、防 Prompt 注入拦截与 6 场景离线回归评测）。

---

## License

[MIT](LICENSE)

# -*- coding: utf-8 -*-
"""上下文压缩纯函数集：token 估算、机械清理、回合选择、摘要 prompt 与关键结果表。

水位压缩分两阶段，触发与裁剪决策全部在此模块内以纯函数完成，便于单测：
  - Phase A 机械清理：只截断 ToolMessage 的 content（生成同 id 副本），不改消息
    结构，tool_call 与 ToolMessage 的配对天然保持，零 LLM 成本。
  - Phase B 回合裁剪：丢弃最旧完整回合，由调用方（agent_node）发起一次 LLM
    摘要（固定章节 + 关键结果 JSON）；解析校验通过后才允许删除旧消息。

未配置模型窗口（CONTEXT_WINDOW_TOKENS）时整个水位路径不启用，行为回退到
CONTEXT_TRIGGER_TURNS / CONTEXT_KEEP_TURNS 的回合数双水位（trim_context_messages）。
"""
from __future__ import annotations

import json
import math
import os
import re
import threading
from typing import Any, Callable, Optional, Sequence

from langchain_core.messages import (
    AIMessage,
    BaseMessage,
    HumanMessage,
    SystemMessage,
    ToolMessage,
)

# 系统提示 token 的初始兜底值：与 create_agent_app 内建 compiler 的 token_budget
# （2400）一致。首次编译后由 state["last_system_prompt_tokens"] 接管。
INITIAL_SYSTEM_TOKENS = 2400

# 关键结果 id 形态：短、稳定、可审计（不含空白/中文/符号混排）。
_RESULT_ID_RE = re.compile(r"^[A-Za-z0-9_.-]{1,64}$")

# 摘要输出中的 fenced JSON 块；取最后一个，防止模型在正文里复述示例。
_JSON_BLOCK_RE = re.compile(r"```(?:json)?\s*(\{.*?\})\s*```", re.DOTALL)

# ---------------------------------------------------------------------------
# token 计数：tiktoken 精确统计优先，启发式兜底。
# 启发式（CJK 1 字/token、其余 4 字符/token）对部分分词器实测低估达 47%，
# 水位线会晚触发；tiktoken 用真实 BPE 函数逐段统计，误差大幅缩小。
# CONTEXT_TOKEN_COUNTER=heuristic 可强制回退；tiktoken 缺失或编码不可用时
# 自动降级，绝不因计数器失败阻断压缩。
# ---------------------------------------------------------------------------
_COUNTER_LOCK = threading.Lock()
_COUNTER_RESOLVED: Optional[Callable[[str], int]] = None

# 兜底启发式的分段计价常数：按"任何内容类型低估不超过 10%"的硬约束，
# 用 tiktoken(o200k_base) 在中文叙事/系统提示/中文夹数字/JSON/英文/代码
# 九类语料上网格搜索标定。代价是英文、JSON 等低密度内容会高估 1-3 倍——
# 降级模式下宁可早压缩（信息有摘要兜底），不可晚触发（直接吃 400）。
# 精确统计请保持默认的 tiktoken 计数器。
_CJK_CLASS_RANGES = ((0x4E00, 0x9FFF), (0x3400, 0x4DBF), (0xF900, 0xFAFF))
_CJK_PUNCT_RANGES = ((0x3000, 0x303F), (0xFF00, 0xFFEF))
_CJK_CLASS_COST = 0.85
_CJK_PUNCT_CLASS_COST = 0.95
_ALNUM_CLASS_COST = 0.44
_OTHER_CLASS_COST = 0.34


def _heuristic_counter(text: str) -> int:
    """四类字符分段计价的兜底计数器：对任何内容类型低估不超过 10%。"""
    cjk = cjk_punct = alnum = other = 0
    for ch in text:
        o = ord(ch)
        if any(lo <= o <= hi for lo, hi in _CJK_CLASS_RANGES):
            cjk += 1
        elif any(lo <= o <= hi for lo, hi in _CJK_PUNCT_RANGES):
            cjk_punct += 1
        elif ch.isalnum() and o < 128:
            alnum += 1
        else:
            other += 1
    return math.ceil(
        cjk * _CJK_CLASS_COST
        + cjk_punct * _CJK_PUNCT_CLASS_COST
        + alnum * _ALNUM_CLASS_COST
        + other * _OTHER_CLASS_COST
    )


def _tiktoken_counter(encoding_name: str) -> Callable[[str], int]:
    encoding = __import__("tiktoken").get_encoding(encoding_name)
    return lambda text: len(encoding.encode(str(text)))


def _resolve_counter() -> Callable[[str], int]:
    """按配置解析 token 计数函数（进程内缓存一次）。"""
    global _COUNTER_RESOLVED
    with _COUNTER_LOCK:
        if _COUNTER_RESOLVED is not None:
            return _COUNTER_RESOLVED
        mode = os.getenv("CONTEXT_TOKEN_COUNTER", "auto").strip().casefold() or "auto"
        if mode != "heuristic":
            try:
                encoding_name = (
                    os.getenv("CONTEXT_TOKEN_ENCODING", "o200k_base").strip()
                    or "o200k_base"
                )
                _COUNTER_RESOLVED = _tiktoken_counter(encoding_name)
                return _COUNTER_RESOLVED
            except Exception:  # noqa: BLE001 - 未安装/离线/编码不可用，静默降级
                pass
        _COUNTER_RESOLVED = _heuristic_counter
        return _COUNTER_RESOLVED


def reset_token_counter() -> None:
    """清除已解析的计数器缓存（测试或运行中切换配置时用）。"""
    global _COUNTER_RESOLVED
    with _COUNTER_LOCK:
        _COUNTER_RESOLVED = None


def estimate_text_tokens(text: str, *, counter: Optional[Callable[[str], int]] = None) -> int:
    """统计任意文本的 token 数（消息、系统提示、工具 schema 共用同一计数器）。"""
    return (counter or _resolve_counter())(str(text or ""))


def estimate_message_tokens(
    message: BaseMessage, *, counter: Optional[Callable[[str], int]] = None
) -> int:
    """估算单条消息 token：正文 + AI tool_calls 的 JSON 结构开销。"""
    counter = counter or _resolve_counter()
    total = counter(str(getattr(message, "content", "") or ""))
    calls = getattr(message, "tool_calls", None) or []
    if calls:
        try:
            total += counter(json.dumps(calls, ensure_ascii=False, default=str))
        except (TypeError, ValueError):
            total += counter(str(calls))
    return total


def estimate_request_tokens(
    messages: Sequence[BaseMessage],
    *,
    system_tokens: int = 0,
    tool_tokens: int = 0,
    counter: Optional[Callable[[str], int]] = None,
) -> int:
    """估算一次完整请求：消息正文 + 系统提示 + 工具 schema。

    只数消息正文会漏算角色边界与工具定义；system_tokens 来自上一次编译结果
    （state["last_system_prompt_tokens"]），tool_tokens 来自工具参数 schema。
    """
    return (
        sum(estimate_message_tokens(message, counter=counter) for message in messages)
        + int(system_tokens)
        + int(tool_tokens)
    )


def estimate_tool_schema_tokens(
    tools: Sequence[Any], *, counter: Optional[Callable[[str], int]] = None
) -> int:
    """用工具参数 schema 的 JSON 体积近似工具定义的 token 开销。"""
    counter = counter or _resolve_counter()
    total = 0
    for tool in tools or ():
        try:
            payload = json.dumps(
                getattr(tool, "args", {}), ensure_ascii=False, default=str
            )
        except (TypeError, ValueError):
            payload = str(getattr(tool, "name", ""))
        total += counter(payload) + 8  # 名称/描述边界的粗略补偿
    return total


def group_turns(
    messages: Sequence[BaseMessage],
) -> tuple[list[list[BaseMessage]], list[BaseMessage]]:
    """按完整用户回合分组，并单独回收首条 HumanMessage 之前的孤儿消息。

    一个回合 = 一条 HumanMessage 开头 + 后续所有 AI/Tool 消息，保证
    tool_call 与 ToolMessage 落在同一回合。orphans 是第一条 HumanMessage
    之前残留的 AI/Tool 消息：旧裁剪实现会静默丢弃它们（不进请求、不进摘要、
    不被删除，变成 state 僵尸）；水位路径把它们计入待压缩集合，首次压缩
    即随回合一起清除。SystemMessage 不参与分组，由调用方单独保留。
    """
    non_system = [m for m in messages if not isinstance(m, SystemMessage)]
    orphans: list[BaseMessage] = []
    index = 0
    while index < len(non_system) and not isinstance(non_system[index], HumanMessage):
        orphans.append(non_system[index])
        index += 1
    turns: list[list[BaseMessage]] = []
    current: list[BaseMessage] = []
    for msg in non_system[index:]:
        if isinstance(msg, HumanMessage):
            if current:
                turns.append(current)
            current = [msg]
        elif current:
            current.append(msg)
    if current:
        turns.append(current)
    return turns, orphans


def _tool_batches(messages: Sequence[BaseMessage]) -> list[list[int]]:
    """连续 ToolMessage 视为一个批次，返回各批次的下标列表。

    批次边界 = 任何非 ToolMessage。未配对的孤儿 ToolMessage 也构成批次，
    机械截断不依赖 AIMessage 存在，因此协议安全。
    """
    batches: list[list[int]] = []
    current: list[int] = []
    for index, msg in enumerate(messages):
        if isinstance(msg, ToolMessage):
            current.append(index)
            continue
        if current:
            batches.append(current)
            current = []
    if current:
        batches.append(current)
    return batches


def cleanup_tool_outputs(
    messages: Sequence[BaseMessage],
    *,
    allow_in_turn: bool = True,
    protect_recent_batches: int = 1,
    head_chars: int = 400,
    tail_chars: int = 200,
    min_chars: int = 650,
) -> tuple[list[BaseMessage], list[BaseMessage], int]:
    """机械截断旧工具输出，返回 (清理后视图, 可持久化副本, 节省字符数)。

    规则：
      - 只替换 ToolMessage.content 为 头部+截断标记+尾部，消息结构与 id 不变，
        tool_call/ToolMessage 配对天然保持；
      - 最近 ``protect_recent_batches`` 个批次（含当前回合最近一批）永远保留原文，
        模型尚未处理的结果优先保原文；
      - ``allow_in_turn=False`` 时不触碰最近一条 HumanMessage 之后的消息；
      - 内容不超过 ``min_chars`` 的工具输出不截断（错误码等短信息无损）。

    清理后视图用于本轮估算与请求拼装；可持久化副本只含带 id 的消息
    （经 add_messages 同 id 替换语义写回 state，缩小 checkpoint）。
    无 id 的副本只能用于本轮请求，不能写回，否则会在 state 里重复。
    """
    batches = _tool_batches(messages)
    protected: set[int] = set()
    for batch in batches[-max(0, int(protect_recent_batches)) :]:
        protected.update(batch)
    last_human_index = max(
        (i for i, m in enumerate(messages) if isinstance(m, HumanMessage)),
        default=-1,
    )

    cleaned_view = list(messages)
    upserts: list[BaseMessage] = []
    saved_chars = 0
    for index, msg in enumerate(messages):
        if not isinstance(msg, ToolMessage) or index in protected:
            continue
        if last_human_index >= 0 and index > last_human_index and not allow_in_turn:
            continue
        content = msg.content
        if not isinstance(content, str) or len(content) <= min_chars:
            continue
        omitted = len(content) - int(head_chars) - int(tail_chars)
        truncated = (
            content[: int(head_chars)]
            + f"\n…[工具输出已截断：省略 {omitted} 字符，仅保留首尾]…\n"
            + (content[-int(tail_chars) :] if tail_chars > 0 else "")
        )
        copy = msg.model_copy(update={"content": truncated})
        cleaned_view[index] = copy
        if getattr(copy, "id", None):
            upserts.append(copy)
        saved_chars += omitted
    return cleaned_view, upserts, saved_chars


def select_turns_to_drop(
    turns: Sequence[Sequence[BaseMessage]], excess_tokens: int
) -> int:
    """从最旧回合开始累计估算，返回需要丢弃的回合数（至少覆盖 excess_tokens）。"""
    if excess_tokens <= 0 or not turns:
        return 0
    cumulative = 0
    for count, turn in enumerate(turns, start=1):
        cumulative += sum(estimate_message_tokens(m) for m in turn)
        if cumulative >= excess_tokens:
            return count
    return len(turns)


def build_compaction_prompt(
    existing_summary: str,
    discarded_messages: Sequence[BaseMessage],
    key_results: Optional[dict[str, dict[str, str]]] = None,
    *,
    max_msg_chars: int = 1000,
) -> str:
    """构建固定章节摘要 prompt：结构化对话状态更新，而非重写作文。

    与旧摘要 prompt 的差别：不再每条消息盲截 200 字符（改为参数化上限），
    明确禁止抄写工作状态字段（current_task/task_plan/step_index 由
    AgentState 提供），并要求输出可程序校验的关键结果 JSON。
    """
    sections = [
        "You are updating a structured conversation digest, not rewriting an article. "
        "Never repeat task plans or step status; the agent state already tracks them."
    ]
    sections.append("[Existing digest]\n" + (str(existing_summary).strip() or "none"))
    if key_results:
        lines = []
        for rid, item in list(key_results.items()):
            value = str(item.get("value", ""))[:200]
            note = str(item.get("note", ""))[:120]
            lines.append(f"- {rid}: {value}" + (f" ({note})" if note else ""))
        sections.append("[Key results table]\n" + "\n".join(lines))
    digest_lines = []
    for msg in discarded_messages:
        content = str(getattr(msg, "content", "") or "")
        if len(content) > int(max_msg_chars):
            content = content[: int(max_msg_chars)] + f"…[截断 {len(content) - int(max_msg_chars)} 字符]"
        digest_lines.append(f"- {getattr(msg, 'type', '?')}: {content}")
    sections.append("[Discarded turns]\n" + "\n".join(digest_lines))
    sections.append(
        "Write the new digest with exactly these sections, keeping unchanged content verbatim:\n"
        "[Primary request] the user's explicit requests and intent\n"
        "[Constraints] explicit constraints, preferences, deadlines\n"
        "[Completed work] what has been done and important outcomes\n"
        "[Decisions] choices that were made and why (brief)\n"
        "[Unanswered questions] what is still open or waiting\n"
        "Rules: preserve numbers, file paths and error codes verbatim; mark a question "
        "answered only when the discarded turns contain explicit evidence.\n"
        "Then append exactly one fenced JSON block:\n"
        '```json\n{"results": [{"id": "short.stable.id", "value": "exact value", '
        '"note": "where it came from"}]}\n```\n'
        "Only record results stated in the discarded turns; reuse an existing id only "
        "when the user explicitly corrected that value; use an empty results array "
        "when nothing qualifies."
    )
    return "\n\n".join(sections)


def parse_compaction_output(
    text: Any,
    *,
    max_entries: int = 20,
    max_value_chars: int = 200,
) -> Optional[tuple[str, list[dict[str, str]]]]:
    """解析摘要输出为 (章节摘要, results)。

    硬失败（返回 None）的情况：没有 fenced JSON 块、JSON 不可解析、results
    不是列表、章节摘要为空——调用方必须保留旧消息不得删除。软违规（id 非法、
    超长、超条数）按条丢弃或截断，不让整次压缩白费。
    """
    raw = str(text or "")
    match = None
    for match in _JSON_BLOCK_RE.finditer(raw):
        pass
    if match is None:
        return None
    try:
        payload = json.loads(match.group(1))
    except ValueError:
        return None
    results_raw = payload.get("results") if isinstance(payload, dict) else None
    if not isinstance(results_raw, list):
        return None
    results: list[dict[str, str]] = []
    for item in results_raw:
        if not isinstance(item, dict):
            continue
        rid = str(item.get("id") or "").strip()
        value = str(item.get("value") or "").strip()
        if not rid or not value or not _RESULT_ID_RE.match(rid):
            continue
        results.append(
            {
                "id": rid,
                "value": value[: int(max_value_chars)],
                "note": str(item.get("note") or "")[:200],
            }
        )
    results = results[: max(1, int(max_entries))]
    summary = raw[: match.start()].strip()
    if not summary:
        return None
    return summary, results


def merge_key_results(
    current: Optional[dict[str, dict[str, str]]],
    incoming: Sequence[dict[str, str]],
    *,
    max_entries: int = 20,
    max_value_chars: int = 200,
) -> tuple[dict[str, dict[str, str]], list[str]]:
    """按 id 合并关键结果表，超上限按插入序逐出最旧，返回 (合并表, 被逐出 id)。

    同 id 更新保留原插入位置（dict 语义）；被逐出与被更新的 id 由调用方
    记入审计——淘汰本身就是一次信息丢失，必须可见。
    """
    merged: dict[str, dict[str, str]] = dict(current or {})
    for item in incoming or ():
        rid = str(item.get("id") or "")
        if not rid:
            continue
        merged[rid] = {
            "value": str(item.get("value") or "")[: int(max_value_chars)],
            "note": str(item.get("note") or "")[:200],
        }
    evicted: list[str] = []
    while len(merged) > max(1, int(max_entries)):
        oldest = next(iter(merged))
        merged.pop(oldest)
        evicted.append(oldest)
    return merged, evicted


def retry_suffix() -> str:
    """摘要解析失败重试时附加的强化指令。"""
    return (
        "\n\nIMPORTANT: Your previous output was invalid. Output the five digest "
        "sections followed by exactly one fenced ```json block with key 'results'."
    )

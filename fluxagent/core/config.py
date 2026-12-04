# -*- coding: utf-8 -*-
"""路径与目录配置。

定义 workspace 下各子目录的绝对路径（记忆/沙盒/技能/任务/会话），
并自动创建缺失目录。启动信息走 stderr，因为 MCP stdio 模式把 stdout
当协议通道，任何多余 print 都会让客户端握手失败。
"""

import os
import sys
from dotenv import load_dotenv

load_dotenv()


def _positive_int_env(name: str, default: int) -> int:
    """Read a positive integer setting and fail fast on invalid config."""
    raw = os.getenv(name, str(default)).strip()
    try:
        value = int(raw)
    except ValueError as exc:
        raise ValueError(f"{name} must be a positive integer, got {raw!r}") from exc
    if value <= 0:
        raise ValueError(f"{name} must be a positive integer, got {raw!r}")
    return value


def _optional_positive_int_env(name: str) -> "int | None":
    """Read an optional positive integer; unset/empty means feature disabled."""
    raw = os.getenv(name, "").strip()
    if not raw:
        return None
    try:
        value = int(raw)
    except ValueError as exc:
        raise ValueError(f"{name} must be a positive integer, got {raw!r}") from exc
    if value <= 0:
        raise ValueError(f"{name} must be a positive integer, got {raw!r}")
    return value


def _ratio_env(name: str, default: float) -> float:
    """Read a ratio strictly inside (0, 1) and fail fast on invalid config."""
    raw = os.getenv(name, str(default)).strip()
    try:
        value = float(raw)
    except ValueError as exc:
        raise ValueError(f"{name} must be a ratio in (0, 1), got {raw!r}") from exc
    if not 0.0 < value < 1.0:
        raise ValueError(f"{name} must be a ratio in (0, 1), got {raw!r}")
    return value


def _safety_factor_env(name: str, default: float) -> float:
    """Read a multiplier >= 1.0 and fail fast on invalid config."""
    raw = os.getenv(name, str(default)).strip()
    try:
        value = float(raw)
    except ValueError as exc:
        raise ValueError(f"{name} must be a number >= 1.0, got {raw!r}") from exc
    if value < 1.0:
        raise ValueError(f"{name} must be a number >= 1.0, got {raw!r}")
    return value


def _bool_env(name: str, default: bool) -> bool:
    raw = os.getenv(name, "1" if default else "0").strip().casefold()
    if raw in {"1", "true", "yes", "on"}:
        return True
    if raw in {"0", "false", "no", "off", ""}:
        return False
    raise ValueError(f"{name} must be a boolean (1/true/yes/0/false/no), got {raw!r}")

CORE_DIR = os.path.dirname(os.path.abspath(__file__))
PACKAGE_DIR = os.path.dirname(CORE_DIR)
PROJECT_ROOT = os.path.dirname(PACKAGE_DIR)

WORKSPACE_DIR = os.getenv("FLUXAGENT_WORKSPACE", os.path.join(PROJECT_ROOT, "workspace"))


DB_PATH = os.path.join(WORKSPACE_DIR, "state.sqlite3")     # 状态机：潜意识与短期记忆
MEMORY_DIR = os.path.join(WORKSPACE_DIR, "memory")         # 显性记忆：Markdown 画像
PERSONAS_DIR = os.path.join(WORKSPACE_DIR, "personas")     # 人设区：系统 Prompt
SCRIPTS_DIR = os.path.join(WORKSPACE_DIR, "scripts")       # 脚本区：自动化武器库
OFFICE_DIR = os.path.join(WORKSPACE_DIR, "office")         # 沙盒工位 唯一被允许执行文件与shell操作的空间
SKILLS_DIR = os.path.join(OFFICE_DIR, "skills")            # 技能卡槽
MCP_SERVERS_DIR = os.path.join(WORKSPACE_DIR, "mcp_servers")
MCP_SERVERS_INDEX = os.path.join(MCP_SERVERS_DIR, "index.json")
TASKS_FILE = os.path.join(WORKSPACE_DIR, "tasks.json")
SESSIONS_DIR = os.path.join(WORKSPACE_DIR, "sessions")     # 多会话元数据与会话笔记
SESSIONS_INDEX = os.path.join(SESSIONS_DIR, "index.json")  # 会话索引（与 checkpoint 分离）

# 高低水位设计，前10轮压缩成摘要，后10轮保留+用户画像+输入
# 避免每轮都要重新摘要、降低频率
# 上下文压缩使用高/低水印。达到20圈会触发压缩，直到最后10圈。这两个值都是可配置的.
CONTEXT_TRIGGER_TURNS = _positive_int_env("CONTEXT_TRIGGER_TURNS", 20)  # 触发压缩轮数，保留更多原始近期上下文
CONTEXT_KEEP_TURNS = _positive_int_env("CONTEXT_KEEP_TURNS", 10)  # 压缩后保留轮数
if CONTEXT_KEEP_TURNS >= CONTEXT_TRIGGER_TURNS:
    raise ValueError("CONTEXT_KEEP_TURNS must be smaller than CONTEXT_TRIGGER_TURNS")

# --- token 水位压缩（可选） ---
# 配置了 CONTEXT_WINDOW_TOKENS 时启用 token 水位路径：
#   可用输入 = 窗口 - 输出预留；触发线 = 可用输入 × TRIGGER_RATIO；
#   目标线 = 可用输入 × TARGET_RATIO。超过触发线先做 Phase A 机械清理
#   （截断旧工具输出，零 LLM 成本），仍超线才做 Phase B 回合裁剪 + 摘要。
# 未配置时回退到上面的回合数双水位（20/10），行为与旧版本完全一致。
CONTEXT_WINDOW_TOKENS = _optional_positive_int_env("CONTEXT_WINDOW_TOKENS")
CONTEXT_TRIGGER_RATIO = _ratio_env("CONTEXT_TRIGGER_RATIO", 0.8)
CONTEXT_TARGET_RATIO = _ratio_env("CONTEXT_TARGET_RATIO", 0.6)
if CONTEXT_TARGET_RATIO >= CONTEXT_TRIGGER_RATIO:
    raise ValueError("CONTEXT_TARGET_RATIO must be smaller than CONTEXT_TRIGGER_RATIO")
CONTEXT_OUTPUT_RESERVE_TOKENS = _positive_int_env("CONTEXT_OUTPUT_RESERVE_TOKENS", 8192)
# Phase A 机械清理：只截 ToolMessage 内容，成对不破；保护最近 1 个工具批次
# （模型尚未处理的结果优先保原文）。TOOL_OUTPUT_CLEANUP_IN_TURN 控制是否
# 允许清理当前回合（最近一条 HumanMessage 之后）内较早批次的内容。
TOOL_OUTPUT_HEAD_CHARS = _positive_int_env("TOOL_OUTPUT_HEAD_CHARS", 400)
TOOL_OUTPUT_TAIL_CHARS = _positive_int_env("TOOL_OUTPUT_TAIL_CHARS", 200)
TOOL_OUTPUT_MIN_CHARS = _positive_int_env("TOOL_OUTPUT_MIN_CHARS", 650)
TOOL_OUTPUT_CLEANUP_IN_TURN = _bool_env("TOOL_OUTPUT_CLEANUP_IN_TURN", True)
# 关键结果表：摘要 LLM 输出的 JSON 经校验合并到这里，数字按 id 精确保留。
KEY_RESULTS_MAX_ENTRIES = _positive_int_env("KEY_RESULTS_MAX_ENTRIES", 20)
KEY_RESULTS_MAX_VALUE_CHARS = _positive_int_env("KEY_RESULTS_MAX_VALUE_CHARS", 200)
# 压缩冷却：距上次压缩增长不足窗口该比例时跳过，防止连环摘要调用。
COMPACTION_MIN_GROWTH_RATIO = _ratio_env("COMPACTION_MIN_GROWTH_RATIO", 0.10)
# 估算安全系数：>=1.0，乘在水位估算上。压缩测评 G 项用服务端 prompt_tokens
# 校准（glm-5.3-flash 实测：tiktoken +7.7%、启发式 +16.8%，均在安全的高估方向）；
# 只有校准发现"低估"的模型才需要 >1.0（宁可早压缩，不可晚触发）。
CONTEXT_ESTIMATE_SAFETY_FACTOR = _safety_factor_env("CONTEXT_ESTIMATE_SAFETY_FACTOR", 1.0)

for d in [
    WORKSPACE_DIR,
    MEMORY_DIR,
    PERSONAS_DIR,
    SCRIPTS_DIR,
    OFFICE_DIR,
    SKILLS_DIR,
    MCP_SERVERS_DIR,
    SESSIONS_DIR,
]:
    os.makedirs(d, exist_ok=True)

# 启动信息走 stderr，不能走 stdout。
# MCP stdio 传输把 stdout 当 JSON-RPC 通道，任何多余的 print 都会让客户端
# 解析失败（实测：这一行 print 直接把 MCP 握手打挂）。
# 同时 Windows 控制台默认 GBK，emoji 会抛 UnicodeEncodeError，所以只用 ASCII。
try:
    print(f"[Config] Workspace ready: {WORKSPACE_DIR}", file=sys.stderr)
except UnicodeEncodeError:
    pass

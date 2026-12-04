# -*- coding: utf-8 -*-
"""compaction.py 纯函数单测：估算、回合分组、机械清理、摘要解析、结果表合并。

水位压缩的触发/裁剪决策都在这些纯函数里，协议安全（成对不破）与
边界规则（孤儿回收、保护最近批次、当前回合保留）在这里锁定。

估算类测试统一钉住启发式计数器（CONTEXT_TOKEN_COUNTER=heuristic），
保证断言与分词器无关；计数器本身的解析行为在 TestTokenCounterResolver。
"""
import os
import unittest

from langchain_core.messages import AIMessage, HumanMessage, ToolMessage

from fluxagent.core import compaction
from fluxagent.core.compaction import (
    build_compaction_prompt,
    cleanup_tool_outputs,
    estimate_message_tokens,
    estimate_request_tokens,
    group_turns,
    merge_key_results,
    parse_compaction_output,
    reset_token_counter,
    select_turns_to_drop,
)


def _turn(index: int, human_chars: int = 10, ai_chars: int = 10):
    """构造一个完整回合：Human + AI，各带稳定 id。"""
    return [
        HumanMessage(content="h" * human_chars, id=f"h{index}"),
        AIMessage(content="a" * ai_chars, id=f"a{index}"),
    ]


class HeuristicPinnedTestCase(unittest.TestCase):
    """把计数器钉在启发式上：估算断言与是否安装 tiktoken 无关。"""

    def setUp(self):
        os.environ["CONTEXT_TOKEN_COUNTER"] = "heuristic"
        reset_token_counter()

    def tearDown(self):
        os.environ.pop("CONTEXT_TOKEN_COUNTER", None)
        reset_token_counter()


class EstimateTests(HeuristicPinnedTestCase):
    def test_cjk_counts_085_per_char(self):
        # 4 个 CJK × 0.85 = 3.4 → ceil 4（恰好与旧常数同值）
        self.assertEqual(estimate_message_tokens(HumanMessage(content="你好世界")), 4)

    def test_ascii_alnum_counts_044_per_char(self):
        # 8 个 ASCII 字母 × 0.44 = 3.52 → ceil 4
        self.assertEqual(estimate_message_tokens(HumanMessage(content="abcdefgh")), 4)

    def test_request_tokens_sums_system_and_tools(self):
        messages = [HumanMessage(content="abcdefgh")]
        self.assertEqual(
            estimate_request_tokens(messages, system_tokens=10, tool_tokens=5), 19
        )

    def test_tool_call_json_adds_tokens(self):
        plain = AIMessage(content="ok")
        with_calls = AIMessage(
            content="ok", tool_calls=[{"name": "t", "args": {"v": "x"}, "id": "c1"}]
        )
        self.assertGreater(
            estimate_message_tokens(with_calls), estimate_message_tokens(plain)
        )

    def test_explicit_counter_overrides_global(self):
        message = HumanMessage(content="hello")
        self.assertEqual(
            estimate_message_tokens(message, counter=lambda _text: 7), 7
        )
        self.assertEqual(
            estimate_request_tokens([message], system_tokens=1, counter=lambda _t: 2),
            3,
        )


class GroupTurnsTests(unittest.TestCase):
    def test_groups_complete_turns(self):
        messages = [*_turn(0), *_turn(1)]
        turns, orphans = group_turns(messages)
        self.assertEqual(len(turns), 2)
        self.assertEqual(orphans, [])
        self.assertEqual(turns[0][0].id, "h0")

    def test_leading_orphans_are_recovered_not_dropped(self):
        # 回合前残留的 AI/Tool 消息必须进 orphans，而不是静默消失
        orphan = AIMessage(content="残留", id="orphan")
        messages = [orphan, *_turn(0)]
        turns, orphans = group_turns(messages)
        self.assertEqual(len(turns), 1)
        self.assertEqual([m.id for m in orphans], ["orphan"])

    def test_empty_messages(self):
        self.assertEqual(group_turns([]), ([], []))


class CleanupToolOutputsTests(unittest.TestCase):
    def _messages(self, first_len=1000, second_len=1000):
        return [
            HumanMessage(content="做任务", id="h0"),
            AIMessage(
                content="",
                id="a0",
                tool_calls=[{"name": "t", "args": {}, "id": "c1"}],
            ),
            ToolMessage(content="x" * first_len, tool_call_id="c1", id="t1"),
            AIMessage(
                content="",
                id="a1",
                tool_calls=[{"name": "t", "args": {}, "id": "c2"}],
            ),
            ToolMessage(content="y" * second_len, tool_call_id="c2", id="t2"),
        ]

    def test_truncates_long_output_with_head_tail_marker(self):
        view, upserts, saved = cleanup_tool_outputs(
            self._messages(first_len=1000), head_chars=100, tail_chars=50,
            min_chars=650,
        )
        # 最近 1 批（t2）受保护，只有 t1 被截断
        self.assertEqual(len(upserts), 1)
        self.assertEqual(upserts[0].id, "t1")
        content = upserts[0].content
        self.assertIn("工具输出已截断", content)
        self.assertTrue(content.startswith("x" * 100))
        self.assertTrue(content.endswith("x" * 50))
        self.assertEqual(saved, 1000 - 100 - 50)
        # 视图中原位置被替换，其余消息原样
        self.assertEqual(view[2].id, "t1")
        self.assertEqual(view[4].content, "y" * 1000)

    def test_short_outputs_untouched(self):
        messages = [
            HumanMessage(content="q", id="h0"),
            AIMessage(content="", id="a0", tool_calls=[{"name": "t", "args": {}, "id": "c1"}]),
            ToolMessage(content="short", tool_call_id="c1", id="t1"),
        ]
        view, upserts, saved = cleanup_tool_outputs(messages)
        self.assertEqual(upserts, [])
        self.assertEqual(saved, 0)
        self.assertEqual(view[2].content, "short")

    def test_most_recent_batch_always_protected(self):
        view, upserts, _ = cleanup_tool_outputs(self._messages())
        self.assertTrue(all(m.id != "t2" for m in upserts))

    def test_allow_in_turn_false_protects_current_turn(self):
        # 当前回合 = 最近一条 HumanMessage 之后的批次；关闭后只清旧回合。
        messages = [
            *_turn(0, human_chars=10, ai_chars=10),
            HumanMessage(content="继续", id="h1"),
            AIMessage(content="", id="a2", tool_calls=[{"name": "t", "args": {}, "id": "c9"}]),
            ToolMessage(content="z" * 1000, tool_call_id="c9", id="t9"),
        ]
        view, upserts, saved = cleanup_tool_outputs(
            messages, allow_in_turn=False, head_chars=100, tail_chars=50,
            min_chars=650,
        )
        self.assertEqual(upserts, [])
        self.assertEqual(saved, 0)
        self.assertEqual(view[-1].content, "z" * 1000)

    def test_in_turn_older_batch_truncated_when_allowed(self):
        messages = [
            HumanMessage(content="做任务", id="h0"),
            AIMessage(content="", id="a0", tool_calls=[{"name": "t", "args": {}, "id": "c1"}]),
            ToolMessage(content="x" * 1000, tool_call_id="c1", id="t1"),
            AIMessage(content="", id="a1", tool_calls=[{"name": "t", "args": {}, "id": "c2"}]),
            ToolMessage(content="y" * 1000, tool_call_id="c2", id="t2"),
        ]
        view, upserts, _ = cleanup_tool_outputs(
            messages, allow_in_turn=True, head_chars=100, tail_chars=50,
            min_chars=650,
        )
        # 当前回合内的旧批次 t1 可截，最近一批 t2 保护
        self.assertEqual([m.id for m in upserts], ["t1"])

    def test_copy_pairing_fields_unchanged(self):
        view, upserts, _ = cleanup_tool_outputs(
            self._messages(), head_chars=100, tail_chars=50, min_chars=650
        )
        copy = upserts[0]
        self.assertEqual(copy.tool_call_id, "c1")
        self.assertIsInstance(copy, ToolMessage)

    def test_non_str_content_skipped(self):
        messages = [
            HumanMessage(content="q", id="h0"),
            AIMessage(content="", id="a0", tool_calls=[{"name": "t", "args": {}, "id": "c1"}]),
            ToolMessage(content=["block"], tool_call_id="c1", id="t1"),
        ]
        view, upserts, _ = cleanup_tool_outputs(messages)
        self.assertEqual(upserts, [])


class SelectTurnsTests(HeuristicPinnedTestCase):
    def test_zero_when_no_excess(self):
        turns = [_turn(0)]
        self.assertEqual(select_turns_to_drop(turns, 0), 0)
        self.assertEqual(select_turns_to_drop(turns, -5), 0)

    def test_drops_until_excess_covered(self):
        # 每回合 10+10 字符 × 0.44 = 5/条 → 单回合 ceil(10)=10 token；
        # excess=11 覆盖 1 回合不够，需要丢 2 个回合
        turns = [_turn(i, human_chars=10, ai_chars=10) for i in range(5)]
        self.assertEqual(select_turns_to_drop(turns, 7), 1)
        self.assertEqual(select_turns_to_drop(turns, 11), 2)

    def test_returns_all_when_not_enough(self):
        turns = [_turn(0)]
        self.assertEqual(select_turns_to_drop(turns, 10000), 1)


class ParseCompactionOutputTests(unittest.TestCase):
    _DIGEST = (
        "[Primary request] 测试请求\n[Constraints] 无\n[Completed work] 完成\n"
        "[Decisions] 无\n[Unanswered questions] 无"
    )

    def _valid_output(self, results='{"results": []}'):
        return self._DIGEST + "\n```json\n" + results + "\n```"

    def test_valid_output_parses(self):
        text = self._valid_output(
            '{"results": [{"id": "t1.total", "value": "12580.50", "note": "订单42"}]}'
        )
        parsed = parse_compaction_output(text)
        self.assertIsNotNone(parsed)
        summary, results = parsed
        self.assertIn("[Primary request]", summary)
        self.assertEqual(results[0]["id"], "t1.total")
        self.assertEqual(results[0]["value"], "12580.50")

    def test_missing_json_block_fails(self):
        self.assertIsNone(parse_compaction_output(self._DIGEST))

    def test_invalid_json_fails(self):
        text = self._DIGEST + "\n```json\n{oops}\n```"
        self.assertIsNone(parse_compaction_output(text))

    def test_results_not_list_fails(self):
        text = self._valid_output('{"results": "nope"}')
        self.assertIsNone(parse_compaction_output(text))

    def test_empty_summary_fails(self):
        self.assertIsNone(parse_compaction_output('```json\n{"results": []}\n```'))

    def test_invalid_ids_dropped(self):
        text = self._valid_output(
            '{"results": [{"id": "bad id!", "value": "x"}, '
            '{"id": "", "value": "y"}, {"id": "ok.id", "value": "z"}]}'
        )
        _, results = parse_compaction_output(text)
        self.assertEqual([r["id"] for r in results], ["ok.id"])

    def test_overlong_value_truncated_and_entries_capped(self):
        entries = ", ".join(
            f'{{"id": "r{i}", "value": "v{i}"}}' for i in range(8)
        )
        text = self._valid_output('{"results": [%s]}' % entries)
        _, results = parse_compaction_output(text, max_entries=3, max_value_chars=5)
        self.assertEqual(len(results), 3)
        long_text = self._valid_output(
            '{"results": [{"id": "r", "value": "%s"}]}' % ("v" * 100)
        )
        _, results = parse_compaction_output(long_text, max_value_chars=10)
        self.assertEqual(len(results[0]["value"]), 10)

    def test_last_json_block_wins(self):
        text = (
            self._DIGEST
            + "\n```json\n{\"results\": []}\n```\n正文\n```json\n"
            + '{"results": [{"id": "final", "value": "v"}]}'
            + "\n```"
        )
        _, results = parse_compaction_output(text)
        self.assertEqual([r["id"] for r in results], ["final"])


class MergeKeyResultsTests(unittest.TestCase):
    def test_merges_and_updates_by_id(self):
        current = {"a.b": {"value": "1", "note": ""}}
        merged, evicted = merge_key_results(
            current,
            [{"id": "a.b", "value": "2", "note": "更正"}, {"id": "c.d", "value": "3"}],
        )
        self.assertEqual(evicted, [])
        self.assertEqual(merged["a.b"]["value"], "2")
        self.assertEqual(merged["c.d"]["value"], "3")

    def test_evicts_oldest_over_cap(self):
        current = {f"k{i}": {"value": str(i), "note": ""} for i in range(3)}
        merged, evicted = merge_key_results(
            current, [{"id": "k9", "value": "9"}], max_entries=3
        )
        self.assertEqual(evicted, ["k0"])
        self.assertNotIn("k0", merged)
        self.assertIn("k9", merged)

    def test_value_truncated_on_merge(self):
        merged, _ = merge_key_results(
            {}, [{"id": "a", "value": "x" * 100}], max_value_chars=10
        )
        self.assertEqual(len(merged["a"]["value"]), 10)


class PromptBuilderTests(unittest.TestCase):
    def test_prompt_contains_sections_and_table(self):
        prompt = build_compaction_prompt(
            "旧摘要",
            [HumanMessage(content="问题", id="h1")],
            {"t1.total": {"value": "12580.50", "note": "订单42"}},
        )
        self.assertIn("[Existing digest]", prompt)
        self.assertIn("旧摘要", prompt)
        self.assertIn("[Key results table]", prompt)
        self.assertIn("t1.total: 12580.50 (订单42)", prompt)
        self.assertIn("[Discarded turns]", prompt)
        self.assertIn('"results"', prompt)
        self.assertIn("Never repeat task plans", prompt)

    def test_long_message_truncated_with_marker(self):
        prompt = build_compaction_prompt(
            "", [HumanMessage(content="x" * 3000, id="h1")], max_msg_chars=100
        )
        self.assertIn("截断 2900 字符", prompt)

    def test_without_key_results_no_table(self):
        prompt = build_compaction_prompt("s", [_turn(0)[0]])
        self.assertNotIn("[Key results table]", prompt)


class TokenCounterResolverTests(unittest.TestCase):
    """计数器解析：tiktoken 优先、启发式兜底、env 可控、显式参数最高优先。"""

    def tearDown(self):
        os.environ.pop("CONTEXT_TOKEN_COUNTER", None)
        os.environ.pop("CONTEXT_TOKEN_ENCODING", None)
        reset_token_counter()

    def test_heuristic_env_pins_heuristic_values(self):
        os.environ["CONTEXT_TOKEN_COUNTER"] = "heuristic"
        reset_token_counter()
        counter = compaction._resolve_counter()
        self.assertEqual(counter("你好世界"), 4)
        self.assertEqual(counter("abcdefgh"), 4)  # 8 字母 × 0.44 → ceil

    def test_explicit_counter_beats_everything(self):
        self.assertEqual(
            compaction.estimate_text_tokens("任何文本", counter=lambda _t: 9), 9
        )

    def test_auto_resolves_a_callable(self):
        reset_token_counter()
        counter = compaction._resolve_counter()
        self.assertTrue(callable(counter))
        value = counter("hello world, 你好世界")
        self.assertIsInstance(value, int)
        self.assertGreaterEqual(value, 1)
        # 同一文本重复调用结果稳定（编码进程内缓存）
        self.assertEqual(value, counter("hello world, 你好世界"))

    def test_auto_matches_tiktoken_when_installed(self):
        try:
            import tiktoken

            encoding = tiktoken.get_encoding("o200k_base")
        except Exception:  # noqa: BLE001 - 未安装 tiktoken 的环境跳过对照
            self.skipTest("tiktoken 未安装")
        os.environ["CONTEXT_TOKEN_COUNTER"] = "auto"
        reset_token_counter()
        counter = compaction._resolve_counter()
        text = "混合文本 mixed content 12345"
        self.assertEqual(counter(text), len(encoding.encode(text)))

    def test_falls_back_to_heuristic_when_tiktoken_fails(self):
        os.environ["CONTEXT_TOKEN_COUNTER"] = "auto"
        reset_token_counter()

        def _boom(_encoding_name: str):
            raise RuntimeError("tiktoken unavailable")

        original = compaction._tiktoken_counter
        compaction._tiktoken_counter = _boom
        try:
            counter = compaction._resolve_counter()
            self.assertEqual(counter("你好世界"), 4)  # 启发式兜底值
        finally:
            compaction._tiktoken_counter = original
            reset_token_counter()

    def test_estimate_text_tokens_uses_global_counter(self):
        os.environ["CONTEXT_TOKEN_COUNTER"] = "heuristic"
        reset_token_counter()
        self.assertEqual(compaction.estimate_text_tokens("你好世界"), 4)


if __name__ == "__main__":
    unittest.main()

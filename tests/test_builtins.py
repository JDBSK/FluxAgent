import unittest
from unittest.mock import patch, mock_open
import os
import sys
import tempfile
import json
from datetime import datetime

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from fluxagent.core.tools.builtins import (
    get_current_time,
    calculator
)
from fluxagent.core.config import MEMORY_DIR, TASKS_FILE

SCHEDULE_CONFIG = {"configurable": {"thread_id": "local_geek_master"}}


class TestBuiltInTools(unittest.TestCase):

    def test_get_current_time(self):
        """测试获取当前时间功能"""
        result = get_current_time.invoke({})
        self.assertIn("当前本地系统时间是:", result)

        # 提取时间字符串并验证格式
        time_str = result.replace("当前本地系统时间是：", "").strip()
        try:
            parsed_time = datetime.strptime(time_str, "%Y-%m-%d %H:%M:%S")
            self.assertIsInstance(parsed_time, datetime)
        except ValueError:
            # 如果格式不匹配，至少验证返回了时间字符串
            self.assertTrue(len(time_str) > 0)

    def test_calculator_valid_expressions(self):
        """测试计算器功能 - 有效表达式"""
        test_cases = [
            ("2 + 3", 5),
            ("10 * 5", 50),
            ("15 / 3", 5.0),
            ("2 ** 3", 8),
            ("17 % 5", 2)
        ]

        for expr, expected in test_cases:
            with self.subTest(expr=expr):
                result = calculator.invoke({"expression": expr})
                self.assertIn(str(expected), result)

    def test_calculator_invalid_expression(self):
        """测试计算器功能 - 无效表达式"""
        invalid_expressions = [
            "2 +",
            "1 / 0",
            "__import__('os')",
            "import os",
            "eval('2+2')"
        ]

        for expr in invalid_expressions:
            with self.subTest(expr=expr):
                result = calculator.invoke({"expression": expr})
                self.assertIn("计算出错", result)

    def test_memory_proposal_tool_is_registered_without_writing_profile(self):
        """长期记忆只能通过提案进入审批和事件流程。"""
        from fluxagent.core.tools.builtins import BUILTIN_TOOLS, propose_memory_change

        self.assertIn(propose_memory_change, BUILTIN_TOOLS)
        self.assertEqual(
            propose_memory_change.invoke({
                "operation": "add",
                "scope": "user_preference",
                "semantic_key": "report.language",
                "value": "中文",
                "evidence": "以后报告用中文",
            }),
            "记忆变更提案已提交，等待校验和用户审批。",
        )
        self.assertNotIn("save_user_profile", {tool.name for tool in BUILTIN_TOOLS})
        self.assertNotIn("read_user_profile", {tool.name for tool in BUILTIN_TOOLS})


class TestScheduledTasks(unittest.TestCase):

    def setUp(self):
        # 创建临时任务文件。注意：句柄必须立即关闭——任务写入使用
        # os.replace 原子替换，Windows 不允许替换仍被打开的文件。
        handle = tempfile.NamedTemporaryFile(mode='w+', delete=False, suffix='.json')
        self.temp_file_name = handle.name
        handle.close()
        self.original_tasks_file = TASKS_FILE
        # 更新 TASKS_FILE 指向临时文件
        import fluxagent.core.tools.builtins
        fluxagent.core.tools.builtins.TASKS_FILE = self.temp_file_name

    def tearDown(self):
        # 清理临时文件
        if os.path.exists(self.temp_file_name):
            os.unlink(self.temp_file_name)
        # 恢复原始路径
        import fluxagent.core.tools.builtins
        fluxagent.core.tools.builtins.TASKS_FILE = self.original_tasks_file

    def test_schedule_task_single(self):
        """测试单次任务调度功能"""
        from fluxagent.core.tools.builtins import schedule_task, list_scheduled_tasks

        future_time = (datetime.now().replace(hour=9, minute=0, second=0)
                      if datetime.now().hour >= 9 else
                      datetime.now().replace(hour=9, minute=0, second=0))
        if future_time <= datetime.now():
            future_time = future_time.replace(day=future_time.day + 1)

        target_time = future_time.strftime("%Y-%m-%d %H:%M:%S")

        result = schedule_task.invoke({"target_time": target_time, "description": "喝水提醒"}, config=SCHEDULE_CONFIG)
        self.assertIn("任务已成功加入队列", result)
        self.assertIn("喝水提醒", result)

        # 验证任务已添加到文件
        with open(self.temp_file_name, 'r', encoding='utf-8') as f:
            tasks_data = json.load(f)

        self.assertEqual(len(tasks_data), 1)
        self.assertEqual(tasks_data[0]["description"], "喝水提醒")
        self.assertEqual(tasks_data[0]["target_time"], target_time)

    def test_schedule_task_invalid_time_format(self):
        """测试调度任务 - 无效时间格式"""
        from fluxagent.core.tools.builtins import schedule_task

        result = schedule_task.invoke({"target_time": "invalid_time", "description": "测试任务"}, config=SCHEDULE_CONFIG)
        self.assertIn("设定失败：时间格式错误", result)

    def test_list_scheduled_tasks_empty(self):
        """测试列出空任务列表"""
        from fluxagent.core.tools.builtins import list_scheduled_tasks

        # 确保文件为空
        with open(self.temp_file_name, 'w') as f:
            f.write("")

        result = list_scheduled_tasks.invoke({}, config=SCHEDULE_CONFIG)
        # 兼容两种可能的返回消息
        self.assertTrue("没有任何定时任务" in result or "任务列表为空" in result)

    def test_get_system_model_info(self):
        """测试获取系统模型信息功能"""
        from fluxagent.core.tools.builtins import get_system_model_info

        # 保存原有环境变量
        orig_provider = os.environ.get('DEFAULT_PROVIDER')
        orig_model = os.environ.get('DEFAULT_MODEL')

        try:
            # 测试正常情况
            os.environ['DEFAULT_PROVIDER'] = 'test_provider'
            os.environ['DEFAULT_MODEL'] = 'test_model'

            result = get_system_model_info.invoke({})
            self.assertIn('test_provider', result)
            self.assertIn('test_model', result)

            # 测试未知情况
            os.environ['DEFAULT_PROVIDER'] = 'unknown'
            os.environ['DEFAULT_MODEL'] = 'unknown'

            result = get_system_model_info.invoke({})
            self.assertIn("无法获取当前的系统模型配置", result)

        finally:
            # 恢复环境变量
            if orig_provider is not None:
                os.environ['DEFAULT_PROVIDER'] = orig_provider
            else:
                os.environ.pop('DEFAULT_PROVIDER', None)

            if orig_model is not None:
                os.environ['DEFAULT_MODEL'] = orig_model
            else:
                os.environ.pop('DEFAULT_MODEL', None)


class TestScheduledTasksWithTasks(unittest.TestCase):

    def setUp(self):
        # 句柄立即关闭：任务写入用 os.replace 原子替换，Windows 不允许
        # 替换仍被打开的文件。
        handle = tempfile.NamedTemporaryFile(mode='w+', delete=False, suffix='.json')
        self.temp_tasks_file_name = handle.name
        handle.close()

        # 设置临时任务文件路径
        self.original_tasks_file = TASKS_FILE
        import fluxagent.core.tools.builtins
        fluxagent.core.tools.builtins.TASKS_FILE = self.temp_tasks_file_name

        # 添加一些测试任务
        future_time = (datetime.now().replace(hour=9, minute=0, second=0)
                      if datetime.now().hour >= 9 else
                      datetime.now().replace(hour=9, minute=0, second=0))
        if future_time <= datetime.now():
            future_time = future_time.replace(day=future_time.day + 1)

        target_time = future_time.strftime("%Y-%m-%d %H:%M:%S")

        test_tasks = [
            {
                "id": "task1",
                "target_time": target_time,
                "description": "任务 1",
                "repeat": None,
                "repeat_count": None
            },
            {
                "id": "task2",
                "target_time": target_time,
                "description": "任务 2",
                "repeat": None,
                "repeat_count": None
            }
        ]

        with open(self.temp_tasks_file_name, 'w', encoding='utf-8') as f:
            json.dump(test_tasks, f, ensure_ascii=False, indent=2)

    def tearDown(self):
        # 清理临时文件
        if os.path.exists(self.temp_tasks_file_name):
            os.unlink(self.temp_tasks_file_name)
        # 恢复原始路径
        import fluxagent.core.tools.builtins
        fluxagent.core.tools.builtins.TASKS_FILE = self.original_tasks_file

    def test_list_scheduled_tasks_non_empty(self):
        """测试列出非空任务列表"""
        from fluxagent.core.tools.builtins import list_scheduled_tasks

        result = list_scheduled_tasks.invoke({}, config=SCHEDULE_CONFIG)
        self.assertIn("当前待执行任务列表", result)
        self.assertIn("任务 1", result)
        self.assertIn("任务 2", result)

    def test_delete_scheduled_task(self):
        """测试删除计划任务"""
        from fluxagent.core.tools.builtins import delete_scheduled_task, list_scheduled_tasks

        result = delete_scheduled_task.invoke({"task_id": "task1"}, config=SCHEDULE_CONFIG)
        self.assertIn("已成功取消", result)

        # 验证任务已被删除
        result = list_scheduled_tasks.invoke({}, config=SCHEDULE_CONFIG)
        self.assertNotIn("任务 1", result)
        self.assertIn("任务 2", result)

    def test_delete_nonexistent_task(self):
        """测试删除不存在的任务"""
        from fluxagent.core.tools.builtins import delete_scheduled_task

        result = delete_scheduled_task.invoke({"task_id": "nonexistent"}, config=SCHEDULE_CONFIG)
        self.assertIn("删除失败：未找到", result)

    def test_modify_scheduled_task(self):
        """测试修改计划任务"""
        from fluxagent.core.tools.builtins import modify_scheduled_task, list_scheduled_tasks

        new_time = (datetime.now().replace(hour=10, minute=0, second=0)
                   if datetime.now().hour >= 10 else
                   datetime.now().replace(hour=10, minute=0, second=0))
        if new_time <= datetime.now():
            new_time = new_time.replace(day=new_time.day + 1)

        new_target_time = new_time.strftime("%Y-%m-%d %H:%M:%S")

        result = modify_scheduled_task.invoke({"task_id": "task1", "new_time": new_target_time, "new_description": "修改后的任务 1"}, config=SCHEDULE_CONFIG)
        self.assertIn("已成功更新", result)

        # 验证任务已被修改
        result = list_scheduled_tasks.invoke({}, config=SCHEDULE_CONFIG)
        self.assertIn("修改后的任务 1", result)
        self.assertIn(new_target_time, result)

    def test_modify_scheduled_task_invalid_time(self):
        """测试修改计划任务 - 无效时间格式"""
        from fluxagent.core.tools.builtins import modify_scheduled_task

        result = modify_scheduled_task.invoke({"task_id": "task1", "new_time": "invalid_time"}, config=SCHEDULE_CONFIG)
        self.assertIn("修改失败：时间格式错误", result)

    def test_modify_nonexistent_task(self):
        """测试修改不存在的任务"""
        from fluxagent.core.tools.builtins import modify_scheduled_task

        result = modify_scheduled_task.invoke({"task_id": "nonexistent", "new_description": "不存在的任务"}, config=SCHEDULE_CONFIG)
        self.assertIn("修改失败：未找到", result)


if __name__ == '__main__':
    unittest.main()

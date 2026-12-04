import pytest
from tests.support.workspace import TOOL_CONFIG, office_context

import io
import json
import os
import subprocess
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

from fluxagent.core.tools import sandbox_tools


def error_payload(value: str) -> dict:
    return json.loads(value)


class TestSandboxPaths(unittest.TestCase):
    def test_safe_path_and_sibling_prefix_escape(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            office = root / "office"
            sibling = root / "office_backup"
            office.mkdir()
            sibling.mkdir()
            with office_context(office):
                safe = sandbox_tools._get_safe_path("sub/file.txt")
                self.assertTrue(safe.startswith(os.path.realpath(str(office))))
                with self.assertRaises(PermissionError):
                    sandbox_tools._get_safe_path("../office_backup/secret.txt")

    def test_symlink_escape_is_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            office = root / "office"
            outside = root / "outside"
            office.mkdir()
            outside.mkdir()
            link = office / "link"
            try:
                link.symlink_to(outside, target_is_directory=True)
            except OSError:
                self.skipTest("当前 Windows 配置不允许创建测试符号链接")
            with office_context(office):
                with self.assertRaises(PermissionError):
                    sandbox_tools._get_safe_path("link/secret.txt")


class TestSandboxFiles(unittest.TestCase):
    def test_read_write_and_size_limits(self):
        with tempfile.TemporaryDirectory() as tmp:
            office = Path(tmp)
            with office_context(office):
                written = sandbox_tools.write_office_file.invoke(
                    {"filepath": "docs/a.txt", "content": "hello", "mode": "w"}
                , config=TOOL_CONFIG)
                self.assertIn("成功", written)
                self.assertEqual(
                    sandbox_tools.read_office_file.invoke({"filepath": "docs/a.txt"}, config=TOOL_CONFIG),
                    "hello",
                )
                with patch.object(sandbox_tools, "MAX_WRITE_BYTES", 4):
                    payload = error_payload(
                        sandbox_tools.write_office_file.invoke(
                            {"filepath": "large.txt", "content": "12345"}
                        , config=TOOL_CONFIG)
                    )
                    self.assertEqual(payload["error"]["code"], "payload_too_large")
                (office / "large.txt").write_text("12345", encoding="utf-8")
                with patch.object(sandbox_tools, "MAX_READ_BYTES", 4):
                    payload = error_payload(
                        sandbox_tools.read_office_file.invoke({"filepath": "large.txt"}, config=TOOL_CONFIG)
                    )
                    self.assertEqual(payload["error"]["code"], "file_too_large")

    def test_invalid_mode_and_missing_file_are_structured(self):
        with tempfile.TemporaryDirectory() as tmp:
            with office_context(tmp):
                invalid = error_payload(
                    sandbox_tools.write_office_file.invoke(
                        {"filepath": "a.txt", "content": "x", "mode": "x"}
                    , config=TOOL_CONFIG)
                )
                missing = error_payload(
                    sandbox_tools.read_office_file.invoke({"filepath": "missing.txt"}, config=TOOL_CONFIG)
                )
                self.assertFalse(invalid["ok"])
                self.assertEqual(invalid["error"]["code"], "invalid_mode")
                self.assertEqual(missing["error"]["code"], "not_found")


class TestSandboxShell(unittest.TestCase):
    def test_safe_command_uses_argv_runner(self):
        with patch.object(sandbox_tools.shutil, "which", return_value="C:\\Python\\python.exe"), patch.object(
            sandbox_tools, "_run_command", return_value=(0, "ok", "")
        ) as run:
            result = sandbox_tools.execute_office_shell.invoke(
                {"command": "python skills/demo.py"}
            , config=TOOL_CONFIG)
        self.assertIn("ok", result)
        argv = run.call_args.args[0]
        self.assertEqual(argv[0], "python")
        self.assertEqual(argv[1], "skills/demo.py")

    def test_quoted_drive_unc_url_and_shell_syntax_are_rejected(self):
        commands = [
            'python "C:\\private\\secret.py"',
            'python "\\\\server\\share\\secret.py"',
            "python a.py && python b.py",
            "python https://example.com/a.py",
            "python -c print(1)",
        ]
        for command in commands:
            with self.subTest(command=command):
                payload = error_payload(
                    sandbox_tools.execute_office_shell.invoke({"command": command}, config=TOOL_CONFIG)
                )
                self.assertEqual(payload["error"]["code"], "sandbox_violation")

    def test_timeout_and_output_limit_are_structured(self):
        with patch.object(sandbox_tools, "_parse_command", return_value=["python"]), patch.object(
            sandbox_tools,
            "_run_command",
            side_effect=subprocess.TimeoutExpired(["python"], 60),
        ):
            timeout = error_payload(
                sandbox_tools.execute_office_shell.invoke({"command": "python script.py"}, config=TOOL_CONFIG)
            )
        self.assertEqual(timeout["error"]["code"], "command_timeout")
        self.assertTrue(timeout["error"]["retryable"])

        with patch.object(sandbox_tools, "_parse_command", return_value=["python"]), patch.object(
            sandbox_tools, "_run_command", side_effect=OverflowError("too much")
        ):
            overflow = error_payload(
                sandbox_tools.execute_office_shell.invoke({"command": "python script.py"}, config=TOOL_CONFIG)
            )
        self.assertEqual(overflow["error"]["code"], "output_limit")

    def test_process_launch_uses_the_owning_session_directory(self):
        with tempfile.TemporaryDirectory() as tmp, office_context(tmp), patch.object(
            sandbox_tools, "run_command", return_value=(0, "local", "")
        ) as run:
            result = sandbox_tools._run_command(["python", "script.py"])
            self.assertEqual(result, (0, "local", ""))
            self.assertEqual(os.path.realpath(run.call_args.kwargs["cwd"]), os.path.realpath(tmp))
            self.assertEqual(run.call_args.args[0][0], sandbox_tools.sys.executable)


class TestSandboxPreflight(unittest.TestCase):
    def test_bare_filename_arguments_are_resolved_without_symlink_privileges(self):
        with patch.object(sandbox_tools, "_get_safe_path", side_effect=PermissionError("outside")) as resolve:
            self.assertFalse(sandbox_tools._safe_argument_path("link.py"))
            resolve.assert_called_once_with("link.py")

    def test_valid_requests_do_not_execute_or_create_files(self):
        with tempfile.TemporaryDirectory() as tmp:
            (Path(tmp) / "read.txt").write_text("hello", encoding="utf-8")
            with office_context(tmp), patch.object(
                sandbox_tools.shutil, "which", return_value="python"
            ), patch.object(sandbox_tools, "_run_command") as run, patch.object(
                sandbox_tools, "_run_compound"
            ) as compound, patch.object(sandbox_tools.subprocess, "Popen") as popen, patch(
                "builtins.open", side_effect=AssertionError("preflight opened file")
            ), patch.object(sandbox_tools.os, "mkdir") as mkdir, patch.object(
                sandbox_tools.os, "makedirs"
            ) as makedirs:
                for name, args in (
                    ("read_office_file", {"filepath": "read.txt"}),
                    ("read_office_file", {"filepath": "not-yet-created.txt"}),
                    ("list_office_files", {}),
                    ("write_office_file", {"filepath": "new/a.txt", "content": "hello"}),
                    ("execute_office_shell", {"command": "python script.py"}),
                    ("execute_office_shell", {"command": "mkdir new && echo hello > new/a.txt"}),
                ):
                    with self.subTest(name=name, args=args):
                        self.assertIsNone(sandbox_tools.preflight_tool_call(name, args, config=TOOL_CONFIG))
                for mocked in (run, compound, popen, mkdir, makedirs):
                    mocked.assert_not_called()
            self.assertFalse((Path(tmp) / "new").exists())

    def test_invalid_requests_fail_before_execution(self):
        with tempfile.TemporaryDirectory() as tmp, office_context(tmp):
            cases = (
                ("write_office_file", {"filepath": "../outside.txt", "content": "x"}, "sandbox_violation"),
                ("write_office_file", {"filepath": "a.txt", "content": "x", "mode": "x"}, "invalid_mode"),
                ("write_office_file", {"filepath": "a.txt"}, "invalid_arguments"),
                ("read_office_file", {"filepath": "a.txt", "other": True}, "invalid_arguments"),
                ("execute_office_shell", {"command": "unknown_program"}, "sandbox_violation"),
                ("execute_office_shell", {"command": ""}, "invalid_command"),
                ("execute_office_shell", {"command": "echo first && mkdir"}, "invalid_command"),
                ("execute_office_shell", {"command": "echo first > ../outside.txt"}, "sandbox_violation"),
                ("execute_office_shell", {"command": "echo first && unknown_program"}, "sandbox_violation"),
            )
            for name, args, code in cases:
                with self.subTest(name=name, args=args):
                    payload = error_payload(sandbox_tools.preflight_tool_call(name, args, config=TOOL_CONFIG))
                    self.assertEqual(payload["error"]["code"], code)

    def test_write_preflight_counts_utf8_and_append_separator(self):
        with tempfile.TemporaryDirectory() as tmp, office_context(tmp):
            target = Path(tmp) / "a.txt"
            target.write_text("12", encoding="utf-8")
            with patch.object(sandbox_tools, "MAX_WRITE_BYTES", 4):
                payload = error_payload(sandbox_tools.preflight_tool_call(
                    "write_office_file", {"filepath": "new.txt", "content": "你好"}
                , config=TOOL_CONFIG))
                self.assertEqual(payload["error"]["code"], "payload_too_large")
                payload = error_payload(sandbox_tools.preflight_tool_call(
                    "write_office_file", {"filepath": "a.txt", "content": "34", "mode": "a"}
                , config=TOOL_CONFIG))
                self.assertEqual(payload["error"]["code"], "file_too_large")
                payload = error_payload(sandbox_tools.write_office_file.invoke(
                    {"filepath": "a.txt", "content": "34", "mode": "a"}
                , config=TOOL_CONFIG))
                self.assertEqual(payload["error"]["code"], "file_too_large")
            self.assertEqual(target.read_text(encoding="utf-8"), "12")

    def test_single_filename_links_and_replaced_approval_target_are_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            office = root / "office"
            office.mkdir()
            outside = root / "outside.txt"
            outside.write_text("secret", encoding="utf-8")
            link = office / "link.txt"
            try:
                link.symlink_to(outside)
            except OSError:
                self.skipTest("当前 Windows 配置不允许创建测试符号链接")
            with office_context(office):
                for command in ("python link.txt", "cat link.txt", "echo x > link.txt"):
                    with self.subTest(command=command):
                        payload = error_payload(sandbox_tools.preflight_tool_call(
                            "execute_office_shell", {"command": command}
                        , config=TOOL_CONFIG))
                        self.assertEqual(payload["error"]["code"], "sandbox_violation")
                target = office / "target.txt"
                request = {"filepath": "target.txt", "content": "new"}
                self.assertIsNone(sandbox_tools.preflight_tool_call("write_office_file", request, config=TOOL_CONFIG))
                target.symlink_to(outside)
                payload = error_payload(sandbox_tools.write_office_file.invoke(request, config=TOOL_CONFIG))
                self.assertEqual(payload["error"]["code"], "sandbox_violation")
            self.assertEqual(outside.read_text(encoding="utf-8"), "secret")


if __name__ == "__main__":
    unittest.main()


@pytest.fixture(autouse=True)
def _trusted_test_office(tmp_path):
    with office_context(tmp_path):
        yield

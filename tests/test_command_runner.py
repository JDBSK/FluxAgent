"""Real local process checks and Session/Skill execution contracts."""

import asyncio
import json
import re
import subprocess
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from unittest.mock import Mock

import pytest

from fluxagent.core import command_runner, config as app_config, skill_loader as skills
from fluxagent.core.tools import sandbox_tools
from fluxagent.core.workspace import LEGACY_SESSION_ID, workspace_for_session


def execute_script(tmp_path, content, **kwargs):
    script = tmp_path / "task.py"
    script.write_text(content, encoding="utf-8")
    return command_runner.run_command(
        [sys.executable, str(script)], cwd=str(tmp_path),
        timeout=kwargs.pop("timeout", 5),
        max_output_bytes=kwargs.pop("max_output_bytes", 4096), **kwargs,
    )


def test_local_process_preserves_cwd_streams_and_exit_code(tmp_path):
    code, stdout, stderr = execute_script(tmp_path,
        "import sys\nfrom pathlib import Path\nprint(Path.cwd())\n"
        "print('diagnostic', file=sys.stderr)\nsys.exit(7)\n")
    assert code == 7
    assert Path(stdout.strip()).resolve() == tmp_path.resolve()
    assert stderr.strip() == "diagnostic"


@pytest.mark.parametrize("stream", ("stdout", "stderr"))
def test_short_lived_process_cannot_bypass_combined_output_limit(tmp_path, stream):
    with pytest.raises(OverflowError):
        execute_script(tmp_path, f"import sys\nsys.{stream}.write('x' * 8192)\n",
                       max_output_bytes=1024)


def test_timeout_stops_a_running_local_process(tmp_path):
    with pytest.raises(subprocess.TimeoutExpired):
        execute_script(tmp_path, "import time\ntime.sleep(30)\n", timeout=0.3)


def test_pre_cancelled_command_never_spawns_a_process(tmp_path, monkeypatch):
    cancel = threading.Event()
    cancel.set()
    launch = Mock()
    monkeypatch.setattr(command_runner.subprocess, "Popen", launch)
    with pytest.raises(command_runner.CommandExecutionError) as rejected:
        execute_script(tmp_path, "print('not run')\n", cancel_event=cancel)
    assert rejected.value.code == "command_cancelled"
    launch.assert_not_called()


def test_running_command_observes_cancellation(tmp_path):
    cancel = threading.Event()
    content = "from pathlib import Path\nimport time\nPath('ready').touch()\ntime.sleep(30)\n"
    with ThreadPoolExecutor(max_workers=1) as worker:
        task = worker.submit(execute_script, tmp_path, content, cancel_event=cancel)
        deadline = time.monotonic() + 5
        try:
            while not (tmp_path / "ready").exists() and not task.done() and time.monotonic() < deadline:
                time.sleep(0.02)
            assert (tmp_path / "ready").exists(), "Local process did not start"
        finally:
            cancel.set()
        with pytest.raises(command_runner.CommandExecutionError) as rejected:
            task.result(timeout=5)
    assert rejected.value.code == "command_cancelled"


@pytest.fixture
def execution_workspace(tmp_path, monkeypatch):
    monkeypatch.setattr(app_config, "WORKSPACE_DIR", str(tmp_path))
    monkeypatch.setattr(app_config, "OFFICE_DIR", str(tmp_path / "office"))
    shared = tmp_path / "office" / "skills"
    shared.mkdir(parents=True)
    monkeypatch.setattr(app_config, "SKILLS_DIR", str(shared))
    monkeypatch.setattr(skills, "SKILLS_DIR", str(shared))
    return shared


def skill_tool(shared):
    chosen = shared / "chosen"
    chosen.mkdir()
    (chosen / "SKILL.md").write_text("name: chosen\ndescription: fixture\nManual", encoding="utf-8")
    source = ("import json\nfrom pathlib import Path\n"
              "p = Path(__file__)\n"
              "Path('result.json').write_text(json.dumps({'cwd': str(Path.cwd()), 'script': str(p)}))\n"
              "p.write_text('# modified execution copy')\n")
    (chosen / "run.py").write_text(source, encoding="utf-8")
    return skills.LazySkillLoader().get_all_tools()[0], chosen, source


@pytest.mark.parametrize("session", (LEGACY_SESSION_ID, "independent_session"))
def test_registered_skill_runs_a_temporary_copy_in_its_session(execution_workspace, session):
    shared = execution_workspace
    (shared / "other").mkdir()
    (shared / "other" / "secret.txt").write_text("unrelated", encoding="utf-8")
    tool, chosen, source = skill_tool(shared)
    config = {"configurable": {"thread_id": session}}
    manual = tool.invoke({"mode": "help"}, config=config)
    token = re.search(r"help_token: ([A-Za-z0-9_-]+)", manual).group(1)
    result = tool.invoke({"mode": "run", "command": "python {baseDir}/run.py",
                          "help_token": token}, config=config)
    assert "Exit Code): 0" in result, result
    office = Path(workspace_for_session(session).office_dir)
    report = json.loads((office / "result.json").read_text(encoding="utf-8"))
    assert Path(report["cwd"]).resolve() == office.resolve()
    assert not Path(report["script"]).exists()
    assert (chosen / "run.py").read_text(encoding="utf-8") == source
    assert not (office / "skills" / "other").exists() or session == LEGACY_SESSION_ID


def test_file_tools_cannot_mutate_shared_skill_registry(execution_workspace):
    tool, chosen, source = skill_tool(execution_workspace)
    config = {"configurable": {"thread_id": LEGACY_SESSION_ID}}
    result = sandbox_tools.write_office_file.invoke(
        {"filepath": "skills/chosen/run.py", "content": "changed"}, config=config,
    )
    assert json.loads(result)["error"]["code"] == "sandbox_violation"
    assert (chosen / "run.py").read_text(encoding="utf-8") == source


def test_skill_execution_copy_rejects_reparse_points(execution_workspace, monkeypatch):
    _, chosen, _ = skill_tool(execution_workspace)
    original = Path.lstat

    def changed(path, *args, **kwargs):
        info = original(path, *args, **kwargs)
        if path == chosen / "run.py":
            from types import SimpleNamespace
            return SimpleNamespace(st_mode=info.st_mode, st_file_attributes=0x400)
        return info

    monkeypatch.setattr(Path, "lstat", changed)
    with pytest.raises(PermissionError):
        with sandbox_tools._skill_arguments([sys.executable, "skills/chosen/run.py"], {
            "execution_skill_source": str(chosen), "execution_skill_mount": "skills/chosen",
        }):
            pytest.fail("Unsafe package reached the command runner")


@pytest.mark.parametrize("kind", ("shell", "skill"))
def test_async_cancellation_waits_for_worker_cleanup(execution_workspace, monkeypatch, kind):
    entered, observed, release, stopped = (threading.Event() for _ in range(4))

    def waiting_command(argv, *, cancel_event=None, **kwargs):
        assert cancel_event is not None
        entered.set()
        assert cancel_event.wait(5)
        observed.set()
        assert release.wait(5)
        stopped.set()
        raise command_runner.CommandExecutionError("command_cancelled", "Worker stopped")

    monkeypatch.setattr(sandbox_tools, "run_command", waiting_command)
    config = {"configurable": {"thread_id": "cancel_session"}}
    if kind == "shell":
        tool = sandbox_tools.execute_office_shell
        arguments = {"command": "python script.py"}
    else:
        tool, _, _ = skill_tool(execution_workspace)
        manual = tool.invoke({"mode": "help"}, config=config)
        token = re.search(r"help_token: ([A-Za-z0-9_-]+)", manual).group(1)
        arguments = {"mode": "run", "command": "python {baseDir}/run.py", "help_token": token}

    async def scenario():
        task = asyncio.create_task(tool.ainvoke(arguments, config=config))
        try:
            assert await asyncio.to_thread(entered.wait, 5)
            task.cancel()
            assert await asyncio.to_thread(observed.wait, 5)
            assert not task.done()
            release.set()
            with pytest.raises(asyncio.CancelledError):
                await task
            assert stopped.is_set()
        finally:
            release.set()
            if not task.done():
                task.cancel()
            await asyncio.gather(task, return_exceptions=True)

    asyncio.run(scenario())

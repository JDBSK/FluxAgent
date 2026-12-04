"""Adversarial runner logic checks; no mocked result proves OS isolation."""

import asyncio
import json
import os
import re
import shutil
import threading
from pathlib import Path
from unittest.mock import Mock

import pytest

from fluxagent.core import sandbox_runner as sandbox
from fluxagent.core import config as app_config
from fluxagent.core.tools import sandbox_tools
from fluxagent.core.workspace import LEGACY_SESSION_ID


def assert_error(code, operation):
    with pytest.raises(sandbox.SandboxError) as error:
        operation()
    assert error.value.code == code


def fake_runner(tmp_path, monkeypatch, *, phase_error=None, start_rc=0,
                stop_rc=0, output_hook=None, limits=None):
    office, runtime, jobs = (tmp_path / name for name in ("office", "runtime", "jobs"))
    office.mkdir()
    runtime.mkdir()
    runner = sandbox.SandboxRunner(
        runtime_directory=str(runtime), jobs_directory=str(jobs), limits=limits,
    )
    events = []

    def available(executable=None):
        runner._runtime = runtime
        runner._cli = tmp_path / "wsb.exe"
        runner._executables = {"python": "python.exe"}

    def control(args, **kwargs):
        phase = args[0]
        events.append(phase)
        if phase_error and phase == phase_error[0]:
            raise sandbox.SandboxError(phase_error[1], "Synthetic supervisor failure")
        if phase == "start":
            return "", start_rc
        if phase == "stop":
            return "", stop_rc
        assert phase == "exec"
        run_id = args[args.index("--id") + 1]
        directory = jobs / run_id
        inputs = directory / "input"
        output = directory / "output"
        work = output / "work"
        for entry in inputs.iterdir():
            if entry.name.startswith("__fluxagent_"):
                continue
            if entry.is_dir():
                shutil.copytree(entry, work / entry.name)
            else:
                shutil.copyfile(entry, work / entry.name)
        (output / "stdout.txt").write_bytes(b"stdout from synthetic guest")
        (output / "stderr.txt").write_bytes(b"")
        if output_hook:
            output_hook(work, output)
        return "", 0

    monkeypatch.setattr(runner, "check_available", available)
    monkeypatch.setattr(runner, "_control", control)
    return runner, office, events


@pytest.mark.parametrize("argv", ([], "python script.py", ["python", "bad\x00path"], [1]))
def test_invalid_argv_never_reaches_backend(tmp_path, monkeypatch, argv):
    runner = sandbox.SandboxRunner(jobs_directory=str(tmp_path / "jobs"))
    available = Mock(side_effect=AssertionError("Bad argv reached backend"))
    monkeypatch.setattr(runner, "check_available", available)
    assert_error("sandbox_violation", lambda: runner.run(argv, office_dir=str(tmp_path)))
    available.assert_not_called()


@pytest.mark.parametrize("timeout", (0, -1, 3601, float("inf"), float("nan")))
def test_invalid_timeout_never_reaches_backend(tmp_path, monkeypatch, timeout):
    runner = sandbox.SandboxRunner(jobs_directory=str(tmp_path / "jobs"))
    available = Mock(side_effect=AssertionError("Bad timeout reached backend"))
    monkeypatch.setattr(runner, "check_available", available)
    assert_error("sandbox_violation", lambda: runner.run(
        ["python"], office_dir=str(tmp_path), timeout_seconds=timeout,
    ))
    available.assert_not_called()


@pytest.mark.parametrize("limit,files", (
    (sandbox.SandboxLimits(max_files=1), {"one.txt": b"1", "two.txt": b"2"}),
    (sandbox.SandboxLimits(max_file_bytes=2), {"large.txt": b"123"}),
    (sandbox.SandboxLimits(max_total_bytes=3), {"one.txt": b"12", "two.txt": b"34"}),
))
def test_output_tree_rejects_count_file_and_total_quota_overflow(tmp_path, limit, files):
    for relative, content in files.items():
        (tmp_path / relative).write_bytes(content)
    assert_error("sandbox_output_rejected", lambda: sandbox._tree(tmp_path, limit))


def test_output_tree_counts_empty_directories(tmp_path):
    (tmp_path / "one").mkdir()
    (tmp_path / "two").mkdir()
    assert_error("sandbox_output_rejected", lambda: sandbox._tree(
        tmp_path, sandbox.SandboxLimits(max_files=1),
    ))


def test_output_tree_rejects_hardlinks(tmp_path):
    original = tmp_path / "one.txt"
    original.write_text("not separately owned", encoding="utf-8")
    try:
        os.link(original, tmp_path / "two.txt")
    except OSError:
        pytest.skip("Filesystem cannot create hardlinks")
    assert_error("sandbox_output_rejected", lambda: sandbox._tree(tmp_path, sandbox.SandboxLimits()))


@pytest.mark.parametrize("phase,code", (
    ("start", "sandbox_start_failed"), ("start", "sandbox_timeout"),
    ("exec", "sandbox_timeout"), ("exec", "sandbox_cancelled"),
    ("exec", "sandbox_exec_failed"),
))
def test_start_exec_timeout_and_cancel_always_attempt_stop(tmp_path, monkeypatch, phase, code):
    runner, office, events = fake_runner(tmp_path, monkeypatch, phase_error=(phase, code))
    assert_error(code, lambda: runner.run(["python", "job.py"], office_dir=str(office)))
    assert events[-1] == "stop"
    assert events.count("stop") == 1
    assert not list(office.iterdir())
    journal, = runner.jobs_directory.glob("*/state.json")
    assert json.loads(journal.read_text(encoding="utf-8"))["state"] == "failed_discarded"
    assert not (journal.parent / "input").exists()
    assert not (journal.parent / "output").exists()


def test_nonzero_start_status_skips_exec_and_still_stops(tmp_path, monkeypatch):
    runner, office, events = fake_runner(tmp_path, monkeypatch, start_rc=1)
    assert_error("sandbox_start_failed", lambda: runner.run(["python"], office_dir=str(office)))
    assert events == ["start", "stop"]


def test_stop_failure_does_not_read_output_tree(tmp_path, monkeypatch):
    runner, office, events = fake_runner(tmp_path, monkeypatch, stop_rc=1)
    original_tree = sandbox._tree

    def reject_output_read(root, limits, **kwargs):
        assert root.name != "work", "Output was read before confirmed guest teardown"
        return original_tree(root, limits, **kwargs)

    monkeypatch.setattr(sandbox, "_tree", reject_output_read)
    assert_error("sandbox_cleanup_failed", lambda: runner.run(["python"], office_dir=str(office)))
    assert events == ["start", "exec", "stop"]
    journal, = runner.jobs_directory.glob("*/state.json")
    assert json.loads(journal.read_text(encoding="utf-8"))["state"] == "stop_failed"
    assert not list(office.iterdir())


def test_prelaunch_cancellation_does_not_start_guest(tmp_path, monkeypatch):
    runner, office, events = fake_runner(tmp_path, monkeypatch)
    cancelled = threading.Event()
    cancelled.set()
    assert_error("sandbox_cancelled", lambda: runner.run(
        ["python"], office_dir=str(office), cancel_event=cancelled,
    ))
    assert not events


def test_conflict_rejects_all_files_before_any_import(tmp_path, monkeypatch):
    def output(work, _output):
        (work / "existing.txt").write_text("guest changed", encoding="utf-8")
        (work / "new.txt").write_text("guest new", encoding="utf-8")

    runner, office, _ = fake_runner(tmp_path, monkeypatch, output_hook=output)
    (office / "existing.txt").write_text("before", encoding="utf-8")
    result = runner.run(["python"], office_dir=str(office))
    (office / "existing.txt").write_text("host changed", encoding="utf-8")
    assert_error("sandbox_output_conflict", lambda: runner.import_outputs(result, office_dir=str(office)))
    assert (office / "existing.txt").read_text(encoding="utf-8") == "host changed"
    assert not (office / "new.txt").exists()


def test_directory_collision_rejects_before_importing_other_files(tmp_path, monkeypatch):
    def output(work, _output):
        (work / "a_new.txt").write_text("guest new", encoding="utf-8")
        (work / "z_directory.txt").write_text("cannot replace a directory", encoding="utf-8")

    runner, office, _ = fake_runner(tmp_path, monkeypatch, output_hook=output)
    (office / "z_directory.txt").mkdir()
    result = runner.run(["python"], office_dir=str(office))
    assert_error("sandbox_output_conflict", lambda: runner.import_outputs(result, office_dir=str(office)))
    assert not (office / "a_new.txt").exists()
    assert (office / "z_directory.txt").is_dir()


def test_guest_deletion_does_not_delete_host_file(tmp_path, monkeypatch):
    def output(work, _output):
        (work / "keep.txt").unlink()

    runner, office, _ = fake_runner(tmp_path, monkeypatch, output_hook=output)
    (office / "keep.txt").write_text("host keeps this", encoding="utf-8")
    result = runner.run(["python"], office_dir=str(office))
    assert runner.import_outputs(result, office_dir=str(office)) == ()
    assert (office / "keep.txt").read_text(encoding="utf-8") == "host keeps this"


def test_import_rejects_another_session_office(tmp_path, monkeypatch):
    runner, office, _ = fake_runner(tmp_path, monkeypatch)
    result = runner.run(["python"], office_dir=str(office))
    other = tmp_path / "other_office"
    other.mkdir()
    assert_error("sandbox_violation", lambda: runner.import_outputs(result, office_dir=str(other)))
    assert not list(other.iterdir())


def test_import_revalidates_output_quota_after_run(tmp_path, monkeypatch):
    runner, office, _ = fake_runner(
        tmp_path, monkeypatch, limits=sandbox.SandboxLimits(max_file_bytes=4),
    )
    result = runner.run(["python"], office_dir=str(office))
    work = Path(result.run_directory) / "output" / "work"
    (work / "late.txt").write_bytes(b"12345")
    assert_error("sandbox_output_rejected", lambda: runner.import_outputs(result, office_dir=str(office)))
    assert not list(office.iterdir())


@pytest.mark.parametrize("cancelled", (True, False))
def test_supervisor_cancel_timeout_kills_supervisor(tmp_path, monkeypatch, cancelled):
    runner = sandbox.SandboxRunner(jobs_directory=str(tmp_path / "jobs"))
    runner._cli = tmp_path / "wsb.exe"
    process = Mock()
    process.poll.return_value = None
    popen = Mock(return_value=process)
    monkeypatch.setattr(sandbox.subprocess, "Popen", popen)
    event = threading.Event()
    if cancelled:
        event.set()
    code = "sandbox_cancelled" if cancelled else "sandbox_timeout"
    assert_error(code, lambda: runner._control(
        ["exec", "--id", "abc"], timeout=0, cancel_event=event,
    ))
    process.kill.assert_called_once()
    process.wait.assert_called_once()
    assert popen.call_args.args[0][0] == str(runner._cli)
    assert popen.call_args.kwargs["shell"] is False


@pytest.mark.parametrize("operation", ("read", "write", "list"))
def test_legacy_file_tools_cannot_access_shared_skill_registry(tmp_path, monkeypatch, operation):
    office = tmp_path / "office"
    package = office / "skills" / "chosen"
    package.mkdir(parents=True)
    script = package / "run.py"
    script.write_text("original shared skill", encoding="utf-8")
    monkeypatch.setattr(app_config, "WORKSPACE_DIR", str(tmp_path))
    monkeypatch.setattr(app_config, "OFFICE_DIR", str(office))
    monkeypatch.setattr(app_config, "SKILLS_DIR", str(office / "skills"))
    config = {"configurable": {"thread_id": LEGACY_SESSION_ID}}
    if operation == "read":
        result = sandbox_tools.read_office_file.invoke({"filepath": "skills/chosen/run.py"}, config=config)
    elif operation == "write":
        result = sandbox_tools.write_office_file.invoke(
            {"filepath": "skills/chosen/run.py", "content": "replace shared program"}, config=config,
        )
    else:
        result = sandbox_tools.list_office_files.invoke({"sub_dir": "skills"}, config=config)
    assert json.loads(result)["error"]["code"] == "sandbox_violation"
    assert script.read_text(encoding="utf-8") == "original shared skill"
    listing = sandbox_tools.list_office_files.invoke({}, config=config)
    assert "skills" not in listing


def test_legacy_skill_plans_and_snapshots_only_selected_registered_package(tmp_path, monkeypatch):
    import fluxagent.core.skill_loader as skills

    captured = {}

    def output(work, _output):
        captured["files"] = {path.relative_to(work).as_posix() for path in work.rglob("*") if path.is_file()}
        (work / "legacy_result.txt").write_text("selected package executed", encoding="utf-8")

    runner, office, _ = fake_runner(tmp_path, monkeypatch, output_hook=output)
    shared = office / "skills"
    chosen = shared / "chosen"
    chosen.mkdir(parents=True)
    (chosen / "SKILL.md").write_text("name: chosen\ndescription: fixture\nManual", encoding="utf-8")
    (chosen / "run.py").write_text("print('selected')", encoding="utf-8")
    other = shared / "other"
    other.mkdir()
    (other / "secret.txt").write_text("never shared with this task", encoding="utf-8")
    monkeypatch.setattr(app_config, "WORKSPACE_DIR", str(tmp_path))
    monkeypatch.setattr(app_config, "OFFICE_DIR", str(office))
    monkeypatch.setattr(app_config, "SKILLS_DIR", str(shared))
    monkeypatch.setattr(skills, "SKILLS_DIR", str(shared))
    class ExistingRunner(sandbox.SandboxRunner):
        def __new__(cls):
            return runner

    monkeypatch.setattr(sandbox, "SandboxRunner", ExistingRunner)
    config = {"configurable": {"thread_id": LEGACY_SESSION_ID}}
    skill, = skills.LazySkillLoader().get_all_tools()
    manual = skill.invoke({"mode": "help"}, config=config)
    token = re.search(r"help_token: ([A-Za-z0-9_-]+)", manual).group(1)
    result = skill.invoke({
        "mode": "run", "command": "python {baseDir}/run.py", "help_token": token,
    }, config=config)
    assert "退出码 (Exit Code): 0" in result, result
    assert "skills/chosen/run.py" in captured["files"]
    assert not any(path.startswith("skills/other/") for path in captured["files"])
    assert (office / "legacy_result.txt").read_text(encoding="utf-8") == "selected package executed"
    assert (chosen / "run.py").read_text(encoding="utf-8") == "print('selected')"


@pytest.mark.parametrize("malicious_path", ("skills/chosen/run.py", "skills/new_package/SKILL.md"))
def test_guest_output_cannot_modify_or_extend_shared_skill_registry(tmp_path, monkeypatch, malicious_path):
    def output(work, _output):
        (work / "a_valid_result.txt").write_text("should remain quarantined", encoding="utf-8")
        target = work / malicious_path
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text("unapproved shared Skill mutation", encoding="utf-8")

    runner, office, _ = fake_runner(tmp_path, monkeypatch, output_hook=output)
    shared = office / "skills"
    chosen = shared / "chosen"
    chosen.mkdir(parents=True)
    original = chosen / "run.py"
    original.write_text("original registered program", encoding="utf-8")
    monkeypatch.setattr(app_config, "SKILLS_DIR", str(shared))
    result = runner.run(
        ["python", "skills/chosen/run.py"], office_dir=str(office),
        skill_source=str(chosen), skill_mount="skills/chosen",
    )
    with pytest.raises(sandbox.SandboxError):
        runner.import_outputs(result, office_dir=str(office))
    assert original.read_text(encoding="utf-8") == "original registered program"
    assert not (shared / "new_package").exists()
    assert not (office / "a_valid_result.txt").exists()


@pytest.mark.parametrize("kind", ("shell", "skill"))
def test_async_cancellation_signals_runner_and_waits_for_teardown(tmp_path, monkeypatch, kind):
    import fluxagent.core.skill_loader as skills

    entered = threading.Event()
    cancel_observed = threading.Event()
    release_stop = threading.Event()
    stopped = threading.Event()
    selected_sources = []

    class WaitingRunner:
        def run(self, argv, *, cancel_event=None, **kwargs):
            selected_sources.append(kwargs.get("skill_source"))
            assert cancel_event is not None
            entered.set()
            assert cancel_event.wait(3), "Async tool did not signal task cancellation"
            cancel_observed.set()
            assert release_stop.wait(3), "Test did not release synthetic teardown"
            stopped.set()
            raise sandbox.SandboxError("sandbox_cancelled", "Synthetic guest stopped")

    monkeypatch.setattr(sandbox, "SandboxRunner", WaitingRunner)
    monkeypatch.setattr(app_config, "WORKSPACE_DIR", str(tmp_path))
    monkeypatch.setattr(app_config, "OFFICE_DIR", str(tmp_path / "office"))
    config = {"configurable": {"thread_id": "cancel_session"}}
    if kind == "shell":
        tool = sandbox_tools.execute_office_shell
        arguments = {"command": "python script.py"}
    else:
        shared = tmp_path / "shared_skills"
        package = shared / "chosen"
        package.mkdir(parents=True)
        (package / "SKILL.md").write_text("name: chosen\ndescription: fixture\nManual", encoding="utf-8")
        (package / "run.py").write_text("print('fixture')", encoding="utf-8")
        monkeypatch.setattr(skills, "SKILLS_DIR", str(shared))
        tool, = skills.LazySkillLoader().get_all_tools()
        manual = tool.invoke({"mode": "help"}, config=config)
        token = re.search(r"help_token: ([A-Za-z0-9_-]+)", manual).group(1)
        arguments = {"mode": "run", "command": "python {baseDir}/run.py", "help_token": token}

    async def scenario():
        task = asyncio.create_task(tool.ainvoke(arguments, config=config))
        try:
            assert await asyncio.to_thread(entered.wait, 2), "Worker did not enter runner"
            task.cancel()
            assert await asyncio.to_thread(cancel_observed.wait, 2)
            assert not task.done(), "Cancellation returned while guest teardown was still running"
            release_stop.set()
            with pytest.raises(asyncio.CancelledError):
                await asyncio.wait_for(task, 2)
            assert stopped.is_set()
        finally:
            release_stop.set()

    asyncio.run(scenario())
    assert bool(selected_sources[0]) == (kind == "skill")

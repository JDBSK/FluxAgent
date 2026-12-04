"""Runner logic tests; the separately opted-in VM test never mocks isolation."""

import hashlib
import json
import os
import shutil
from pathlib import Path
from unittest.mock import Mock
from xml.etree.ElementTree import fromstring

import pytest

from fluxagent.core.sandbox_runner import (
    SandboxError, SandboxLimits, SandboxResult, SandboxRunner, _monitor_output, _tree,
)


class FakeSupervisor(SandboxRunner):
    """Simulate supervisor responses, not OS isolation."""

    def __init__(self, root, *, stop_fails=False):
        super().__init__(runtime_directory=str(root / "runtime"), jobs_directory=str(root / "jobs"))
        self.root = root
        self.calls = []
        self.stop_fails = stop_fails
        (root / "runtime").mkdir()

    def check_available(self, executable=None):
        self._runtime = self.root / "runtime"
        self._executables = {"python": "python.exe"}

    def _control(self, args, **kwargs):
        self.calls.append(args)
        if args[0] == "start":
            self.configuration = fromstring(args[args.index("--config") + 1])
        if args[0] == "exec":
            directory = self.jobs_directory / args[args.index("--id") + 1]
            for source in (directory / "input").iterdir():
                if not source.name.startswith("__fluxagent_"):
                    if source.is_dir():
                        shutil.copytree(source, directory / "output" / "work" / source.name)
                    else:
                        shutil.copyfile(source, directory / "output" / "work" / source.name)
            (directory / "output" / "work" / "result.txt").write_text("ok")
            (directory / "output" / "stdout.txt").write_text("done")
            (directory / "output" / "stderr.txt").write_text("")
        return "", int(args[0] == "stop" and self.stop_fails)


def test_unavailable_never_launches_task_on_host(tmp_path, monkeypatch):
    monkeypatch.delenv("FLUXAGENT_SANDBOX_RUNTIME", raising=False)
    popen = Mock()
    monkeypatch.setattr("fluxagent.core.sandbox_runner.subprocess.Popen", popen)
    runner = SandboxRunner(jobs_directory=str(tmp_path / "jobs"))
    with pytest.raises(SandboxError, match="runtime|wsb|Windows Sandbox") as rejected:
        runner.run(["python", "task.py"], office_dir=str(tmp_path))
    assert rejected.value.code == "sandbox_unavailable"
    popen.assert_not_called()


def test_run_uses_isolated_snapshot_then_stops_before_import(tmp_path):
    office = tmp_path / "office"
    office.mkdir()
    (office / "task.py").write_text("print('ok')")
    runner = FakeSupervisor(tmp_path)
    result = runner.run([r"C:\HostPython\python.exe", "task.py"], office_dir=str(office))
    assert result.returncode == 0 and result.stdout == "done"
    assert [call[0] for call in runner.calls] == ["start", "exec", "stop"]
    assert not (office / "result.txt").exists()
    assert runner.import_outputs(result, office_dir=str(office)) == ("result.txt",)
    assert (office / "result.txt").read_text() == "ok"
    assert runner.configuration.findtext("Networking") == "Disable"
    assert runner.configuration.findtext("ClipboardRedirection") == "Disable"
    assert runner.configuration.findtext("MemoryInMB") == "1024"
    shares = runner.configuration.findall("MappedFolders/MappedFolder")
    assert [share.findtext("ReadOnly") for share in shares] == ["true", "true", "false"]
    assert all(share.findtext("HostFolder") != str(office) for share in shares)


def test_stop_failure_quarantines_output(tmp_path):
    office = tmp_path / "office"
    office.mkdir()
    runner = FakeSupervisor(tmp_path, stop_fails=True)
    with pytest.raises(SandboxError) as rejected:
        runner.run(["python", "task.py"], office_dir=str(office))
    assert rejected.value.code == "sandbox_cleanup_failed"
    assert not (office / "result.txt").exists()


def test_skill_snapshot_contains_only_selected_package(tmp_path):
    office = tmp_path / "office"
    office.mkdir()
    selected = tmp_path / "shared" / "chosen"
    selected.mkdir(parents=True)
    (selected / "run.py").write_text("print('chosen')")
    other = tmp_path / "shared" / "other"
    other.mkdir()
    (other / "secret.txt").write_text("not for this task")
    runner = FakeSupervisor(tmp_path)
    result = runner.run(["python", "skills/chosen/run.py"], office_dir=str(office),
                        skill_source=str(selected), skill_mount="skills/chosen")
    inputs = Path(result.run_directory) / "input"
    assert (inputs / "skills" / "chosen" / "run.py").exists()
    assert not (inputs / "skills" / "other").exists()
    runner.import_outputs(result, office_dir=str(office))
    assert not (office / "skills" / "chosen" / "run.py").exists()


def test_output_conflict_and_quotas(tmp_path):
    office = tmp_path / "office"
    office.mkdir()
    (office / "result.txt").write_text("before")
    runner = FakeSupervisor(tmp_path)
    result = runner.run(["python", "task.py"], office_dir=str(office))
    (office / "result.txt").write_text("concurrent host edit")
    with pytest.raises(SandboxError) as rejected:
        runner.import_outputs(result, office_dir=str(office))
    assert rejected.value.code == "sandbox_output_conflict"
    assert (office / "result.txt").read_text() == "concurrent host edit"
    with pytest.raises(SandboxError):
        _tree(office, SandboxLimits(max_file_bytes=1))
    with pytest.raises(SandboxError):
        _monitor_output(office, SandboxLimits(max_file_bytes=1, max_output_bytes=1))


def test_reparse_output_is_rejected(tmp_path):
    from unittest.mock import patch
    output = tmp_path / "output"
    output.mkdir()
    (output / "file.txt").write_text("file")
    original = Path.lstat

    def reparse(path):
        info = original(path)
        if path.name == "file.txt":
            from types import SimpleNamespace
            return SimpleNamespace(st_mode=info.st_mode, st_file_attributes=0x400)
        return info

    with patch.object(Path, "lstat", reparse), pytest.raises(SandboxError):
        _tree(output, SandboxLimits())

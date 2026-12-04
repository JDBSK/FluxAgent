"""Host-owned lifecycle and cleanup checks; no guest isolation is mocked as real."""

import json
import uuid
from pathlib import Path
from unittest.mock import Mock

import pytest

from fluxagent.core.sandbox_runner import SandboxError, SandboxResult, SandboxRunner


def _task(root: Path, state="completed"):
    runner = SandboxRunner(jobs_directory=str(root / "jobs"))
    run_id = uuid.uuid4().hex
    directory = runner.jobs_directory / run_id
    (directory / "input").mkdir(parents=True)
    (directory / "output" / "work").mkdir(parents=True)
    (directory / "input" / "private.txt").write_text("input snapshot")
    (directory / "output" / "stdout.txt").write_text("private log")
    runner._journal(directory, run_id, state)
    office = root / "office"
    office.mkdir(exist_ok=True)
    result = SandboxResult(run_id, 0, "", "", str(directory), str(office), {}, ())
    return runner, directory, result


def test_discard_removes_payload_and_preserves_bounded_host_journal(tmp_path):
    runner, directory, result = _task(tmp_path)
    outside = tmp_path / "outside.txt"
    outside.write_text("keep")
    runner.discard_outputs(result)
    assert not (directory / "input").exists()
    assert not (directory / "output").exists()
    assert json.loads((directory / "state.json").read_text())["state"] == "discarded"
    assert outside.read_text() == "keep"
    runner.discard_outputs(result)  # Repeat cleanup is harmless while retained.


def test_discard_never_deletes_unconfirmed_vm_payload(tmp_path):
    runner, directory, result = _task(tmp_path, state="stop_failed")
    with pytest.raises(SandboxError) as rejected:
        runner.discard_outputs(result)
    assert rejected.value.code == "sandbox_cleanup_failed"
    assert (directory / "input" / "private.txt").exists()
    assert (directory / "output" / "stdout.txt").exists()


def test_orphan_recovery_stops_before_payload_cleanup(tmp_path):
    runner, directory, result = _task(tmp_path, state="stop_failed")
    calls = []

    def stop(args, **kwargs):
        assert (directory / "output" / "stdout.txt").exists()
        calls.append(args)
        return "", 0

    runner._control = stop
    runner._recover()
    assert calls == [["stop", "--id", result.run_id]]
    assert not (directory / "output").exists()
    assert json.loads((directory / "state.json").read_text())["state"] == "recovered_discarded"


def test_retention_prunes_only_discarded_journals(tmp_path):
    runner, directory, result = _task(tmp_path, state="stop_failed")
    for _ in range(103):
        run_id = uuid.uuid4().hex
        finished = runner.jobs_directory / run_id
        finished.mkdir()
        runner._journal(finished, run_id, "discarded")
    runner._prune_journals()
    records = [path for path in runner.jobs_directory.iterdir() if path != directory]
    assert len(records) == 100
    assert (directory / "output" / "stdout.txt").exists()


@pytest.mark.parametrize("timeout", [float("nan"), float("inf"), float("-inf"), "60", True])
def test_invalid_timeout_rejected_before_backend_probe(tmp_path, timeout):
    runner = SandboxRunner(jobs_directory=str(tmp_path / "jobs"))
    runner.check_available = Mock()
    with pytest.raises(SandboxError) as rejected:
        runner.run(["python", "task.py"], office_dir=str(tmp_path / "office"), timeout_seconds=timeout)
    assert rejected.value.code == "sandbox_violation"
    runner.check_available.assert_not_called()


@pytest.mark.parametrize("stop_fails", [False, True])
def test_run_failure_cleans_only_confirmed_stopped_payload(tmp_path, stop_fails):
    office = tmp_path / "office"
    office.mkdir()
    (office / "task.py").write_text("print('task')")
    runtime = tmp_path / "runtime"
    runtime.mkdir()
    runner = SandboxRunner(runtime_directory=str(runtime), jobs_directory=str(tmp_path / "jobs"))

    def available(executable):
        runner._runtime = runtime
        runner._executables = {"python": "python.exe"}

    def control(args, **kwargs):
        if args[0] == "exec":
            raise SandboxError("sandbox_timeout", "simulated task timeout")
        return "", int(args[0] == "stop" and stop_fails)

    runner.check_available = available
    runner._control = control
    with pytest.raises(SandboxError):
        runner.run(["python", "task.py"], office_dir=str(office))
    directory, = runner.jobs_directory.iterdir()
    record = json.loads((directory / "state.json").read_text())
    assert record["state"] == ("stop_failed" if stop_fails else "failed_discarded")
    assert (directory / "input").exists() is stop_fails
    assert (directory / "output").exists() is stop_fails


@pytest.mark.parametrize("collision", ["directory", "parent_file"])
def test_import_prevalidates_all_targets_before_first_write(tmp_path, collision):
    runner, directory, result = _task(tmp_path)
    office = Path(result.office_directory)
    source = directory / "output" / "work"
    (source / "a-first.txt").write_text("must not import")
    if collision == "directory":
        (source / "z-target.txt").write_text("file")
        (office / "z-target.txt").mkdir()
    else:
        (source / "z-parent").mkdir()
        (source / "z-parent" / "child.txt").write_text("file")
        (office / "z-parent").write_text("existing host file")
    with pytest.raises((SandboxError, OSError)):
        runner.import_outputs(result, office_dir=str(office))
    assert not (office / "a-first.txt").exists()

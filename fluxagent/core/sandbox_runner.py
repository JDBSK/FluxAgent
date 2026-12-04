"""Fail-closed external execution through the Windows Sandbox CLI.

Only the trusted Windows ``wsb.exe`` supervisor runs on the host. Task programs
run in a disposable guest with networking and device/clipboard sharing disabled.
The guest sees a read-only input snapshot and runtime, plus one writable output
directory. A missing runtime or CLI is an error, never a host-execution fallback.

This backend needs the recent Windows Sandbox CLI, not just WindowsSandbox.exe.
It does not provide per-task CPU/disk quotas. A killed/crashed host cannot promise
immediate VM termination; journals allow the next runner to stop orphaned VMs.
Real guest isolation still needs acceptance testing on a provisioned Windows host.
"""

from __future__ import annotations

import hashlib
import ctypes
import json
import math
import ntpath
import os
import re
import shutil
import stat
import subprocess
import tempfile
import threading
import time
import uuid
from dataclasses import dataclass
from pathlib import Path, PureWindowsPath
from typing import Sequence
from xml.etree.ElementTree import Element, SubElement, tostring


class SandboxError(RuntimeError):
    """A stable error code suitable for the tool's existing JSON envelope."""

    def __init__(self, code: str, message: str):
        super().__init__(message)
        self.code = code


@dataclass(frozen=True)
class SandboxLimits:
    max_files: int = 1000
    max_file_bytes: int = 1024 * 1024
    max_total_bytes: int = 16 * 1024 * 1024
    max_output_bytes: int = 1024 * 1024
    memory_mb: int = 1024

    def __post_init__(self) -> None:
        if any(value <= 0 for value in (self.max_files, self.max_file_bytes,
                                       self.max_total_bytes, self.max_output_bytes, self.memory_mb)):
            raise ValueError("Sandbox limits must be positive.")


@dataclass(frozen=True)
class SandboxResult:
    run_id: str
    exit_code: int
    stdout: str
    stderr: str
    run_directory: str
    office_directory: str
    input_hashes: dict[str, str]
    output_files: tuple[str, ...]
    state: str = "completed"

    @property
    def returncode(self) -> int:
        return self.exit_code


_REPARSE_POINT = getattr(stat, "FILE_ATTRIBUTE_REPARSE_POINT", 0x400)
_INPUT = r"C:\FluxAgent\Input"
_RUNTIME = r"C:\FluxAgent\Runtime"
_OUTPUT = r"C:\FluxAgent\Output"
_WORK = _OUTPUT + r"\work"
_UUID = re.compile(r"^(?:[a-f0-9]{32}|[a-f0-9]{8}-[a-f0-9]{4}-[a-f0-9]{4}-[a-f0-9]{4}-[a-f0-9]{12})$")
_ACTIVE_GUARD = threading.Lock()
_ACTIVE_RUNS: set[str] = set()
_CLEANUP_GUARD = threading.RLock()
_STOPPED_STATES = frozenset({"stopped", "completed", "imported", "recovered",
                             "discarded", "failed_discarded", "recovered_discarded"})
_DISCARDED_STATES = frozenset({"discarded", "failed_discarded", "recovered_discarded"})
_MAX_JOURNALS = 100


def _command_key(value: str) -> str:
    return ntpath.basename(value).casefold().removesuffix(".exe")


def _owner_alive(pid: int) -> bool:
    if pid == os.getpid():
        return True
    if os.name != "nt":
        return True  # Never guess that another supervisor is dead.
    kernel = ctypes.WinDLL("kernel32", use_last_error=True)
    kernel.OpenProcess.restype = ctypes.c_void_p
    handle = kernel.OpenProcess(0x1000, False, pid)  # QUERY_LIMITED_INFORMATION
    if not handle:
        return ctypes.get_last_error() != 87  # INVALID_PARAMETER means no process.
    try:
        code = ctypes.c_ulong()
        if not kernel.GetExitCodeProcess(ctypes.c_void_p(handle), ctypes.byref(code)):
            return True
        return code.value == 259  # STILL_ACTIVE
    finally:
        kernel.CloseHandle(ctypes.c_void_p(handle))


def _ordinary_path(path: Path, *, allow_missing: bool = False) -> None:
    """Reject links/reparse points in every existing component, including root."""
    for component in reversed((path, *path.parents)):
        try:
            info = component.lstat()
        except FileNotFoundError:
            if allow_missing:
                continue
            raise SandboxError("sandbox_violation", f"Path does not exist: {component}")
        if stat.S_ISLNK(info.st_mode) or getattr(info, "st_file_attributes", 0) & _REPARSE_POINT:
            raise SandboxError("sandbox_violation", f"Link/reparse point is forbidden: {component}")


def _tree(root: Path, limits: SandboxLimits, *, excluded: frozenset[str] = frozenset()) -> dict[str, str]:
    """Validate a complete tree before copying anything into a trusted directory."""
    _ordinary_path(root)
    result: dict[str, str] = {}
    total = 0
    entries = 0
    pending = [root]
    while pending:
        directory = pending.pop()
        for path in directory.iterdir():
            if path.relative_to(root).as_posix() in excluded:
                continue
            entries += 1
            if entries > limits.max_files:
                raise SandboxError("sandbox_output_rejected", "Too many files/directories.")
            _ordinary_path(path)
            info = path.lstat()
            if stat.S_ISDIR(info.st_mode):
                pending.append(path)
                continue
            if not stat.S_ISREG(info.st_mode) or info.st_nlink > 1:
                raise SandboxError("sandbox_output_rejected", "Only ordinary unlinked files are allowed.")
            relative = path.relative_to(root).as_posix()
            if any(":" in part or part.endswith((".", " ")) for part in Path(relative).parts):
                raise SandboxError("sandbox_output_rejected", "Ambiguous Windows filename.")
            total += info.st_size
            if info.st_size > limits.max_file_bytes or total > limits.max_total_bytes:
                raise SandboxError("sandbox_output_rejected", "File or total output quota exceeded.")
            result[relative] = hashlib.sha256(path.read_bytes()).hexdigest()
    return result


def _monitor_output(root: Path, limits: SandboxLimits) -> None:
    """Best-effort live quotas; no hashing/reading while the guest can write.

    A writer can exceed a polling limit before the next check. This is not a
    filesystem/disk quota and must not be advertised as one.
    """
    _ordinary_path(root)
    total = count = 0
    pending = [root]
    while pending:
        directory = pending.pop()
        _ordinary_path(directory)
        for path in directory.iterdir():
            count += 1
            if count > limits.max_files + 3:  # work directory and two log files
                raise SandboxError("sandbox_output_rejected", "Live output entry quota exceeded.")
            _ordinary_path(path)
            info = path.lstat()
            if stat.S_ISDIR(info.st_mode):
                pending.append(path)
            elif stat.S_ISREG(info.st_mode) and info.st_nlink <= 1:
                cap = limits.max_output_bytes if path.parent == root else limits.max_file_bytes
                total += info.st_size
                if info.st_size > cap or total > limits.max_total_bytes + 2 * limits.max_output_bytes:
                    raise SandboxError("sandbox_output_rejected", "Live output byte quota exceeded.")
            else:
                raise SandboxError("sandbox_output_rejected", "Unsafe live output file type.")


class SandboxRunner:
    """Windows Sandbox supervisor with an explicit offline runtime allowlist.

    ``FLUXAGENT_SANDBOX_RUNTIME`` names an administrator-provisioned directory
    containing ``manifest.json`` with ``{"executables": {"python": "python.exe"}}``.
    Values must be relative .exe files inside that runtime. No host PATH lookup is
    used for task programs. Additional dependencies belong in this runtime.
    """

    def __init__(self, *, runtime_directory: str | None = None,
                 jobs_directory: str | None = None, limits: SandboxLimits | None = None):
        self.runtime_directory = runtime_directory or os.getenv("FLUXAGENT_SANDBOX_RUNTIME", "")
        if jobs_directory is None:
            from .config import WORKSPACE_DIR
            jobs_directory = os.path.join(WORKSPACE_DIR, "sandbox_runs")
        self.jobs_directory = Path(jobs_directory).absolute()
        self.limits = limits or SandboxLimits()
        self._cli: Path | None = None
        self._runtime: Path | None = None
        self._executables: dict[str, str] = {}

    def check_available(self, executable: str | None = None) -> None:
        if os.name != "nt":
            raise SandboxError("sandbox_unavailable", "This backend requires Windows Sandbox CLI.")
        cli = Path(os.environ.get("SystemRoot", r"C:\Windows")) / "System32" / "wsb.exe"
        if not cli.is_file():
            raise SandboxError("sandbox_unavailable", "wsb.exe is not installed; host execution is disabled.")
        _ordinary_path(cli)
        if not self.runtime_directory:
            raise SandboxError("sandbox_unavailable", "FLUXAGENT_SANDBOX_RUNTIME must provide an offline runtime.")
        runtime = Path(self.runtime_directory).absolute()
        _ordinary_path(runtime)
        manifest = runtime / "manifest.json"
        _ordinary_path(manifest)
        try:
            if manifest.stat().st_size > 65536:
                raise ValueError("manifest too large")
            commands = json.loads(manifest.read_text(encoding="utf-8")).get("executables")
            if not isinstance(commands, dict) or not commands:
                raise ValueError("executables must be a nonempty mapping")
            checked = {}
            for name, relative in commands.items():
                if not isinstance(name, str) or not isinstance(relative, str):
                    raise ValueError("executable names/paths must be strings")
                guest = PureWindowsPath(relative)
                if (guest.is_absolute() or guest.drive or ".." in guest.parts
                        or guest.suffix.lower() != ".exe" or ":" in relative):
                    raise ValueError("only relative .exe paths are supported")
                host = runtime.joinpath(*guest.parts)
                _ordinary_path(host)
                if not host.is_file():
                    raise ValueError("runtime executable is missing")
                if ntpath.basename(name) != name or not _command_key(name):
                    raise ValueError("executable names must not contain a path")
                key = _command_key(name)
                if key in checked and checked[key] != str(guest):
                    raise ValueError("ambiguous executable alias")
                checked[key] = str(guest)
        except (OSError, ValueError, TypeError) as exc:
            raise SandboxError("sandbox_unavailable", f"Invalid offline runtime manifest: {exc}") from exc
        # Probe actual local CLI capabilities before accepting this backend.
        self._cli = cli
        try:
            for args, expected in [(["--help"], ("start", "exec", "stop", "--raw")),
                                   (["start", "--help"], ("--id", "--config")),
                                   (["exec", "--help"], ("--id", "--command", "--run-as"))]:
                text, rc = self._control(args, timeout=10)
                if rc != 0 or any(token not in text for token in expected):
                    raise SandboxError("sandbox_unavailable", "Installed wsb CLI lacks required lifecycle commands.")
        except (OSError, subprocess.SubprocessError) as exc:
            raise SandboxError("sandbox_unavailable", f"Cannot probe Windows Sandbox CLI: {exc}") from exc
        self._runtime, self._executables = runtime, checked
        if executable is not None and _command_key(executable) not in checked:
            raise SandboxError("sandbox_unavailable", f"Offline runtime does not provide {ntpath.basename(executable)}.")

    def _control(self, args: list[str], *, timeout: float,
                 cancel_event: threading.Event | None = None,
                 output_directory: Path | None = None) -> tuple[str, int]:
        """Run only the host supervisor; never execute a task executable here."""
        if self._cli is None:
            raise SandboxError("sandbox_unavailable", "Sandbox CLI has not been checked.")
        with tempfile.TemporaryFile() as capture:
            process = subprocess.Popen(
                [str(self._cli), *args], stdin=subprocess.DEVNULL, stdout=capture,
                stderr=subprocess.STDOUT, shell=False,
                creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
            )
            deadline = time.monotonic() + timeout
            while process.poll() is None:
                if output_directory is not None:
                    try:
                        _monitor_output(output_directory, self.limits)
                    except (OSError, SandboxError):
                        process.kill()
                        process.wait(timeout=5)
                        raise
                if cancel_event is not None and cancel_event.is_set():
                    process.kill()
                    process.wait(timeout=5)
                    raise SandboxError("sandbox_cancelled", "Sandbox task was cancelled.")
                if time.monotonic() >= deadline:
                    process.kill()
                    process.wait(timeout=5)
                    raise SandboxError("sandbox_timeout", "Sandbox supervisor timed out.")
                time.sleep(0.05)
            capture.seek(0)
            return capture.read(65536).decode("utf-8", errors="replace"), int(process.returncode)

    def _configuration(self, inputs: Path, output: Path) -> str:
        root = Element("Configuration")
        for name in ("Networking", "ClipboardRedirection", "AudioInput", "VideoInput",
                     "PrinterRedirection", "vGPU"):
            SubElement(root, name).text = "Disable"
        SubElement(root, "MemoryInMB").text = str(self.limits.memory_mb)
        folders = SubElement(root, "MappedFolders")
        for host, guest, read_only in [(inputs, _INPUT, True), (self._runtime, _RUNTIME, True),
                                      (output, _OUTPUT, False)]:
            item = SubElement(folders, "MappedFolder")
            SubElement(item, "HostFolder").text = str(host)
            SubElement(item, "SandboxFolder").text = guest
            SubElement(item, "ReadOnly").text = str(read_only).lower()
        return tostring(root, encoding="unicode")

    @staticmethod
    def _journal(directory: Path, run_id: str, state: str) -> None:
        temporary = directory / "state.tmp"
        temporary.write_text(json.dumps({"run_id": run_id, "state": state, "host_pid": os.getpid()}), encoding="utf-8")
        os.replace(temporary, directory / "state.json")

    def _recover(self) -> None:
        for directory in self.jobs_directory.iterdir():
            if not directory.is_dir() or not _UUID.fullmatch(directory.name):
                continue
            _ordinary_path(directory)
            record = directory / "state.json"
            if not record.exists():
                continue
            _ordinary_path(record)
            try:
                state = json.loads(record.read_text(encoding="utf-8"))
            except (OSError, ValueError) as exc:
                raise SandboxError("sandbox_cleanup_failed", "Unusable sandbox recovery journal.") from exc
            if state.get("run_id") != directory.name:
                raise SandboxError("sandbox_cleanup_failed", "Invalid sandbox recovery owner.")
            if state.get("state") in {"starting", "running", "stop_failed"}:
                with _ACTIVE_GUARD:
                    active = directory.name in _ACTIVE_RUNS
                owner = state.get("host_pid")
                if active or (isinstance(owner, int) and owner != os.getpid() and _owner_alive(owner)):
                    continue
                if not isinstance(owner, int):
                    raise SandboxError("sandbox_cleanup_failed", "Sandbox journal lacks an owner PID.")
                _, rc = self._control(["stop", "--id", directory.name], timeout=20)
                if rc:
                    raise SandboxError("sandbox_cleanup_failed", "Could not stop previous sandbox; execution refused.")
                self._journal(directory, directory.name, "recovered")
                self._discard_payload(directory, directory.name, state="recovered_discarded")

    def _task_directory(self, run_id: str, directory: str | Path) -> Path:
        path = Path(directory).absolute()
        if not _UUID.fullmatch(run_id) or path != self.jobs_directory / run_id:
            raise SandboxError("sandbox_violation", "Unexpected sandbox task directory.")
        _ordinary_path(self.jobs_directory)
        _ordinary_path(path)
        return path

    @staticmethod
    def _read_journal(directory: Path, run_id: str) -> dict:
        record = directory / "state.json"
        _ordinary_path(record)
        try:
            if record.stat().st_size > 4096:
                raise ValueError("oversized journal")
            value = json.loads(record.read_text(encoding="utf-8"))
            if not isinstance(value, dict) or value.get("run_id") != run_id:
                raise ValueError("wrong journal owner")
            return value
        except (OSError, ValueError, TypeError) as exc:
            raise SandboxError("sandbox_cleanup_failed", "Invalid sandbox cleanup journal.") from exc

    @staticmethod
    def _remove_payload_entry(path: Path) -> None:
        """Delete link objects themselves; never traverse a junction or symlink.

        Called only after the VM has stopped and its unmapped parent task
        directory has passed strict root checks. Host programs with the same
        permissions are outside the guest threat model.
        """
        try:
            info = path.lstat()
        except FileNotFoundError:
            return
        if stat.S_ISLNK(info.st_mode):
            path.unlink()
        elif getattr(info, "st_file_attributes", 0) & _REPARSE_POINT:
            if stat.S_ISDIR(info.st_mode):
                path.rmdir()  # Removes the junction, not the destination tree.
            else:
                path.unlink()
        elif stat.S_ISDIR(info.st_mode):
            for child in path.iterdir():
                SandboxRunner._remove_payload_entry(child)
            path.rmdir()
        else:
            path.unlink()  # Includes hard links: remove this name only.

    def _discard_payload(self, directory: Path, run_id: str, *, state: str) -> None:
        with _CLEANUP_GUARD:
            directory = self._task_directory(run_id, directory)
            record = self._read_journal(directory, run_id)
            with _ACTIVE_GUARD:
                active = run_id in _ACTIVE_RUNS
            if active or record.get("state") not in _STOPPED_STATES | {"prepared"}:
                raise SandboxError("sandbox_cleanup_failed", "Sandbox stop is not confirmed; payload remains quarantined.")
            try:
                for name in ("input", "output"):
                    self._remove_payload_entry(directory / name)
                self._journal(directory, run_id, state)
                self._prune_journals()
            except OSError as exc:
                raise SandboxError("sandbox_cleanup_failed", "Could not remove stopped sandbox payload.") from exc

    def _prune_journals(self) -> None:
        """Bound discarded host journals; never prune pending results/quarantine."""
        completed = []
        for directory in self.jobs_directory.iterdir():
            if not _UUID.fullmatch(directory.name) or not directory.is_dir():
                continue
            _ordinary_path(directory)
            record = directory / "state.json"
            if not record.exists():
                continue
            state = self._read_journal(directory, directory.name).get("state")
            if state in _DISCARDED_STATES and not (directory / "input").exists() and not (directory / "output").exists():
                completed.append((record.stat().st_mtime_ns, directory))
        for _, directory in sorted(completed)[:-_MAX_JOURNALS]:
            # Retention removes only the known host journal, not arbitrary data.
            if set(path.name for path in directory.iterdir()) <= {"state.json", "state.tmp"}:
                (directory / "state.tmp").unlink(missing_ok=True)
                (directory / "state.json").unlink()
                directory.rmdir()

    def discard_outputs(self, result: SandboxResult) -> None:
        """Explicitly release a stopped task's snapshots and logs after import."""
        directory = self._task_directory(result.run_id, result.run_directory)
        self._discard_payload(directory, result.run_id, state="discarded")

    def run(self, argv: Sequence[str], *, office_dir: str,
            timeout_seconds: float = 60, cancel_event: threading.Event | None = None,
            skill_source: str | None = None, skill_mount: str | None = None) -> SandboxResult:
        run_id = str(uuid.uuid4())
        directory = self.jobs_directory / run_id
        try:
            return self._run(argv, office_dir=office_dir, timeout_seconds=timeout_seconds,
                             cancel_event=cancel_event, skill_source=skill_source,
                             skill_mount=skill_mount, run_id=run_id)
        except BaseException:
            # A prepared task never entered a guest; a stopped task no longer
            # has writable mappings. Other states retain recovery/quarantine.
            if directory.exists():
                _ordinary_path(directory)
                record = directory / "state.json"
                if not record.exists():
                    self._journal(directory, run_id, "prepared")
                state = self._read_journal(directory, run_id).get("state")
                if state == "prepared" or state in _STOPPED_STATES:
                    self._discard_payload(directory, run_id, state="failed_discarded")
            raise

    def _run(self, argv: Sequence[str], *, office_dir: str, timeout_seconds: float,
             cancel_event: threading.Event | None, skill_source: str | None,
             skill_mount: str | None, run_id: str) -> SandboxResult:
        if (not argv or isinstance(argv, (str, bytes))
                or any(not isinstance(arg, str) or "\x00" in arg for arg in argv)):
            raise SandboxError("sandbox_violation", "Expected a nonempty string argv.")
        if (not isinstance(timeout_seconds, (int, float)) or isinstance(timeout_seconds, bool)
                or not math.isfinite(timeout_seconds) or timeout_seconds <= 0 or timeout_seconds > 3600):
            raise SandboxError("sandbox_violation", "Timeout must be within 0..3600 seconds.")
        self.check_available(argv[0])
        office = Path(office_dir).absolute()
        _ordinary_path(office)
        if not office.is_dir():
            raise SandboxError("sandbox_violation", "Session office is not a directory.")
        assert self._runtime is not None
        if (office == self._runtime or office in self._runtime.parents
                or self._runtime in office.parents or office == self.jobs_directory
                or office in self.jobs_directory.parents or self.jobs_directory in office.parents):
            raise SandboxError("sandbox_violation", "Runtime/jobs and Session office must be disjoint.")
        _ordinary_path(self.jobs_directory, allow_missing=True)
        self.jobs_directory.mkdir(parents=True, exist_ok=True)
        self._recover()
        if cancel_event is not None and cancel_event.is_set():
            raise SandboxError("sandbox_cancelled", "Sandbox task was cancelled before launch.")
        # The legacy Session owns the old office but not its shared Skill
        # registry. Snapshot only the selected package below, via the loader.
        from .config import SKILLS_DIR
        shared = Path(SKILLS_DIR).absolute()
        excluded = frozenset({shared.relative_to(office).as_posix()}) if shared.is_relative_to(office) else frozenset()
        hashes = _tree(office, self.limits, excluded=excluded)
        if any(Path(relative).parts[0].casefold().startswith("__fluxagent_") for relative in hashes):
            raise SandboxError("sandbox_violation", "Reserved task control filename in Session office.")
        directory = self.jobs_directory / run_id
        inputs, output = directory / "input", directory / "output"
        inputs.mkdir(parents=True)
        (output / "work").mkdir(parents=True)
        self._journal(directory, run_id, "prepared")
        for relative, expected in hashes.items():
            source = office / relative
            _ordinary_path(source)
            destination = inputs / relative
            destination.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(source, destination)
            if hashlib.sha256(destination.read_bytes()).hexdigest() != expected:
                raise SandboxError("sandbox_violation", "Input changed during snapshot; execution refused.")
        if skill_source is not None:
            package = Path(skill_source).absolute()
            mount = PureWindowsPath(skill_mount or f"skills/{package.name}")
            if mount.is_absolute() or mount.drive or len(mount.parts) != 2 or mount.parts[0] != "skills" or mount.parts[1] in {".", ".."} or ":" in str(mount):
                raise SandboxError("sandbox_violation", "Invalid trusted Skill mount.")
            destination = inputs.joinpath(*mount.parts)
            if destination.exists():
                raise SandboxError("sandbox_violation", "Skill package collides with a Session path.")
            for relative, digest in _tree(package, self.limits).items():
                target = destination / relative
                target.parent.mkdir(parents=True, exist_ok=True)
                original = package / relative
                _ordinary_path(original)
                shutil.copyfile(original, target)
                if hashlib.sha256(target.read_bytes()).hexdigest() != digest:
                    raise SandboxError("sandbox_violation", "Skill changed during snapshot.")
                hashes[(Path(*mount.parts) / relative).as_posix()] = digest
            _tree(inputs, self.limits)  # Combined Session + Skill quotas.
        elif skill_mount is not None:
            raise SandboxError("sandbox_violation", "Skill mount requires a trusted source.")
        guest_exe = str(PureWindowsPath(_RUNTIME) / self._executables[_command_key(argv[0])])
        request = {"executable": guest_exe, "arguments": list(argv[1:])}
        (inputs / "__fluxagent_request.json").write_text(json.dumps(request), encoding="utf-8")
        # This control script and request are read-only to the guest. The process
        # exit status comes from wsb exec, never from a guest-writable marker file.
        script = r'''$ErrorActionPreference = 'Stop'
$request = Get-Content -Raw -LiteralPath 'C:\FluxAgent\Input\__fluxagent_request.json' | ConvertFrom-Json
Get-ChildItem -Force -LiteralPath 'C:\FluxAgent\Input' | Where-Object { $_.Name -notlike '__fluxagent_*' } | Copy-Item -Destination 'C:\FluxAgent\Output\work' -Recurse -Force
$env:PATH = 'C:\FluxAgent\Runtime;C:\Windows\System32;C:\Windows'
$env:PYTHONNOUSERSITE = '1'
$env:PYTHONDONTWRITEBYTECODE = '1'
Set-Location -LiteralPath 'C:\FluxAgent\Output\work'
$taskArgs = @($request.arguments)
$ErrorActionPreference = 'Continue'
& $request.executable @taskArgs 1>'C:\FluxAgent\Output\stdout.txt' 2>'C:\FluxAgent\Output\stderr.txt'
if ($null -eq $LASTEXITCODE) { exit 1 }
exit $LASTEXITCODE
'''
        (inputs / "__fluxagent_run.ps1").write_text(script, encoding="utf-8")
        with _ACTIVE_GUARD:
            self._journal(directory, run_id, "starting")
            _ACTIVE_RUNS.add(run_id)
        stopped = False
        try:
            _, rc = self._control(["start", "--id", run_id, "--config", self._configuration(inputs, output)],
                                  timeout=min(timeout_seconds, 60), cancel_event=cancel_event)
            if rc:
                raise SandboxError("sandbox_start_failed", "Windows Sandbox did not start.")
            self._journal(directory, run_id, "running")
            command = (r'C:\Windows\System32\WindowsPowerShell\v1.0\powershell.exe '
                       r'-NoProfile -NonInteractive -ExecutionPolicy Bypass -File C:\FluxAgent\Input\__fluxagent_run.ps1')
            _, exit_code = self._control(["exec", "--id", run_id, "-c", command, "-r", "System", "-d", _WORK],
                                         timeout=timeout_seconds, cancel_event=cancel_event, output_directory=output)
        finally:
            try:
                _, stop_rc = self._control(["stop", "--id", run_id], timeout=20)
                stopped = stop_rc == 0
            except (OSError, subprocess.SubprocessError, SandboxError) as exc:
                raise SandboxError("sandbox_cleanup_failed", "Sandbox stop failed; output is quarantined.") from exc
            finally:
                self._journal(directory, run_id, "stopped" if stopped else "stop_failed")
                with _ACTIVE_GUARD:
                    _ACTIVE_RUNS.discard(run_id)
            if not stopped:
                raise SandboxError("sandbox_cleanup_failed", "Could not confirm sandbox stop; output is quarantined.")
        files = _tree(output / "work", self.limits)
        logs = []
        for name in ("stdout.txt", "stderr.txt"):
            path = output / name
            _ordinary_path(path)
            info = path.lstat()
            if not stat.S_ISREG(info.st_mode) or info.st_nlink > 1 or info.st_size > self.limits.max_output_bytes:
                raise SandboxError("sandbox_output_rejected", "Unsafe or oversized process output.")
            data = path.read_bytes()
            logs.append(data.decode("utf-16" if data.startswith((b"\xff\xfe", b"\xfe\xff")) else "utf-8", errors="replace"))
        if sum(len(text.encode("utf-8")) for text in logs) > self.limits.max_output_bytes:
            raise SandboxError("sandbox_output_rejected", "Combined process output quota exceeded.")
        self._journal(directory, run_id, "completed")
        return SandboxResult(run_id, exit_code, *logs, str(directory), str(office), hashes, tuple(files))

    def import_outputs(self, result: SandboxResult, *, office_dir: str) -> tuple[str, ...]:
        """Import validated changed files; do not propagate guest file deletions.

        The caller must hold its Session workspace lock for snapshot/run/import.
        A concurrent host edit causes rejection rather than an overwrite.
        """
        office = Path(office_dir).absolute()
        if str(office) != result.office_directory or result.state != "completed":
            raise SandboxError("sandbox_violation", "Sandbox output belongs to another Session or task state.")
        directory = Path(result.run_directory)
        if directory != self.jobs_directory / result.run_id or not _UUID.fullmatch(result.run_id):
            raise SandboxError("sandbox_violation", "Unexpected sandbox output directory.")
        source = directory / "output" / "work"
        hashes = _tree(source, self.limits)
        changed = [relative for relative, digest in hashes.items() if result.input_hashes.get(relative) != digest]
        for relative in changed:
            target = office / relative
            _ordinary_path(target, allow_missing=True)
            from .config import SKILLS_DIR
            if target.is_relative_to(Path(SKILLS_DIR).absolute()):
                raise SandboxError("sandbox_output_rejected", "Task output cannot modify the shared Skill registry.")
            for parent in target.parents:
                if parent == office:
                    break
                if parent.exists() and not parent.is_dir():
                    raise SandboxError("sandbox_output_conflict", "Output parent collides with a Session file.")
            if target.exists() and not target.is_file():
                raise SandboxError("sandbox_output_conflict", "Output collides with a Session directory.")
            previous = result.input_hashes.get(relative)
            current = hashlib.sha256(target.read_bytes()).hexdigest() if target.is_file() else None
            if previous != current:
                raise SandboxError("sandbox_output_conflict", "Session files changed while task was running.")
        for relative in changed:
            target = office / relative
            target.parent.mkdir(parents=True, exist_ok=True)
            _ordinary_path(target, allow_missing=True)
            with tempfile.NamedTemporaryFile(dir=target.parent, delete=False) as handle:
                temporary = Path(handle.name)
                handle.write((source / relative).read_bytes())
            try:
                os.replace(temporary, target)
            finally:
                temporary.unlink(missing_ok=True)
        self._journal(directory, result.run_id, "imported")
        return tuple(changed)

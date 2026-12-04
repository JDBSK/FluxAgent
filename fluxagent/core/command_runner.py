"""Local process execution for approved, trusted programs.

The working directory, cancellation and output limits are application controls.
They do not restrict a program's host filesystem or network access.
"""

from __future__ import annotations

import os
import signal
import subprocess
import threading
import time
from typing import BinaryIO, Sequence


class CommandExecutionError(RuntimeError):
    def __init__(self, code: str, message: str):
        super().__init__(message)
        self.code = code


def _terminate_process_tree(process: subprocess.Popen) -> None:
    """Make a bounded, best-effort attempt to stop the process and its children."""
    try:
        if os.name == "nt":
            if process.poll() is None:
                subprocess.run(
                    [os.path.join(os.environ.get("SystemRoot", r"C:\Windows"),
                                  "System32", "taskkill.exe"),
                     "/PID", str(process.pid), "/T", "/F"],
                    shell=False, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                    timeout=5, check=False,
                )
        else:
            os.killpg(process.pid, signal.SIGKILL)
    except (OSError, subprocess.SubprocessError):
        pass
    if process.poll() is None:
        process.kill()
    try:
        process.wait(timeout=2)
    except subprocess.TimeoutExpired as exc:
        raise CommandExecutionError(
            "command_cleanup_failed", "Could not confirm process termination."
        ) from exc


def _read_limited(stream: BinaryIO, chunks: list[bytes], overflow: threading.Event,
                  total: list[int], lock: threading.Lock, limit: int) -> None:
    try:
        while not overflow.is_set():
            chunk = stream.read(4096)
            if not chunk:
                break
            with lock:
                remaining = max(0, limit - total[0])
                accepted = chunk[:remaining]
                chunks.append(accepted)
                total[0] += len(accepted)
                if len(chunk) > remaining:
                    overflow.set()
                    break
    finally:
        stream.close()


def run_command(args: Sequence[str], *, cwd: str, timeout: float,
                max_output_bytes: int, cancel_event: threading.Event | None = None
                ) -> tuple[int, str, str]:
    """Run argv without a shell; bound combined stdout/stderr in memory."""
    if cancel_event is not None and cancel_event.is_set():
        raise CommandExecutionError(
            "command_cancelled", "Command was cancelled before launch."
        )
    kwargs = {
        "cwd": cwd, "stdin": subprocess.DEVNULL,
        "stdout": subprocess.PIPE, "stderr": subprocess.PIPE, "shell": False,
    }
    if os.name == "nt":
        kwargs["creationflags"] = getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0)
    else:
        kwargs["start_new_session"] = True
    process = subprocess.Popen(list(args), **kwargs)
    stdout_parts: list[bytes] = []
    stderr_parts: list[bytes] = []
    overflow, lock, total = threading.Event(), threading.Lock(), [0]
    readers = [
        threading.Thread(target=_read_limited,
                         args=(stream, chunks, overflow, total, lock, max_output_bytes),
                         daemon=True)
        for stream, chunks in ((process.stdout, stdout_parts), (process.stderr, stderr_parts))
    ]
    deadline = time.monotonic() + timeout
    try:
        for reader in readers:
            reader.start()
        while True:
            if cancel_event is not None and cancel_event.is_set():
                raise CommandExecutionError(
                    "command_cancelled", "Command was cancelled."
                )
            if overflow.is_set():
                raise OverflowError(f"Command output exceeds {max_output_bytes} bytes.")
            if process.poll() is not None and not any(reader.is_alive() for reader in readers):
                break
            if time.monotonic() >= deadline:
                raise subprocess.TimeoutExpired(list(args), timeout)
            time.sleep(0.02)
        return (int(process.returncode),
                b"".join(stdout_parts).decode("utf-8", errors="replace"),
                b"".join(stderr_parts).decode("utf-8", errors="replace"))
    finally:
        if process.poll() is None or any(reader.is_alive() for reader in readers):
            _terminate_process_tree(process)
        for reader in readers:
            if reader.ident is not None:
                reader.join(timeout=1)

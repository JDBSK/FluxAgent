"""Resolve a tool's file workspace from its trusted execution configuration.

The model must never supply these values as tool arguments.  ``thread_id`` is
the normal owner; a caller running a child graph can pin ``workspace_session_id``
to its parent while retaining a separate checkpoint thread.  Resolution does
not create directories and never changes process-wide configuration or cwd.
"""

from __future__ import annotations

import hashlib
import os
import re
import stat
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

from langchain_core.runnables import RunnableConfig

from . import config as app_config


LEGACY_SESSION_ID = "local_geek_master"
WORKSPACE_SESSION_KEY = "workspace_session_id"
_SIMPLE_ID = re.compile(r"[a-z0-9][a-z0-9_-]{0,127}\Z", re.ASCII)
_WINDOWS_RESERVED = frozenset(
    {"con", "prn", "aux", "nul"}
    | {f"com{i}" for i in range(10)}
    | {f"lpt{i}" for i in range(10)}
)


class WorkspaceError(PermissionError):
    """No valid, trusted Session workspace can be selected."""


def _validate_session_id(session_id: Any) -> str:
    if not isinstance(session_id, str) or not session_id:
        raise WorkspaceError("工具执行缺少可信的 Session ID。")
    if (
        len(session_id) > 256
        or session_id != session_id.strip()
        or any(ord(char) < 32 or ord(char) == 127 for char in session_id)
    ):
        raise WorkspaceError("可信 Session ID 格式无效。")
    return session_id


def session_directory_name(session_id: str) -> str:
    """Keep ordinary IDs readable without Windows case/device collisions.

    Noncanonical IDs use a disjoint, hashed namespace.  Merely removing unsafe
    characters would let different Session IDs resolve to the same directory.
    """
    session_id = _validate_session_id(session_id)
    if _SIMPLE_ID.fullmatch(session_id) and session_id not in _WINDOWS_RESERVED:
        return session_id
    return "__sid_" + hashlib.sha256(session_id.encode("utf-8")).hexdigest()


def session_id_from_config(config: RunnableConfig | None) -> str:
    """Read ownership only from a program-supplied RunnableConfig.

    An explicitly present but invalid owner is rejected rather than falling
    back to the checkpoint thread, which could select a different workspace.
    """
    if not isinstance(config, Mapping):
        raise WorkspaceError("工具执行缺少可信运行配置。")
    configurable = config.get("configurable")
    if not isinstance(configurable, Mapping):
        raise WorkspaceError("工具执行缺少可信运行配置。")
    owner = (
        configurable[WORKSPACE_SESSION_KEY]
        if WORKSPACE_SESSION_KEY in configurable
        else configurable.get("thread_id")
    )
    return _validate_session_id(owner)


def _reject_link_components(root: str, target: str) -> None:
    """Reject workspace-root substitution through links or reparse points.

    The configured workspace root itself is a trusted deployment choice; every
    existing component beneath it must be an ordinary directory.  The check
    supplements per-file validation and is repeated after directory creation.
    """
    root = os.path.abspath(root)
    target = os.path.abspath(target)
    try:
        if os.path.commonpath([root, target]) != root:
            raise WorkspaceError("Session 工位不在配置的 workspace 内。")
    except ValueError as exc:
        raise WorkspaceError("Session 工位不在配置的 workspace 内。") from exc
    relative = os.path.relpath(target, root)
    current = root
    if relative == os.curdir:
        return
    for component in relative.split(os.sep):
        current = os.path.join(current, component)
        try:
            info = os.lstat(current)
        except FileNotFoundError:
            continue
        if (
            stat.S_ISLNK(info.st_mode)
            or getattr(info, "st_file_attributes", 0)
            & getattr(stat, "FILE_ATTRIBUTE_REPARSE_POINT", 0x400)
        ):
            raise WorkspaceError("Session 工位路径包含链接或重解析点。")
        if not stat.S_ISDIR(info.st_mode):
            raise WorkspaceError("Session 工位路径包含非目录文件。")


@dataclass(frozen=True)
class SessionWorkspace:
    """Immutable ownership and absolute paths for one Session's file tools."""

    session_id: str
    office_dir: str
    workspace_dir: str

    def validate(self) -> SessionWorkspace:
        """Recheck existing directories without creating anything."""
        _reject_link_components(self.workspace_dir, self.office_dir)
        return self

    def ensure_exists(self) -> SessionWorkspace:
        """Create only this Session's office when an operation needs it."""
        self.validate()
        os.makedirs(self.office_dir, exist_ok=True)
        return self.validate()


def workspace_for_session(
    session_id: str,
    *,
    workspace_dir: str | os.PathLike[str] | None = None,
    legacy_office_dir: str | os.PathLike[str] | None = None,
) -> SessionWorkspace:
    """Resolve a trusted owner; only the legacy Session sees the old office.

    Optional roots are for trusted deployment/test code, never model arguments.
    The legacy office must still be beneath the configured workspace root.
    """
    session_id = _validate_session_id(session_id)
    root = os.path.realpath(os.path.abspath(os.fspath(
        app_config.WORKSPACE_DIR if workspace_dir is None else workspace_dir
    )))
    if session_id == LEGACY_SESSION_ID:
        legacy = legacy_office_dir
        if legacy is None:
            legacy = app_config.OFFICE_DIR if workspace_dir is None else os.path.join(root, "office")
        office = os.path.abspath(os.fspath(legacy))
    else:
        office = os.path.join(root, "sessions", session_directory_name(session_id), "office")
    return SessionWorkspace(session_id, office, root).validate()


def workspace_from_config(
    config: RunnableConfig | None,
    *,
    workspace_dir: str | os.PathLike[str] | None = None,
    legacy_office_dir: str | os.PathLike[str] | None = None,
) -> SessionWorkspace:
    """Resolve the file workspace associated with a hidden tool config."""
    return workspace_for_session(
        session_id_from_config(config),
        workspace_dir=workspace_dir,
        legacy_office_dir=legacy_office_dir,
    )


def config_for_workspace(config: RunnableConfig | None, session_id: str) -> RunnableConfig:
    """Copy a config and pin its file owner without changing checkpoint IDs."""
    session_id = _validate_session_id(session_id)
    result: RunnableConfig = dict(config or {})
    configurable = result.get("configurable") or {}
    if not isinstance(configurable, Mapping):
        raise WorkspaceError("工具执行的可信运行配置格式无效。")
    result["configurable"] = {**configurable, WORKSPACE_SESSION_KEY: session_id}
    return result

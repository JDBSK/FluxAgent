"""Session file ownership, trusted routing and local command working directories."""

import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pytest

from fluxagent.core import config as app_config
from fluxagent.core.permission_broker import PermissionBroker
from fluxagent.core.tools import sandbox_tools
from fluxagent.core.workspace import (
    LEGACY_SESSION_ID,
    WorkspaceError,
    config_for_workspace,
    session_directory_name,
    workspace_for_session,
    workspace_from_config,
)


def trusted_config(session):
    return {"configurable": {"thread_id": session}}


def error_code(result):
    return json.loads(result)["error"]["code"]


@pytest.fixture
def isolated_workspace(tmp_path, monkeypatch):
    root = tmp_path / "workspace"
    root.mkdir()
    monkeypatch.setattr(app_config, "WORKSPACE_DIR", str(root))
    monkeypatch.setattr(app_config, "OFFICE_DIR", str(root / "office"))
    return root


def test_two_sessions_concurrently_reuse_filename_without_sharing_content(isolated_workspace):
    def work(session):
        config = trusted_config(session)
        for index in range(20):
            value = f"{session}:{index}"
            result = sandbox_tools.write_office_file.invoke(
                {"filepath": "result.txt", "content": value}, config=config,
            )
            assert "成功" in result
            assert sandbox_tools.read_office_file.invoke(
                {"filepath": "result.txt"}, config=config,
            ) == value
        return Path(workspace_from_config(config).office_dir)

    with ThreadPoolExecutor(max_workers=2) as workers:
        offices = list(workers.map(work, ("session_a", "session_b")))

    assert offices[0] != offices[1]
    assert (offices[0] / "result.txt").read_text(encoding="utf-8") == "session_a:19"
    assert (offices[1] / "result.txt").read_text(encoding="utf-8") == "session_b:19"


def test_missing_trusted_config_cannot_write_or_select_owner(isolated_workspace):
    before = set(isolated_workspace.rglob("*"))
    result = sandbox_tools.write_office_file.invoke({
        "filepath": "x.txt", "content": "x",
        "config": trusted_config("invented_by_model"),
    })
    assert error_code(result) == "workspace_missing"
    assert set(isolated_workspace.rglob("*")) == before


@pytest.mark.parametrize("command", ("mkdir docs", "md docs"))
def test_first_builtin_command_creates_session_office_only_after_preflight(isolated_workspace, command):
    config = trusted_config("fresh_session")
    office = Path(workspace_from_config(config).office_dir)
    assert not office.exists()

    assert sandbox_tools.preflight_tool_call(
        "execute_office_shell", {"command": command}, config=config,
    ) is None
    assert not office.exists()

    result = sandbox_tools.execute_office_shell.invoke({"command": command}, config=config)
    assert "退出码 (Exit Code): 0" in result, result
    assert (office / "docs").is_dir()
    assert not (isolated_workspace / "office").exists()


def test_rejected_first_builtin_command_does_not_create_session_office(isolated_workspace):
    config = trusted_config("fresh_session")
    office = Path(workspace_from_config(config).office_dir)
    result = sandbox_tools.execute_office_shell.invoke(
        {"command": "mkdir ../outside"}, config=config,
    )
    assert error_code(result) == "sandbox_violation"
    assert not office.exists()


@pytest.mark.parametrize("field", ("session_id", "workspace_session_id", "office_dir", "config"))
def test_model_cannot_add_owner_arguments(isolated_workspace, field):
    result = sandbox_tools.preflight_tool_call(
        "write_office_file", {"filepath": "x.txt", "content": "x", field: "session_b"},
        config=trusted_config("session_a"),
    )
    assert error_code(result) == "invalid_arguments"
    assert not list(isolated_workspace.rglob("x.txt"))


def test_hidden_config_not_advertised_in_tool_schemas(isolated_workspace):
    for tool in (
        sandbox_tools.list_office_files, sandbox_tools.read_office_file,
        sandbox_tools.write_office_file, sandbox_tools.execute_office_shell,
    ):
        assert "config" not in tool.args
        assert "session_id" not in tool.args
        assert "workspace_session_id" not in tool.args


def test_legacy_files_are_kept_only_for_legacy_session(isolated_workspace):
    old_office = isolated_workspace / "office"
    old_office.mkdir()
    (old_office / "previous.txt").write_text("old session content", encoding="utf-8")

    assert sandbox_tools.read_office_file.invoke(
        {"filepath": "previous.txt"}, config=trusted_config(LEGACY_SESSION_ID),
    ) == "old session content"
    assert error_code(sandbox_tools.read_office_file.invoke(
        {"filepath": "previous.txt"}, config=trusted_config("new_session"),
    )) == "not_found"
    assert (old_office / "previous.txt").read_text(encoding="utf-8") == "old session content"


def test_child_checkpoint_keeps_parent_workspace(isolated_workspace):
    original = trusted_config("subagent_checkpoint")
    pinned = config_for_workspace(original, "parent_session")
    assert pinned["configurable"]["thread_id"] == "subagent_checkpoint"
    assert "workspace_session_id" not in original["configurable"]
    assert "成功" in sandbox_tools.write_office_file.invoke(
        {"filepath": "child.txt", "content": "belongs to parent"}, config=pinned,
    )
    assert sandbox_tools.read_office_file.invoke(
        {"filepath": "child.txt"}, config=trusted_config("parent_session"),
    ) == "belongs to parent"
    assert error_code(sandbox_tools.read_office_file.invoke(
        {"filepath": "child.txt"}, config=original,
    )) == "not_found"


def test_invalid_explicit_owner_never_falls_back_to_checkpoint(isolated_workspace):
    with pytest.raises(WorkspaceError):
        workspace_from_config({"configurable": {
            "thread_id": "valid_checkpoint", "workspace_session_id": "",
        }})


def test_session_directory_mapping_avoids_windows_case_and_sanitizing_collisions(isolated_workspace):
    ids = ("alpha", "Alpha", "ab", "a/b", "a\\b", "con", "CON", "../alpha")
    names = [session_directory_name(session) for session in ids]
    assert len({name.casefold() for name in names}) == len(ids)
    root = isolated_workspace.resolve()
    for session in ids:
        office = Path(workspace_for_session(session).office_dir)
        assert office.is_relative_to(root)


@pytest.mark.parametrize("relative", ("../outside.txt", "../../session_b/office/secret.txt"))
def test_session_cannot_escape_own_office(isolated_workspace, relative):
    result = sandbox_tools.write_office_file.invoke(
        {"filepath": relative, "content": "forbidden"}, config=trusted_config("session_a"),
    )
    assert error_code(result) == "sandbox_violation"
    assert not list(isolated_workspace.rglob("*.txt"))


def test_session_symlink_cannot_expose_other_session(isolated_workspace):
    own = Path(workspace_for_session("session_a").ensure_exists().office_dir)
    other = Path(workspace_for_session("session_b").ensure_exists().office_dir)
    (other / "secret.txt").write_text("secret", encoding="utf-8")
    try:
        (own / "link").symlink_to(other, target_is_directory=True)
    except OSError:
        pytest.skip("Windows symlink privilege is unavailable")
    result = sandbox_tools.read_office_file.invoke(
        {"filepath": "link/secret.txt"}, config=trusted_config("session_a"),
    )
    assert error_code(result) == "sandbox_violation"


def test_approval_versions_follow_owner_even_when_filenames_match(isolated_workspace, tmp_path):
    for session in ("session_a", "session_b"):
        sandbox_tools.write_office_file.invoke(
            {"filepath": "same.txt", "content": session}, config=trusted_config(session),
        )
    with PermissionBroker(tmp_path / "approval.sqlite3") as broker:
        action = broker.register(
            thread_id="session_a", tool_call_id="write_1", tool_name="write_office_file",
            args={"filepath": "same.txt", "content": "approved"}, actor="main_agent",
        )
        expected_path = Path(workspace_for_session("session_a").office_dir) / "same.txt"
        assert action.resource_version["path"] == str(expected_path.resolve())
        assert broker.resource_is_current(action)
        sandbox_tools.write_office_file.invoke(
            {"filepath": "same.txt", "content": "other changes do not revoke approval"},
            config=trusted_config("session_b"),
        )
        assert broker.resource_is_current(action)
        sandbox_tools.write_office_file.invoke(
            {"filepath": "same.txt", "content": "owner changed after approval"},
            config=trusted_config("session_a"),
        )
        assert not broker.resource_is_current(action)


def test_parallel_commands_write_to_their_own_session_directory(isolated_workspace):
    def execute(session):
        office = Path(workspace_for_session(session).ensure_exists().office_dir)
        (office / "script.py").write_text(
            f"from pathlib import Path\nPath('result.txt').write_text({session!r})\n",
            encoding="utf-8",
        )
        result = sandbox_tools.execute_office_shell.invoke(
            {"command": "python script.py"}, config=trusted_config(session),
        )
        assert "Exit Code): 0" in result, result
        return (office / "result.txt").read_text(encoding="utf-8")

    with ThreadPoolExecutor(max_workers=2) as workers:
        results = list(workers.map(execute, ("session_a", "session_b")))
    assert results == ["session_a", "session_b"]

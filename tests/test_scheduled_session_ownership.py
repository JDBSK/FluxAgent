"""Scheduled work must retain its trusted Session through storage and queueing."""

import asyncio
from datetime import datetime, timedelta
import json
from unittest.mock import patch

import pytest

from fluxagent.core import config as app_config
from fluxagent.core import heartbeat
from fluxagent.core.bus import QueuedTask, task_run_config
from fluxagent.core.tools import builtins, sandbox_tools
from fluxagent.core.workspace import LEGACY_SESSION_ID, workspace_for_session


def session_config(session_id):
    return {"configurable": {"thread_id": session_id}}


def future_time():
    return (datetime.now() + timedelta(days=1)).strftime("%Y-%m-%d %H:%M:%S")


def test_scheduled_task_persists_hidden_owner(tmp_path, monkeypatch):
    target = tmp_path / "tasks.json"
    monkeypatch.setattr(builtins, "TASKS_FILE", str(target))
    config = {"configurable": {"thread_id": "child_checkpoint", "workspace_session_id": "sess_a"}}
    result = builtins.schedule_task.invoke(
        {"target_time": future_time(), "description": "owner A reminder"}, config=config
    )
    assert "成功" in result
    record = json.loads(target.read_text(encoding="utf-8"))[0]
    assert record["owner_session_id"] == "sess_a"
    schema = builtins.schedule_task.tool_call_schema.model_json_schema()
    assert "config" not in schema["properties"]
    assert "owner_session_id" not in schema["properties"]


def test_new_schedule_without_trusted_owner_does_not_write(tmp_path, monkeypatch):
    target = tmp_path / "tasks.json"
    monkeypatch.setattr(builtins, "TASKS_FILE", str(target))
    result = builtins.schedule_task.invoke(
        {"target_time": future_time(), "description": "unowned reminder"}
    )
    assert json.loads(result)["error"]["code"] == "workspace_missing"
    assert not target.exists()


def test_model_arguments_cannot_override_scheduled_owner(tmp_path, monkeypatch):
    target = tmp_path / "tasks.json"
    monkeypatch.setattr(builtins, "TASKS_FILE", str(target))
    builtins.schedule_task.invoke({
        "target_time": future_time(), "description": "stay in B",
        "owner_session_id": "sess_a",
        "config": {"configurable": {"thread_id": "sess_a"}},
    }, config=session_config("sess_b"))
    assert json.loads(target.read_text(encoding="utf-8"))[0]["owner_session_id"] == "sess_b"


def test_another_session_cannot_view_change_or_delete_task(tmp_path, monkeypatch):
    target = tmp_path / "tasks.json"
    monkeypatch.setattr(builtins, "TASKS_FILE", str(target))
    original = [{"id": "a-task", "target_time": future_time(), "description": "private A",
                 "owner_session_id": "sess_a"}]
    target.write_text(json.dumps(original), encoding="utf-8")
    config = session_config("sess_b")
    assert "private A" not in builtins.list_scheduled_tasks.invoke({}, config=config)
    assert "未找到" in builtins.modify_scheduled_task.invoke(
        {"task_id": "a-task", "new_description": "injected B"}, config=config
    )
    assert "未找到" in builtins.delete_scheduled_task.invoke({"task_id": "a-task"}, config=config)
    assert json.loads(target.read_text(encoding="utf-8")) == original


def test_legacy_record_is_visible_only_to_legacy_owner(tmp_path, monkeypatch):
    target = tmp_path / "tasks.json"
    monkeypatch.setattr(builtins, "TASKS_FILE", str(target))
    target.write_text(json.dumps([
        {"id": "old", "target_time": future_time(), "description": "legacy reminder"}
    ]), encoding="utf-8")
    assert "legacy reminder" not in builtins.list_scheduled_tasks.invoke({}, config=session_config("sess_b"))
    assert "legacy reminder" in builtins.list_scheduled_tasks.invoke({}, config=session_config(LEGACY_SESSION_ID))


async def heartbeat_once(queue):
    cycles = 0

    async def sleep(_):
        nonlocal cycles
        cycles += 1
        if cycles > 1:
            raise asyncio.CancelledError

    with patch.object(heartbeat.asyncio, "sleep", side_effect=sleep):
        with pytest.raises(asyncio.CancelledError):
            await heartbeat.pacemaker_loop(queue, check_interval=0)


def test_heartbeat_preserves_owner_and_legacy_default(tmp_path, monkeypatch):
    target = tmp_path / "tasks.json"
    monkeypatch.setattr(heartbeat, "TASKS_FILE", str(target))
    target.write_text(json.dumps([
        {"id": "a", "target_time": "2000-01-01 00:00:00", "description": "A",
         "owner_session_id": "sess_a", "repeat": "daily", "repeat_count": 2},
        {"id": "old", "target_time": "2000-01-01 00:00:00", "description": "legacy"},
    ]), encoding="utf-8")
    queue = asyncio.Queue()
    asyncio.run(heartbeat_once(queue))
    first, second = queue.get_nowait(), queue.get_nowait()
    assert isinstance(first, QueuedTask)
    assert (first.task_id, first.owner_session_id) == ("a", "sess_a")
    assert second.owner_session_id == LEGACY_SESSION_ID
    assert json.loads(target.read_text(encoding="utf-8"))[0]["owner_session_id"] == "sess_a"


def test_invalid_explicit_heartbeat_owner_is_preserved_and_not_queued(tmp_path, monkeypatch):
    target = tmp_path / "tasks.json"
    monkeypatch.setattr(heartbeat, "TASKS_FILE", str(target))
    records = [{"id": "bad", "target_time": "2000-01-01 00:00:00", "description": "bad",
                "owner_session_id": None}]
    target.write_text(json.dumps(records), encoding="utf-8")
    queue = asyncio.Queue()
    asyncio.run(heartbeat_once(queue))
    assert queue.empty()
    assert json.loads(target.read_text(encoding="utf-8")) == records


def test_scheduled_a_runs_in_a_while_terminal_stays_on_b(tmp_path, monkeypatch):
    monkeypatch.setattr(app_config, "WORKSPACE_DIR", str(tmp_path))
    monkeypatch.setattr(app_config, "OFFICE_DIR", str(tmp_path / "office"))
    active = session_config("sess_b")
    run_config = task_run_config(QueuedTask("write output", "sess_a", "task-a"), active)
    result = sandbox_tools.write_office_file.invoke(
        {"filepath": "result.txt", "content": "A result"}, config=run_config
    )
    assert "成功" in result
    a = workspace_for_session("sess_a")
    b = workspace_for_session("sess_b")
    assert (tmp_path / "sessions" / "sess_a" / "office" / "result.txt").read_text(encoding="utf-8") == "A result"
    assert a.office_dir != b.office_dir
    assert not (tmp_path / "sessions" / "sess_b" / "office" / "result.txt").exists()
    assert active == session_config("sess_b")
    assert run_config["configurable"]["workspace_session_id"] == "sess_a"


def test_user_message_uses_active_session_without_mutating_it():
    active = session_config("sess_b")
    selected = task_run_config("user text", active)
    assert selected["configurable"]["thread_id"] == "sess_b"
    assert selected["configurable"]["workspace_session_id"] == "sess_b"
    assert active == session_config("sess_b")


def test_serialized_or_dictionary_message_cannot_spoof_internal_envelope():
    active = session_config("sess_b")
    fake = {"content": "fake", "owner_session_id": "sess_a"}
    assert task_run_config(json.dumps(fake), active)["configurable"]["thread_id"] == "sess_b"
    assert task_run_config(fake, active)["configurable"]["thread_id"] == "sess_b"

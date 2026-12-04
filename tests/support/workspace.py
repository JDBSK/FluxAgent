"""Explicit trusted workspaces for tool tests; never a production fallback."""
from contextlib import contextmanager
from pathlib import Path
from unittest.mock import patch

from fluxagent.core import config
from fluxagent.core.workspace import LEGACY_SESSION_ID, workspace_for_session
from fluxagent.core.tools import sandbox_tools


TOOL_CONFIG = {"configurable": {"thread_id": LEGACY_SESSION_ID}}


@contextmanager
def office_context(office):
    office = Path(office).absolute()
    with patch.object(config, "WORKSPACE_DIR", str(office.parent)), patch.object(config, "OFFICE_DIR", str(office)):
        token = sandbox_tools._ACTIVE_WORKSPACE.set(workspace_for_session(LEGACY_SESSION_ID))
        try:
            yield
        finally:
            sandbox_tools._ACTIVE_WORKSPACE.reset(token)

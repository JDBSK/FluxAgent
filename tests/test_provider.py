"""Model request defaults must preserve explicit per-client overrides."""
import sys
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

from fluxagent.core import provider


@pytest.mark.parametrize(
    "provider_name,module_name,class_name,timeout_name,timeout_alias",
    [
        ("openai", "langchain_openai", "ChatOpenAI", "request_timeout", "timeout"),
        ("anthropic", "langchain_anthropic", "ChatAnthropic", "timeout", "default_request_timeout"),
    ],
)
@pytest.mark.parametrize("mode", ["defaults", "overrides", "alias"])
def test_request_defaults_preserve_client_overrides(
    monkeypatch, provider_name, module_name, class_name, timeout_name, timeout_alias, mode
):
    constructor = MagicMock()
    monkeypatch.setitem(sys.modules, module_name, SimpleNamespace(**{class_name: constructor}))
    monkeypatch.setattr(provider, "LLM_REQUEST_TIMEOUT_SECONDS", 120.0)
    monkeypatch.setattr(provider, "LLM_MAX_RETRIES", 2)
    options = {}
    expected = {timeout_name: 120.0, "max_retries": 2}
    if mode != "defaults":
        key = timeout_alias if mode == "alias" else timeout_name
        options = {key: 15.0, "max_retries": 0}
        expected = options

    result = provider.get_provider(provider_name=provider_name, api_key="test-key", **options)

    assert result is constructor.return_value
    actual = constructor.call_args.kwargs
    for key, value in expected.items():
        assert actual[key] == value
    other_timeout = timeout_name if mode == "alias" else timeout_alias
    assert other_timeout not in actual

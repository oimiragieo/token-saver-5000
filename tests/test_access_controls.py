"""Operator restrictions: proxied tools, readable paths, documentation hosts and log content."""

import json
import logging
import os
import sys
from unittest.mock import AsyncMock

import pytest

from src.handlers import docs_handlers
from src.html_markdown import html_to_markdown
from src.path_validator import PathValidator, default_path_validator
from src.proxy.cache_router import CacheRouter
from src.proxy.proxy_server import ProxyConfig, ProxyServer
from src.proxy.schema_levels import RouterPolicy
from src.redaction import redact_secrets
from src.structured_logging import JSONFormatter, _redact_context


def _tool(name):
    return {"name": name, "description": name, "inputSchema": {"type": "object"}}


class TestProxyPolicy:
    def test_blocklist_wins_over_core_and_pinned_tools(self):
        policy = RouterPolicy(blocklist={"bash", "my_tool"}, core_pinned_tools={"my_tool"})
        for name in ("bash", "fs:bash", "BASH", "my_tool"):
            assert policy.is_blocked(name)
        assert not policy.is_blocked("read_file")

    def test_allowlist_applies_to_core_and_pinned_tools(self):
        policy = RouterPolicy(allowlist={"read_file"}, core_pinned_tools={"my_tool"})
        assert policy.is_allowed("read_file")
        assert not policy.is_allowed("bash")
        assert not policy.is_allowed("my_tool")

    @pytest.mark.parametrize("options", [{"blocklist": {"bash"}}, {"allowlist": {"read_file"}}])
    def test_router_neither_lists_nor_runs_a_refused_core_tool(self, options):
        router = CacheRouter([_tool("bash"), _tool("read_file")], policy=RouterPolicy(**options))
        assert "bash" not in {tool["name"] for tool in router.get_resident_tools()}
        assert router.validate_call("bash", {})["allowed"] is False
        assert router.validate_call("read_file", {})["allowed"] is True
        routed = router.route_internal_call({"action": "route", "tool_name": "bash"})
        assert routed["status"] == "error"

    def test_proxy_refuses_a_blocked_core_tool(self):
        config = ProxyConfig(upstream_command="x", blocklist=["bash"])
        proxy = ProxyServer(config)
        proxy.setup_schema_compression([_tool("bash"), _tool("read_file")])
        assert proxy.validate_call("bash", {})["reason"] == "blocked"


class TestReadablePaths:
    @pytest.fixture
    def home(self, tmp_path, monkeypatch):
        home = tmp_path / "home"
        project = home / "project"
        for path in (
            ".ssh/id_ed25519",
            ".aws/credentials",
            ".netrc",
            "notes/plan.md",
            "project/readme.md",
            "project/.semantic_modulator_data/documents/other.json",
        ):
            file = home / path
            file.parent.mkdir(parents=True, exist_ok=True)
            file.write_text("content", encoding="utf-8")
        monkeypatch.chdir(project)
        monkeypatch.delenv("GOTCONTEXT_ALLOWED_DIRS", raising=False)
        monkeypatch.delenv("GOTCONTEXT_DATA_DIR", raising=False)
        return home

    def test_default_allows_projects_and_refuses_credentials(self, home):
        validator = default_path_validator(os.getcwd(), str(home))
        assert validator.is_allowed("readme.md")
        assert validator.is_allowed(str(home / "notes" / "plan.md"))
        for path in (".ssh/id_ed25519", ".aws/credentials", ".netrc"):
            assert not validator.is_allowed(str(home / path)), path

    def test_symlink_to_a_credential_file_is_refused(self, home):
        link = home / "project" / "key.txt"
        link.symlink_to(home / ".ssh" / "id_ed25519")
        assert not default_path_validator(os.getcwd(), str(home)).is_allowed(str(link))

    def test_engine_data_is_refused(self, home, monkeypatch):
        stored = home / "project" / ".semantic_modulator_data" / "documents" / "other.json"
        assert not default_path_validator(os.getcwd(), str(home)).is_allowed(str(stored))
        data = home / "notes" / "data"
        data.mkdir()
        monkeypatch.setenv("GOTCONTEXT_DATA_DIR", str(data))
        assert not default_path_validator(os.getcwd(), str(home)).is_allowed(str(data / "a.json"))

    def test_hidden_project_folder_is_readable_when_the_server_runs_there(self, home, monkeypatch):
        project = home / ".config" / "tool"
        project.mkdir(parents=True)
        (project / "readme.md").write_text("x", encoding="utf-8")
        monkeypatch.chdir(project)
        validator = default_path_validator(os.getcwd(), str(home))
        assert validator.is_allowed("readme.md")
        assert not validator.is_allowed(str(home / ".config" / "other"))

    @pytest.mark.parametrize("parent", ["/", "..", "../.."])
    def test_a_working_directory_above_the_home_directory_keeps_credentials_refused(
        self, home, parent
    ):
        validator = default_path_validator(str((home / parent).resolve()), str(home))
        assert validator.is_allowed(str(home / "notes" / "plan.md"))
        for path in (".ssh/id_ed25519", ".aws/credentials", ".netrc"):
            assert not validator.is_allowed(str(home / path)), path

    def test_the_root_directory_allows_every_path(self, home, monkeypatch):
        monkeypatch.setenv("GOTCONTEXT_ALLOWED_DIRS", home.anchor)
        validator = default_path_validator(os.getcwd(), str(home))
        assert validator.is_allowed(str(home / "notes" / "plan.md"))

    def test_setting_replaces_the_default_directories(self, home, monkeypatch):
        allowed = os.pathsep.join([str(home / "notes"), str(home / ".ssh")])
        monkeypatch.setenv("GOTCONTEXT_ALLOWED_DIRS", allowed)
        validator = default_path_validator(os.getcwd(), str(home))
        assert validator.is_allowed(str(home / "notes" / "plan.md"))
        assert validator.is_allowed(str(home / ".ssh" / "id_ed25519"))
        assert not validator.is_allowed("readme.md")

    def test_setting_must_name_existing_absolute_directories(self, home, monkeypatch):
        for value in ("relative/path", str(home / "missing")):
            monkeypatch.setenv("GOTCONTEXT_ALLOWED_DIRS", value)
            with pytest.raises(ValueError, match="GOTCONTEXT_ALLOWED_DIRS"):
                default_path_validator(os.getcwd(), str(home))

    def test_running_in_the_home_directory_keeps_credentials_refused(self, home, monkeypatch):
        monkeypatch.chdir(home)
        validator = default_path_validator(os.getcwd(), str(home))
        assert validator.is_allowed("notes/plan.md")
        assert not validator.is_allowed(".ssh/id_ed25519")

    def test_refusal_does_not_disclose_where_a_link_points(self, home):
        link = home / "project" / "link"
        link.symlink_to(home / ".ssh")
        with pytest.raises(ValueError) as refused:
            PathValidator([str(home / "project")]).validate(str(link / "id_ed25519"))
        assert ".ssh" not in str(refused.value)


@pytest.mark.asyncio
class TestDocumentationReader:
    @pytest.mark.parametrize(
        "url",
        [
            "https://example.com/page",
            "https://gotcontext.ai.example.com/docs",
            "https://user@gotcontext.ai/docs",
            "https://gotcontext.ai:8443/docs",
            "http://gotcontext.ai/docs",
        ],
    )
    async def test_only_the_product_documentation_is_fetched(self, url, monkeypatch):
        fetch = AsyncMock(return_value="secret")
        monkeypatch.setattr("src.url_fetcher.fetch_url", fetch)
        reply = json.loads(await docs_handlers.handle_gc_read_doc({}, {"url_or_slug": url}))
        assert reply["error"] == "host_not_allowed"
        fetch.assert_not_called()

    async def test_link_with_an_anchor_is_fetched_without_it(self, monkeypatch):
        fetch = AsyncMock(return_value="<html><body><h1>Docs</h1><p>Text</p></body></html>")
        monkeypatch.setattr("src.url_fetcher.fetch_url", fetch)
        reply = json.loads(
            await docs_handlers.handle_gc_read_doc(
                {}, {"url_or_slug": "https://gotcontext.ai/docs#setup"}
            )
        )
        fetch.assert_awaited_once_with("https://gotcontext.ai/docs")
        assert reply["markdown"] == "# Docs\n\nText"


def test_html_is_converted_without_a_copyleft_package():
    html = """<!doctype html><html><head><title>T</title><style>p{}</style></head><body>
    <nav>Menu</nav><h1>Setup &amp; use</h1><p>Read the <a href="/docs/a">guide</a>,
    then   run <code>serve</code>.</p><ul><li>First</li><li><b>Second</b></li></ul>
    <ol><li>One</li><li>Two</li></ol>
    <pre><code>if x:\n    run()</code></pre><script>alert(1)</script><img src="x.png">
    <table><tr><th>Name</th><th>Value</th></tr><tr><td>a</td><td>1</td></tr></table></body></html>"""
    assert html_to_markdown(html) == (
        "# Setup & use\n\nRead the [guide](/docs/a), then run `serve`.\n\n- First\n- Second\n\n"
        "1. One\n2. Two\n\n```\nif x:\n    run()\n```\n\n| Name | Value |\n| a | 1 |"
    )
    assert "html2text" not in sys.modules


class TestLogContent:
    def test_measurements_are_kept_and_credentials_removed(self):
        context = {
            "tokens_saved": 120,
            "token_count": 5,
            "total_tokens": 9,
            "author": "docs",
            "access_token": "abcdef",
            "token": "abcdef",
            "auth": "abcdef",
            "api_key": "abcdef",
            "user_email": "a@example.com",
            "nested": [{"password": "abcdef"}],
        }
        redacted = _redact_context(context)
        for kept in ("tokens_saved", "token_count", "total_tokens", "author"):
            assert redacted[kept] == context[kept]
        for removed in ("access_token", "token", "auth", "api_key", "user_email"):
            assert redacted[removed] == "[REDACTED]"
        assert redacted["nested"][0]["password"] == "[REDACTED]"

    def test_credentials_inside_messages_and_errors_are_removed(self):
        key = "sk-" + "a" * 24
        try:
            raise RuntimeError(f"rejected {key}")
        except RuntimeError:
            record = logging.LogRecord("x", 40, "f", 1, f"call with {key}", (), sys.exc_info())
        record._context = {"detail": f"header Bearer {'b' * 20}", "items": [key]}
        line = JSONFormatter("s", "1", "test").format(record)
        assert key not in line and "b" * 20 not in line
        assert json.loads(line)["exception"]["type"] == "RuntimeError"

    @pytest.mark.parametrize(
        "secret",
        [
            "github_pat_" + "a1" * 15,
            "xoxb-" + "1234567890-abcdef",
            "AIza" + "b" * 35,
            "glpat-" + "c" * 20,
            "npm_" + "d" * 36,
            "hf_" + "e" * 34,
            "eyJhbGciOiJIUzI1NiJ9.eyJzdWIiOiIxMjM0In0.c2lnbmF0dXJl",
        ],
    )
    def test_common_credential_formats_are_recognized(self, secret):
        assert secret not in redact_secrets(f"value {secret} end")

    def test_password_in_a_connection_url_is_removed(self):
        redacted = redact_secrets("postgres://app:hunter2pass@db.example.com/app")
        assert "hunter2pass" not in redacted
        assert redacted.endswith("@db.example.com/app")

    def test_ordinary_text_is_unchanged(self):
        text = "The token count fell from 900 to 120. Visit https://example.com/a?b=c:d@e."
        assert redact_secrets(text) == text

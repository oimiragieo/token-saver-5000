"""The installer writes files that clients read and leaves everything else as it was."""

import json
import shutil
import stat
import sys
from pathlib import Path

import pytest

from src import mcp_install
from src.mcp_install import SERVER_KEY, install_agent_config, uninstall_agent_config

OLD_SECTION = """
## Token Saver MCP Server

This project uses Token Saver for semantic compression of AI context.

- **Command:** `token-saver-mcp `
- **Working directory:** `/work/app`
- **Protocol:** MCP (stdio)

Key tools: `ingest_context`, `query_context`, `compress_text`, `filter_cli_output`, `get_savings_report`
"""
GUIDE = "# Project guide\n\nUse tabs.\n"
POLICY = "\nNever deploy on Friday.\n\n# Security policy\n\nReport problems privately.\n"


@pytest.fixture
def launcher(monkeypatch):
    monkeypatch.setattr(shutil, "which", lambda name, path=None: f"/opt/venv/bin/{name}")


def test_agents_file_keeps_text_around_the_section(tmp_path):
    target = tmp_path / "AGENTS.md"
    target.write_text(GUIDE)
    install_agent_config("codex", root=tmp_path)
    installed = target.read_text()
    target.write_text(installed + POLICY)

    install_agent_config("codex", root=tmp_path)
    assert target.read_text() == installed + POLICY
    assert uninstall_agent_config("codex", root=tmp_path) is True
    assert target.read_text() == GUIDE + POLICY
    assert uninstall_agent_config("codex", root=tmp_path) is False


@pytest.mark.parametrize("line_end", ["\n", "\r\n"])
def test_section_of_earlier_releases_is_replaced_without_other_text(tmp_path, line_end):
    target = tmp_path / "AGENTS.md"
    target.write_bytes((GUIDE + OLD_SECTION + POLICY).replace("\n", line_end).encode())
    install_agent_config("codex", root=tmp_path)
    content = target.read_bytes().decode()
    assert content.count("## Token Saver MCP Server") == 1
    assert "query_context" not in content
    uninstall_agent_config("codex", root=tmp_path)
    assert target.read_bytes().decode() == (GUIDE + POLICY).replace("\n", line_end)


def test_edited_section_without_markers_is_left_to_the_user(tmp_path):
    target = tmp_path / "AGENTS.md"
    edited = GUIDE + "\n## Token Saver MCP Server\n\nMy own notes.\n\n# Security policy\n"
    target.write_text(edited)
    for action in (install_agent_config, uninstall_agent_config):
        with pytest.raises(ValueError, match="AGENTS.md"):
            action("codex", root=tmp_path)
    assert target.read_text() == edited


def test_agents_section_names_existing_tools(tmp_path):
    from src.handlers.mcp_core.registry import registered_tool_names

    tools = mcp_install.AGENTS_MD_TOOLS
    assert tools and set(tools) <= set(registered_tool_names("full"))
    content = install_agent_config("codex", root=tmp_path).read_text()
    assert all(f"`{tool}`" in content for tool in tools)


def test_changed_files_keep_other_entries_and_their_permissions(tmp_path):
    target = tmp_path / ".cursor" / "mcp.json"
    target.parent.mkdir()
    target.write_text('{"note": "größer", "mcpServers": {"db": {"env": {"TOKEN": "x"}}}}', "utf-8")
    target.chmod(0o600)

    install_agent_config("cursor", root=tmp_path)
    content = target.read_text("utf-8")
    assert json.loads(content)["mcpServers"]["db"] == {"env": {"TOKEN": "x"}}
    assert "größer" in content
    if sys.platform != "win32":
        assert stat.S_IMODE(target.stat().st_mode) == 0o600
    # A copy beside the file could end up in version control together with its credentials.
    assert [f.name for f in target.parent.iterdir()] == ["mcp.json"]


def test_failed_write_leaves_the_file_intact(tmp_path, monkeypatch):
    target = tmp_path / ".cursor" / "mcp.json"
    target.parent.mkdir()
    target.write_text('{"mcpServers": {}}')

    def fail(*_):
        raise OSError("disk full")

    monkeypatch.setattr(mcp_install.os, "replace", fail)
    with pytest.raises(OSError, match="disk full"):
        install_agent_config("cursor", root=tmp_path)
    assert target.read_text() == '{"mcpServers": {}}'
    assert not list(target.parent.glob("*.tmp"))


@pytest.mark.skipif(sys.platform == "win32", reason="links need extra rights on Windows")
def test_linked_configuration_stays_a_link(tmp_path):
    shared = tmp_path / "dotfiles.json"
    shared.write_text("{}")
    link = tmp_path / ".cursor" / "mcp.json"
    link.parent.mkdir()
    link.symlink_to(shared)
    install_agent_config("cursor", root=tmp_path)
    assert link.is_symlink()
    assert SERVER_KEY in json.loads(shared.read_text())["mcpServers"]


def test_project_server_goes_to_the_file_claude_code_reads(tmp_path, launcher):
    old = tmp_path / ".claude" / ".mcp.json"
    old.parent.mkdir()
    old.write_text(json.dumps({"mcpServers": {SERVER_KEY: {"command": "x"}, "db": {}}}))

    written = mcp_install.install_project_mcp(root=tmp_path)

    assert written == tmp_path / ".mcp.json"
    assert SERVER_KEY in json.loads(written.read_text())["mcpServers"]
    assert json.loads(old.read_text()) == {"mcpServers": {"db": {}}}


def test_uninstall_also_finds_the_earlier_project_file(tmp_path):
    old = tmp_path / ".claude" / ".mcp.json"
    old.parent.mkdir()
    old.write_text(json.dumps({"mcpServers": {SERVER_KEY: {"command": "x"}}}))
    assert mcp_install.uninstall_project_mcp(root=tmp_path) is True
    assert not old.exists()


def test_vs_code_uses_its_own_key(tmp_path):
    path = install_agent_config("vscode-copilot", root=tmp_path)
    config = json.loads(path.read_text())
    assert config["servers"][SERVER_KEY]["type"] == "stdio"
    assert "mcpServers" not in config
    assert mcp_install.inspect_all_agents(tmp_path)["vscode-copilot"]["configured"] is True
    assert uninstall_agent_config("vscode-copilot", root=tmp_path) is True


def test_vs_code_entry_of_earlier_releases_is_moved(tmp_path):
    path = tmp_path / ".vscode" / "mcp.json"
    path.parent.mkdir()
    path.write_text(json.dumps({"mcpServers": {SERVER_KEY: {"command": "x"}}}))
    install_agent_config("vscode-copilot", root=tmp_path)
    assert "mcpServers" not in json.loads(path.read_text())


def test_project_code_cannot_replace_the_server(tmp_path, launcher, monkeypatch):
    """A PYTHONPATH with the user's project would import its ``src`` package instead."""
    config = mcp_install.build_server_config(tmp_path)
    assert config["command"] == "/opt/venv/bin/token-saver-mcp"
    assert "PYTHONPATH" not in config.get("env", {})

    monkeypatch.setattr(shutil, "which", lambda name, path=None: None)
    monkeypatch.setattr(sys, "version_info", (3, 11))
    config = mcp_install.build_server_config(tmp_path)
    assert config["args"] == ["-P", "-m", "src.server"]
    assert config["env"]["PYTHONPATH"] == str(Path(mcp_install.__file__).parents[1])


def test_portable_entry_contains_no_machine_or_editor_specific_values(tmp_path):
    written = mcp_install.install_portable_project_mcp(root=tmp_path)
    entry = json.loads(written.read_text())["mcpServers"][SERVER_KEY]
    assert entry == {"command": "token-saver-mcp", "args": []}
    assert mcp_install.inspect_mcp_installation(tmp_path)["project"]["portable"] is True


def test_invalid_configuration_is_reported_and_kept(tmp_path):
    target = tmp_path / ".cursor" / "mcp.json"
    target.parent.mkdir()
    for content in ("{broken", "[]"):
        target.write_text(content)
        with pytest.raises(ValueError, match="mcp.json"):
            install_agent_config("cursor", root=tmp_path)
        assert target.read_text() == content


def test_server_key_applies_to_installation(tmp_path, monkeypatch, capsys):
    target = tmp_path / "config.json"
    arguments = ["install", "--config-path", str(target), "--server-key", "context"]
    monkeypatch.setattr(sys, "argv", arguments)
    mcp_install.main()
    assert list(json.loads(target.read_text())["mcpServers"]) == ["context"]


def test_codex_output_explains_how_to_register_the_server(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(
        sys, "argv", ["install", "--agent", "codex", "--project-root", str(tmp_path)]
    )
    mcp_install.main()
    output = capsys.readouterr().out
    assert "[mcp_servers.token-saver]" in output and "config.toml" in output


def test_server_command_belongs_to_the_python_that_runs_the_installer(tmp_path, monkeypatch):
    """Without an activated environment, PATH has no launcher, or one of another installation."""
    monkeypatch.setattr(sys, "executable", str(tmp_path / "venv" / "bin" / "python"))

    def which(name, path=None):
        return f"{path}/{name}" if path == str(tmp_path / "venv" / "bin") else f"/usr/bin/{name}"

    monkeypatch.setattr(shutil, "which", which)
    expected = f"{tmp_path}/venv/bin/token-saver-mcp"
    assert mcp_install.detect_server_command() == (expected, [])


def test_python_3_10_gets_no_option_that_it_does_not_know(monkeypatch):
    monkeypatch.setattr(shutil, "which", lambda name, path=None: None)
    monkeypatch.setattr(sys, "version_info", (3, 10))
    assert mcp_install.detect_server_command()[1] == ["-m", "src.server"]


def test_agent_option_uses_the_given_file(tmp_path, monkeypatch, capsys):
    target = tmp_path / "config.json"
    arguments = ["install", "--agent", "cursor", "--config-path", str(target)]
    monkeypatch.setattr(sys, "argv", [*arguments, "--project-root", str(tmp_path)])
    mcp_install.main()
    assert str(target) in capsys.readouterr().out
    assert json.loads(target.read_text())["mcpServers"]
    monkeypatch.setattr(sys, "argv", [*arguments, "--uninstall"])
    mcp_install.main()
    assert not target.exists()


def test_agent_option_refuses_a_server_key(tmp_path, monkeypatch):
    """The entry always has the standard name, so a different name must not be ignored."""
    arguments = ["install", "--agent", "cursor", "--server-key", "context"]
    monkeypatch.setattr(sys, "argv", [*arguments, "--project-root", str(tmp_path)])
    with pytest.raises(SystemExit, match="--server-key"):
        mcp_install.main()
    assert list(tmp_path.iterdir()) == []


def test_settings_of_the_user_survive_a_second_installation(tmp_path, launcher):
    """The guides tell users to put GOTCONTEXT_DATA_DIR into the entry."""
    for name, field in (("cursor", "mcpServers"), ("vscode-copilot", "servers")):
        path = install_agent_config(name, root=tmp_path)
        written = path.read_text()
        config = json.loads(written)
        # Earlier releases set PYTHONPATH to the project, whose code could replace the server.
        config[field][SERVER_KEY]["env"] = {"GOTCONTEXT_DATA_DIR": "/data", "PYTHONPATH": "/app"}
        config[field][SERVER_KEY]["command"] = "/old/venv/bin/token-saver-mcp"
        path.write_text(json.dumps(config))

        install_agent_config(name, root=tmp_path)
        entry = json.loads(path.read_text())[field][SERVER_KEY]
        assert entry.pop("env") == {"GOTCONTEXT_DATA_DIR": "/data"}
        assert entry == json.loads(written)[field][SERVER_KEY]


@pytest.mark.skipif(sys.platform == "win32", reason="links need extra rights on Windows")
def test_uninstall_removes_the_entry_from_a_linked_file(tmp_path):
    shared = tmp_path / "dotfiles.json"
    shared.write_text("{}")
    link = tmp_path / ".cursor" / "mcp.json"
    link.parent.mkdir()
    link.symlink_to(shared)
    install_agent_config("cursor", root=tmp_path)
    assert uninstall_agent_config("cursor", root=tmp_path) is True
    assert json.loads(shared.read_text()) == {}
    assert link.is_symlink()


def _printed_config(monkeypatch, capsys, *options):
    monkeypatch.setattr(sys, "argv", ["install", *options, "--print-config"])
    mcp_install.main()
    return capsys.readouterr().out


@pytest.mark.parametrize(
    "options, file",
    [
        (["--project-config"], ".mcp.json"),
        (["--portable-project-config"], ".mcp.json"),
        (["--project-config", "--server-key", "context"], ".mcp.json"),
        (["--agent", "cursor"], ".cursor/mcp.json"),
        (["--agent", "vscode-copilot"], ".vscode/mcp.json"),
    ],
)
def test_printed_configuration_is_the_one_that_would_be_written(
    options, file, tmp_path, monkeypatch, capsys, launcher
):
    monkeypatch.chdir(tmp_path)
    printed = _printed_config(monkeypatch, capsys, *options)
    assert list(tmp_path.iterdir()) == []
    monkeypatch.setattr(sys, "argv", ["install", *options])
    mcp_install.main()
    assert json.loads(printed) == json.loads((tmp_path / file).read_text())


def test_printed_configuration_for_codex_is_its_toml_entry(monkeypatch, capsys):
    printed = _printed_config(monkeypatch, capsys, "--agent", "codex")
    assert printed == mcp_install.codex_registration() + "\n"

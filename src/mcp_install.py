"""Add the MCP server to the configuration of a client, remove it or print the configuration."""

from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import sys
import tempfile
from pathlib import Path
from typing import Any

SERVER_KEY = "token-saver"
SERVER_COMMAND = "token-saver-mcp"

# Configuration files of the clients. ``path_relative`` starts at the project root and
# ``path_global`` at the home directory.
AGENT_CONFIGS: dict[str, dict[str, Any]] = {
    "claude-desktop": {
        "description": "Claude Desktop (global)",
        "format": "mcp_json",
        "detect": "detect_claude_config_path",
    },
    "claude-project": {
        "description": "Claude Code (project-scoped)",
        "format": "mcp_json",
        "path_relative": ".mcp.json",
    },
    "cursor": {
        "description": "Cursor",
        "format": "mcp_json",
        "path_relative": ".cursor/mcp.json",
    },
    "windsurf": {
        "description": "Windsurf",
        "format": "mcp_json",
        "path_relative": ".windsurf/mcp.json",
    },
    "cline": {
        "description": "Cline",
        "format": "mcp_json",
        "path_global": ".cline/data/settings/cline_mcp_settings.json",
    },
    "roo-code": {
        "description": "Roo Code",
        "format": "mcp_json",
        "path_relative": ".roo/mcp.json",
    },
    "vscode-copilot": {
        "description": "VS Code Copilot",
        "format": "vscode_json",
        "path_relative": ".vscode/mcp.json",
    },
    "codex": {
        "description": "Codex / Jules",
        "format": "agents_md",
        "path_relative": "AGENTS.md",
    },
    "gemini": {
        "description": "Gemini CLI",
        "format": "mcp_json",
        "path_global": ".gemini/settings.json",
    },
}


def repo_root() -> Path:
    return Path(__file__).resolve().parent.parent


def detect_claude_config_path() -> Path:
    if sys.platform == "win32":
        appdata = os.environ.get("APPDATA")
        if not appdata:
            raise RuntimeError(
                "Could not find the Claude Desktop configuration: APPDATA is not set."
            )
        return Path(appdata) / "Claude" / "claude_desktop_config.json"
    if sys.platform == "darwin":
        return (
            Path.home()
            / "Library"
            / "Application Support"
            / "Claude"
            / "claude_desktop_config.json"
        )
    return Path.home() / ".config" / "Claude" / "claude_desktop_config.json"


def detect_project_mcp_config_path(root: Path | None = None) -> Path:
    project_root = (root or repo_root()).resolve()
    return project_root / ".mcp.json"


def _earlier_project_config_path(root: Path) -> Path:
    """Return a project file that is only cleaned up, because Claude Code does not read it."""
    return root.resolve() / ".claude" / ".mcp.json"


def detect_server_command() -> tuple[str, list[str]]:
    """Return the command that starts the server of the running Python installation."""
    bin_dir = os.path.dirname(sys.executable)
    launcher = shutil.which(SERVER_COMMAND, path=bin_dir) or shutil.which(SERVER_COMMAND)
    if launcher:
        return launcher, []
    # -P removes the working directory from the import path, because a project can have its own
    # "src".
    safe_path = ["-P"] if sys.version_info >= (3, 11) else []
    return sys.executable, [*safe_path, "-m", "src.server"]


def resolve_project_root_for_cli(project_root: Path | None) -> Path:
    return (project_root or Path.cwd()).resolve()


def recommend_setup_target(cwd: Path | None = None) -> str:
    candidate = (cwd or Path.cwd()).resolve()
    if (candidate / ".git").exists() or (candidate / ".claude").exists():
        return "portable-project"
    return "desktop"


def build_status_report(status: dict[str, Any], recommended_target: str | None = None) -> str:
    desktop = status["desktop"]
    project = status["project"]
    lines = [
        "Token Saver MCP status",
        f"- command available: {'yes' if status['command_available'] else 'no'}",
        f"- desktop configured: {'yes' if desktop['configured'] else 'no'} ({desktop['path']})",
        (
            "- project configured: "
            f"{'yes' if project['configured'] else 'no'} ({project['path']})"
        ),
    ]
    if project["configured"]:
        lines.append(f"- project mode: {'portable-project' if project['portable'] else 'project'}")
    if recommended_target:
        lines.extend(
            [
                "",
                "Recommended next step:",
                f"- token-saver-setup --{recommended_target}",
            ]
        )
    return "\n".join(lines)


def build_server_config(root: Path | None = None, portable: bool = False) -> dict[str, Any]:
    if portable:
        # The file is shared with other computers, so it contains only the name of the command.
        return {"command": SERVER_COMMAND, "args": []}
    project_root = (root or repo_root()).resolve()
    command, args = detect_server_command()
    config: dict[str, Any] = {"command": command, "args": args, "cwd": str(project_root)}
    if args:
        config["env"] = {"PYTHONPATH": str(repo_root())}
    return config


def render_mcp_config(
    root: Path | None = None, server_key: str = SERVER_KEY, portable: bool = False
) -> dict[str, Any]:
    return {"mcpServers": {server_key: build_server_config(root, portable=portable)}}


def merge_mcp_server(
    config: dict[str, Any],
    server_key: str,
    server_config: dict[str, Any],
    servers_field: str = "mcpServers",
) -> dict[str, Any]:
    """Return *config* with the server entry. An existing entry keeps its environment variables."""
    existing_servers = config.get(servers_field) or {}
    if not isinstance(existing_servers, dict):
        raise ValueError(f"The field '{servers_field}' in the configuration must be an object.")
    existing = existing_servers.get(server_key)
    settings = existing.get("env") if isinstance(existing, dict) else None
    if isinstance(settings, dict):
        # An outdated PYTHONPATH could load the code of a project instead of the server.
        env = {name: value for name, value in settings.items() if name != "PYTHONPATH"}
        env.update(server_config.get("env", {}))
        if env:
            server_config = {**server_config, "env": env}
    return {**config, servers_field: {**existing_servers, server_key: server_config}}


def remove_mcp_server(
    config: dict[str, Any], server_key: str, servers_field: str = "mcpServers"
) -> dict[str, Any]:
    updated = dict(config)
    existing_servers = updated.get(servers_field)
    if not isinstance(existing_servers, dict) or server_key not in existing_servers:
        return updated

    remaining_servers = dict(existing_servers)
    del remaining_servers[server_key]
    if remaining_servers:
        updated[servers_field] = remaining_servers
    else:
        updated.pop(servers_field, None)
    return updated


def load_existing_config(config_path: Path) -> dict[str, Any]:
    if not config_path.exists():
        return {}
    content = config_path.read_text(encoding="utf-8-sig")
    if not content.strip():
        return {}
    try:
        config = json.loads(content)
    except json.JSONDecodeError as exc:
        raise ValueError(f"Invalid JSON in {config_path}: {exc}") from exc
    if not isinstance(config, dict):
        raise ValueError(f"{config_path} must contain a JSON object.")
    return config


def _write_text(path: Path, content: str) -> None:
    """Replace a file in one step, so that an interrupted write does not damage it."""
    target = path.resolve()
    target.parent.mkdir(parents=True, exist_ok=True)
    handle, name = tempfile.mkstemp(dir=target.parent, prefix=f".{target.name}.", suffix=".tmp")
    try:
        with os.fdopen(handle, "w", encoding="utf-8", newline="") as stream:
            stream.write(content)
        if target.exists():
            shutil.copymode(target, name)
        else:
            umask = os.umask(0)
            os.umask(umask)
            os.chmod(name, 0o666 & ~umask)
        os.replace(name, target)
    except BaseException:
        Path(name).unlink(missing_ok=True)
        raise


def _write_config(path: Path, config: dict[str, Any]) -> None:
    _write_text(path, json.dumps(config, indent=2, ensure_ascii=False) + "\n")


def inspect_mcp_installation(root: Path | None = None) -> dict[str, Any]:
    project_root = (root or repo_root()).resolve()
    desktop_path = detect_claude_config_path()
    project_path = detect_project_mcp_config_path(project_root)
    launcher = shutil.which(SERVER_COMMAND)

    desktop_config = load_existing_config(desktop_path) if desktop_path.exists() else {}
    project_config = load_existing_config(project_path) if project_path.exists() else {}

    desktop_server = desktop_config.get("mcpServers", {}).get(SERVER_KEY)
    project_server = project_config.get("mcpServers", {}).get(SERVER_KEY)

    desktop_ok = isinstance(desktop_server, dict)
    project_ok = isinstance(project_server, dict)
    project_portable = project_ok and project_server.get("command") == SERVER_COMMAND

    return {
        "server_key": SERVER_KEY,
        "command_available": launcher is not None,
        "detected_command": launcher or sys.executable,
        "desktop": {
            "path": str(desktop_path),
            "exists": desktop_path.exists(),
            "configured": desktop_ok,
        },
        "project": {
            "path": str(project_path),
            "exists": project_path.exists(),
            "configured": project_ok,
            "portable": project_portable,
        },
    }


def write_merged_mcp_config(
    config_path: Path,
    root: Path | None = None,
    server_key: str = SERVER_KEY,
    portable: bool = False,
) -> Path:
    merged = merge_mcp_server(
        load_existing_config(config_path),
        server_key,
        build_server_config(root, portable=portable),
    )
    _write_config(config_path, merged)
    return config_path


def remove_mcp_server_from_file(
    config_path: Path, server_key: str = SERVER_KEY, servers_field: str = "mcpServers"
) -> bool:
    existing = load_existing_config(config_path)
    updated = remove_mcp_server(existing, server_key, servers_field)
    if updated == existing:
        return False
    if updated or config_path.is_symlink():  # Deleting a link would leave the entry in its target.
        _write_config(config_path, updated)
    else:
        config_path.unlink(missing_ok=True)
    return True


def install_mcp(
    config_path: Path | None = None,
    root: Path | None = None,
    server_key: str = SERVER_KEY,
) -> Path:
    return write_merged_mcp_config(config_path or detect_claude_config_path(), root, server_key)


def uninstall_mcp(config_path: Path | None = None, server_key: str = SERVER_KEY) -> bool:
    resolved_config = config_path or detect_claude_config_path()
    if not resolved_config.exists():
        return False
    return remove_mcp_server_from_file(resolved_config, server_key)


def install_project_mcp(
    config_path: Path | None = None,
    root: Path | None = None,
    server_key: str = SERVER_KEY,
    portable: bool = False,
) -> Path:
    """Add the server to the project file and remove it from ``.claude/.mcp.json``."""
    project_root = root or repo_root()
    written = write_merged_mcp_config(
        config_path or detect_project_mcp_config_path(project_root),
        project_root,
        server_key,
        portable=portable,
    )
    if config_path is None:
        earlier = _earlier_project_config_path(project_root)
        if earlier.exists():
            remove_mcp_server_from_file(earlier, server_key)
    return written


def uninstall_project_mcp(
    config_path: Path | None = None,
    root: Path | None = None,
    server_key: str = SERVER_KEY,
) -> bool:
    project_root = root or repo_root()
    paths = (
        [config_path]
        if config_path
        else [
            detect_project_mcp_config_path(project_root),
            _earlier_project_config_path(project_root),
        ]
    )
    removed = [remove_mcp_server_from_file(path, server_key) for path in paths if path.exists()]
    return any(removed)


def install_portable_project_mcp(
    config_path: Path | None = None, root: Path | None = None, server_key: str = SERVER_KEY
) -> Path:
    return install_project_mcp(config_path, root, server_key, portable=True)


def detect_agent_config_path(agent: str, root: Path | None = None) -> Path:
    """Return the path of the configuration file of a client."""
    project_root = (root or repo_root()).resolve()
    cfg = AGENT_CONFIGS.get(agent)
    if not cfg:
        raise ValueError(f"Unknown agent: {agent}. Use one of: {', '.join(AGENT_CONFIGS.keys())}")
    if agent == "claude-desktop":
        return detect_claude_config_path()
    if "path_relative" in cfg:
        return project_root / cfg["path_relative"]
    if "path_global" in cfg:
        return Path.home() / cfg["path_global"]
    raise ValueError(f"No path defined for agent: {agent}")


AGENTS_MD_TOOLS = {
    "ingest_context": "stores a document and returns a short version of it",
    "read_skeleton": "returns the short version of a stored document",
    "search_semantic": "finds passages in stored documents",
    "modulate_region": "returns the full text of a passage",
    "filter_cli_output": "shortens the output of a command",
}
_AGENTS_MD_HEADING = "## Token Saver MCP Server"
_AGENTS_MD_BEGIN = "<!-- token-saver:begin. This section is replaced by token-saver-setup. -->"
_AGENTS_MD_END = "<!-- token-saver:end -->"
_BLANK_LINE_BEFORE = r"(?:(?<=\n)\r?\n)?"
_AGENTS_MD_SECTIONS = (
    re.compile(
        _BLANK_LINE_BEFORE + r"^<!-- token-saver:begin\b(?:(?!<!-- token-saver:begin\b).)*?"
        r"^<!-- token-saver:end -->\r?\n?",
        re.MULTILINE | re.DOTALL,
    ),
    # A section without markers.
    re.compile(
        _BLANK_LINE_BEFORE + r"^## Token Saver MCP Server\r?\n\r?\n"
        r"This project uses Token Saver for semantic compression of AI context\.\r?\n\r?\n"
        r"- \*\*Command:\*\*[^\n]*\n- \*\*Working directory:\*\*[^\n]*\n"
        r"- \*\*Protocol:\*\*[^\n]*\n\r?\nKey tools:[^\n]*\n?",
        re.MULTILINE,
    ),
)


def _build_agents_md_section() -> str:
    """Return the section for AGENTS.md that tells an agent when to use the tools."""
    tools = "\n".join(f"- `{name}` {purpose}." for name, purpose in AGENTS_MD_TOOLS.items())
    return (
        f"{_AGENTS_MD_BEGIN}\n{_AGENTS_MD_HEADING}\n\n"
        "Use these tools for long documents and command output when the server is connected:\n\n"
        f"{tools}\n{_AGENTS_MD_END}\n"
    )


def _find_agents_md_section(path: Path, content: str) -> re.Match[str] | None:
    for pattern in _AGENTS_MD_SECTIONS:
        match = pattern.search(content)
        if match:
            return match
    if re.search(rf"^(?:{_AGENTS_MD_HEADING}|<!-- token-saver:)", content, re.MULTILINE):
        raise ValueError(
            f"The Token Saver section in {path} was edited, so its end is unknown. "
            "Remove the section manually and run the command again."
        )
    return None


def _read_agents_md(path: Path) -> str:
    with path.open(encoding="utf-8", newline="") as stream:
        return stream.read()


def _install_agents_md(path: Path) -> None:
    content = _read_agents_md(path) if path.exists() else "# AI Agent Instructions\n"
    line_end = "\r\n" if "\r\n" in content else "\n"
    section = ("\n" + _build_agents_md_section()).replace("\n", line_end)
    match = _find_agents_md_section(path, content)
    if match:
        content = content[: match.start()] + section + content[match.end() :]
    else:
        content += "" if content.endswith("\n") or not content else line_end
        content += section
    _write_text(path, content)


def _uninstall_agents_md(path: Path) -> bool:
    content = _read_agents_md(path)
    match = _find_agents_md_section(path, content)
    if match is None:
        return False
    _write_text(path, content[: match.start()] + content[match.end() :])
    return True


def codex_registration() -> str:
    """Return the entry for the Codex ``config.toml`` that starts the server."""
    command, args = detect_server_command()
    lines = [
        f"[mcp_servers.{SERVER_KEY}]",
        f"command = {json.dumps(command)}",
        f"args = {json.dumps(args)}",
    ]
    if args:
        lines.append(f"env = {{ PYTHONPATH = {json.dumps(str(repo_root()))} }}")
    return "\n".join(lines)


def _vscode_server_config(root: Path, portable: bool = False) -> dict[str, Any]:
    return {"type": "stdio", **build_server_config(root, portable=portable)}


def install_agent_config(
    agent: str,
    root: Path | None = None,
    config_path: Path | None = None,
    portable: bool = False,
) -> Path:
    """Add the server to the configuration of a client and return the changed file.

    For Codex, a section is added to the AGENTS.md of the project. ``codex_registration`` returns
    the entry for its ``config.toml``. All other clients get an entry in their JSON file.
    """
    project_root = (root or repo_root()).resolve()
    target_path = config_path or detect_agent_config_path(agent, project_root)
    fmt = AGENT_CONFIGS[agent]["format"]
    if fmt == "agents_md":
        _install_agents_md(target_path)
    elif fmt == "vscode_json":
        # VS Code reads "servers" and ignores "mcpServers".
        config = remove_mcp_server(load_existing_config(target_path), SERVER_KEY)
        entry = _vscode_server_config(project_root, portable)
        _write_config(target_path, merge_mcp_server(config, SERVER_KEY, entry, "servers"))
    elif agent == "claude-project":
        install_project_mcp(config_path, project_root, portable=portable)
    else:
        write_merged_mcp_config(target_path, project_root, portable=portable)
    return target_path


def uninstall_agent_config(
    agent: str,
    root: Path | None = None,
    config_path: Path | None = None,
) -> bool:
    """Remove the server from the configuration of a client. Return False if it was not there."""
    project_root = (root or repo_root()).resolve()
    target_path = config_path or detect_agent_config_path(agent, project_root)
    if agent == "claude-project":
        return uninstall_project_mcp(config_path, project_root)
    if not target_path.exists():
        return False
    fmt = AGENT_CONFIGS[agent]["format"]
    if fmt == "agents_md":
        return _uninstall_agents_md(target_path)
    if fmt == "vscode_json":
        removed = [
            target_path.exists() and remove_mcp_server_from_file(target_path, SERVER_KEY, field)
            for field in ("servers", "mcpServers")
        ]
        return any(removed)
    return remove_mcp_server_from_file(target_path)


def inspect_all_agents(root: Path | None = None) -> dict[str, dict[str, Any]]:
    """Return the path and status of the configuration of each client.

    If a file cannot be read, ``error`` contains the reason.
    """
    project_root = (root or repo_root()).resolve()
    results: dict[str, dict[str, Any]] = {}
    for agent, cfg in AGENT_CONFIGS.items():
        try:
            path = detect_agent_config_path(agent, project_root)
            exists = path.exists()
            configured = False
            if exists:
                fmt = cfg["format"]
                if fmt in ("mcp_json", "vscode_json"):
                    field = "servers" if fmt == "vscode_json" else "mcpServers"
                    configured = SERVER_KEY in load_existing_config(path).get(field, {})
                elif fmt == "agents_md":
                    content = path.read_text(encoding="utf-8")
                    configured = _AGENTS_MD_HEADING in content
            results[agent] = {
                "description": cfg["description"],
                "path": str(path),
                "exists": exists,
                "configured": configured,
            }
        except Exception as exc:
            results[agent] = {
                "description": cfg["description"],
                "path": "unknown",
                "exists": False,
                "configured": False,
                "error": str(exc),
            }
    return results


def build_arg_parser() -> argparse.ArgumentParser:
    agent_names = [k for k in AGENT_CONFIGS.keys() if k not in ("claude-desktop", "claude-project")]
    parser = argparse.ArgumentParser(
        description="Add, remove or print the Token Saver MCP server configuration of a client."
    )
    parser.add_argument(
        "--agent",
        choices=agent_names,
        help=f"Change the configuration of this client: {', '.join(agent_names)}",
    )
    parser.add_argument(
        "--project-config",
        action="store_true",
        help="Add the server to .mcp.json in the project root.",
    )
    parser.add_argument(
        "--portable-project-config",
        action="store_true",
        help="Add the server to .mcp.json without paths of this computer.",
    )
    parser.add_argument(
        "--uninstall",
        action="store_true",
        help="Remove the server from the selected configuration instead of adding it.",
    )
    parser.add_argument(
        "--print-config",
        action="store_true",
        help="Print the configuration for the selected client and do not change a file.",
    )
    parser.add_argument(
        "--doctor",
        action="store_true",
        help="Print the status of the command, the Claude Desktop file and the project file.",
    )
    parser.add_argument(
        "--doctor-all",
        action="store_true",
        help="Print the status of all supported clients.",
    )
    parser.add_argument(
        "--human",
        action="store_true",
        help="Print the status as text instead of JSON.",
    )
    parser.add_argument(
        "--config-path",
        type=Path,
        help="Use this configuration file instead of the default one.",
    )
    parser.add_argument(
        "--project-root",
        type=Path,
        help="Project directory for the configuration file and working directory of the server.",
    )
    parser.add_argument(
        "--server-key",
        default=SERVER_KEY,
        help="Name of the server entry (default: token-saver). Cannot be used with --agent.",
    )
    return parser


def _format_all_agents_report(status: dict[str, dict[str, Any]]) -> str:
    """Return the status of all clients as text."""
    lines = ["Token Saver agent configuration", "-" * 31]
    for _agent, info in status.items():
        state = "configured" if info["configured"] else "not configured"
        lines.append(f"  {info['description']:<30} {state:<15} {info['path']}")
    configured = sum(1 for v in status.values() if v["configured"])
    lines.append(f"\n{configured}/{len(status)} agents configured.")
    return "\n".join(lines)


def main() -> None:
    try:
        _run(build_arg_parser().parse_args())
    except (OSError, RuntimeError, ValueError) as exc:
        raise SystemExit(f"Error: {exc}") from exc


def _print_config(args: argparse.Namespace) -> None:
    """Print what the other options would write to a new file, or the config.toml entry of Codex."""
    if args.agent == "codex":
        print(codex_registration())
        return
    root = args.project_root
    if args.agent or args.project_config:
        root = resolve_project_root_for_cli(root)
    if args.agent and AGENT_CONFIGS[args.agent]["format"] == "vscode_json":
        config = {"servers": {SERVER_KEY: _vscode_server_config(root)}}
    else:
        portable = args.portable_project_config and not (args.agent or args.project_config)
        config = render_mcp_config(root, args.server_key, portable=portable)
    print(json.dumps(config, indent=2))


def _run(args: argparse.Namespace) -> None:
    if args.agent and args.server_key != SERVER_KEY:
        raise ValueError("--server-key cannot be used with --agent")

    if args.print_config:
        _print_config(args)
        return

    if args.doctor_all:
        project_root = resolve_project_root_for_cli(args.project_root)
        status = inspect_all_agents(project_root)
        if args.human:
            print(_format_all_agents_report(status))
        else:
            print(json.dumps(status, indent=2))
        return

    if args.doctor:
        project_root = resolve_project_root_for_cli(args.project_root)
        status = inspect_mcp_installation(project_root)
        if args.human:
            print(build_status_report(status, recommend_setup_target(project_root)))
        else:
            print(json.dumps(status, indent=2))
        return

    if args.agent:
        project_root = resolve_project_root_for_cli(args.project_root)
        if args.uninstall:
            changed = uninstall_agent_config(args.agent, project_root, args.config_path)
            msg = "Removed" if changed else "Did not find"
            desc = AGENT_CONFIGS[args.agent]["description"]
            print(f"{msg} Token Saver config for {desc}.")
        else:
            path = install_agent_config(args.agent, project_root, args.config_path)
            desc = AGENT_CONFIGS[args.agent]["description"]
            print(f"Installed Token Saver config for {desc} at: {path}")
            if args.agent == "codex":
                print("\nTo start the server with Codex, add this to ~/.codex/config.toml:\n")
                print(codex_registration())
        return

    if args.project_config:
        project_root = resolve_project_root_for_cli(args.project_root)
        if args.uninstall:
            changed = uninstall_project_mcp(args.config_path, project_root, args.server_key)
            message = "Removed" if changed else "Did not find"
            print(f"{message} Token Saver project MCP config entry.")
        else:
            path = install_project_mcp(args.config_path, project_root, args.server_key)
            print(f"Installed Token Saver project MCP config at: {path}")
            print("Restart Claude Code or reload project MCP config to load 'token-saver'.")
        return

    if args.portable_project_config:
        project_root = resolve_project_root_for_cli(args.project_root)
        if args.uninstall:
            changed = uninstall_project_mcp(args.config_path, project_root, args.server_key)
            message = "Removed" if changed else "Did not find"
            print(f"{message} Token Saver portable project MCP config entry.")
        else:
            path = install_portable_project_mcp(args.config_path, project_root, args.server_key)
            print(f"Installed portable Token Saver project MCP config at: {path}")
            print("Restart Claude Code or reload project MCP config to load 'token-saver'.")
        return

    if args.uninstall:
        changed = uninstall_mcp(config_path=args.config_path, server_key=args.server_key)
        message = "Removed" if changed else "Did not find"
        print(f"{message} Token Saver Claude Desktop MCP config entry.")
        return

    path = install_mcp(args.config_path, args.project_root, args.server_key)
    print(f"Installed Token Saver MCP config at: {path}")
    print("Restart Claude Desktop to load the 'token-saver' MCP server.")


if __name__ == "__main__":
    main()

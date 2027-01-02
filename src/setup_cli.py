"""Command that configures MCP clients for Token Saver."""

from __future__ import annotations

import argparse
from pathlib import Path

from .mcp_install import (
    AGENT_CONFIGS,
    build_status_report,
    codex_registration,
    inspect_mcp_installation,
    install_agent_config,
    install_mcp,
    install_portable_project_mcp,
    install_project_mcp,
    recommend_setup_target,
    resolve_project_root_for_cli,
    uninstall_agent_config,
    uninstall_mcp,
    uninstall_project_mcp,
)


def build_arg_parser() -> argparse.ArgumentParser:
    """Return the parser for the command line."""
    agent_names = [k for k in AGENT_CONFIGS.keys() if k not in ("claude-desktop", "claude-project")]
    parser = argparse.ArgumentParser(
        description="Show and apply the recommended MCP configuration for Token Saver."
    )
    parser.add_argument(
        "--auto", action="store_true", help="Add the server to the recommended configuration file."
    )
    parser.add_argument(
        "--desktop",
        action="store_true",
        help="Add the server to the configuration of Claude Desktop.",
    )
    parser.add_argument(
        "--project",
        action="store_true",
        help="Add the server to .mcp.json in the project root, with absolute paths.",
    )
    parser.add_argument(
        "--portable-project",
        action="store_true",
        help="Add the server to .mcp.json in the project root, without paths of this machine.",
    )
    parser.add_argument(
        "--agent",
        choices=agent_names,
        help=f"Add the server to the configuration of a client: {', '.join(agent_names)}",
    )
    parser.add_argument(
        "--project-root",
        type=Path,
        help="Project root for the configuration files (default: current directory).",
    )
    parser.add_argument(
        "--uninstall",
        action="store_true",
        help="Remove the server from the selected configuration file instead of adding it.",
    )
    parser.add_argument(
        "--uninstall-all",
        action="store_true",
        help="Remove the server from the configuration of Claude Desktop and from .mcp.json.",
    )
    return parser


def _selected_target(args: argparse.Namespace, project_root: Path) -> str | None:
    if args.desktop:
        return "desktop"
    if args.project:
        return "project"
    if args.portable_project:
        return "portable-project"
    if args.auto:
        return recommend_setup_target(project_root)
    return None


def _apply_target(target: str, project_root: Path) -> str:
    if target == "desktop":
        path = install_mcp()
        return f"Installed Claude Desktop config at: {path}"
    if target == "project":
        path = install_project_mcp(root=project_root)
        return f"Installed project MCP config at: {path}"
    path = install_portable_project_mcp(root=project_root)
    return f"Installed portable project MCP config at: {path}"


def _remove_target(target: str, project_root: Path) -> str:
    if target == "desktop":
        changed = uninstall_mcp()
        return (
            "Removed Claude Desktop config entry."
            if changed
            else "Claude Desktop config entry was not present."
        )
    changed = uninstall_project_mcp(root=project_root)
    if target == "project":
        return (
            "Removed project MCP config entry."
            if changed
            else "Project MCP config entry was not present."
        )
    return (
        "Removed portable project MCP config entry."
        if changed
        else "Portable project MCP config entry was not present."
    )


def main() -> None:
    """Run the command. Without options, it only shows the status and a recommendation."""
    try:
        _run(build_arg_parser().parse_args())
    except (OSError, RuntimeError, ValueError) as exc:
        raise SystemExit(f"Error: {exc}") from exc


def _run(args: argparse.Namespace) -> None:
    project_root = resolve_project_root_for_cli(args.project_root)
    if args.uninstall_all:
        print(_remove_target("desktop", project_root))
        print(_remove_target("portable-project", project_root))
        print("")
        status = inspect_mcp_installation(project_root)
        print(build_status_report(status, recommend_setup_target(project_root)))
        return

    if args.agent:
        desc = AGENT_CONFIGS[args.agent]["description"]
        if args.uninstall:
            changed = uninstall_agent_config(args.agent, root=project_root)
            msg = "Removed" if changed else "Did not find"
            print(f"{msg} Token Saver config for {desc}.")
        else:
            path = install_agent_config(args.agent, root=project_root)
            print(f"Installed Token Saver config for {desc} at: {path}")
            if args.agent == "codex":
                print("\nTo start the server with Codex, add this to ~/.codex/config.toml:\n")
                print(codex_registration())
        print("")
        status = inspect_mcp_installation(project_root)
        print(build_status_report(status, recommend_setup_target(project_root)))
        return

    target = _selected_target(args, project_root)

    if target is not None:
        if args.uninstall:
            print(_remove_target(target, project_root))
        else:
            print(_apply_target(target, project_root))
        print("")

    status = inspect_mcp_installation(project_root)
    print(build_status_report(status, recommend_setup_target(project_root)))

"""Run prompts with coding agents on the command line and read their token usage."""

from __future__ import annotations

import json
import shutil
import subprocess
from pathlib import Path

from .pricing import compute_cost
from .results import CLIResult


def _find_cli(name: str) -> str | None:
    """Return the path of a program on PATH."""
    return shutil.which(name)


def is_available(provider: str) -> bool:
    """Return whether the program of a provider is installed."""
    if provider == "claude":
        return _find_cli("claude") is not None
    elif provider == "gemini":
        return _find_cli("gemini") is not None
    elif provider == "codex":
        return _find_cli("codex") is not None
    elif provider == "opencode":
        return _find_cli("opencode") is not None
    return False


def run_prompt(
    provider: str,
    prompt: str,
    model: str | None = None,
    cwd: str | Path | None = None,
    dry_run: bool = False,
    timeout: int = 600,
) -> CLIResult:
    """Run a prompt with the program of a provider and return the usage and the response."""
    if dry_run:
        # The program may not be installed, so the command is not built.
        print(f"Dry run: would execute {provider}")
        if cwd:
            print(f"Working directory: {cwd}")
        print(f"Prompt length: {len(prompt)} characters")
        return CLIResult(provider=provider, model=model or "", is_dry_run=True)

    cmd = _build_command(provider, model, Path(cwd) if cwd else None)
    stdin_prompt = prompt

    result = subprocess.run(
        cmd,
        input=stdin_prompt,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=timeout,
        cwd=str(cwd) if cwd else None,
        check=False,
    )

    if result.returncode != 0 and not result.stdout.strip():
        raise RuntimeError(
            f"{provider} CLI failed (exit {result.returncode}): {result.stderr[:500]}"
        )

    if provider == "codex":
        return _parse_codex_result(result.stdout, model)
    if provider == "opencode":
        return _parse_opencode_result(result.stdout, model)

    raw_json = _parse_json_output(result.stdout)
    if provider == "claude":
        return _parse_claude_result(raw_json, result.stdout)
    else:
        return _parse_gemini_result(raw_json, result.stdout, model)


def _build_command(provider: str, model: str | None, cwd: Path | None = None) -> list[str]:
    """Return the command line of a provider.

    The prompt is sent on standard input, because Windows limits the length of a command line.
    """
    if provider == "claude":
        cli = _find_cli("claude")
        if cli is None:
            raise RuntimeError("claude CLI not found on PATH")
        # Without saved sessions, no run can reuse the cache of an earlier one.
        cmd = [
            cli,
            "-p",
            "--output-format",
            "json",
            "--dangerously-skip-permissions",
            "--no-session-persistence",
            # Ignore the MCP servers of the user, which would change the number of tokens.
            "--strict-mcp-config",
        ]
        if cwd and (cwd / ".mcp.json").exists():
            cmd.extend(["--mcp-config", str(cwd / ".mcp.json")])
        if model:
            cmd.extend(["--model", model])
        return cmd
    elif provider == "gemini":
        cli = _find_cli("gemini")
        if cli is None:
            raise RuntimeError("gemini CLI not found on PATH")
        cmd = [cli, "--output-format", "json", "--yolo"]
        if model:
            cmd.extend(["-m", model])
        return cmd
    elif provider == "codex":
        cli = _find_cli("codex")
        if cli is None:
            raise RuntimeError("codex CLI not found on PATH")
        cmd = [cli, "exec", "--json", "--dangerously-bypass-approvals-and-sandbox"]
        if model:
            cmd.extend(["--model", model])
        return cmd
    elif provider == "opencode":
        cli = _find_cli("opencode")
        if cli is None:
            raise RuntimeError("opencode CLI not found on PATH")
        cmd = [cli, "run", "--format", "json"]
        if model:
            cmd.extend(["--model", model])
        return cmd
    raise ValueError(f"Unknown provider: {provider}")


def _parse_json_output(stdout: str) -> dict:
    """Parse the JSON in the output, which can have other text before and after it."""
    stdout = stdout.strip()
    try:
        return json.loads(stdout)
    except json.JSONDecodeError:
        pass
    start = stdout.find("{")
    end = stdout.rfind("}") + 1
    if start >= 0 and end > start:
        try:
            return json.loads(stdout[start:end])
        except json.JSONDecodeError:
            pass
    return {}


def _parse_claude_result(data: dict, raw: str) -> CLIResult:
    """Read the JSON output of Claude Code.

    ``modelUsage`` contains the counts per model. ``usage`` is read only if these are
    missing or zero.
    """
    model_usage = data.get("modelUsage", {})
    model_name = ""
    input_tokens = 0
    output_tokens = 0
    cache_read = 0
    cache_creation = 0

    if model_usage:
        model_name = next(iter(model_usage), "")
        mu = model_usage.get(model_name, {})
        input_tokens = mu.get("inputTokens", 0)
        output_tokens = mu.get("outputTokens", 0)
        cache_read = mu.get("cacheReadInputTokens", 0)
        cache_creation = mu.get("cacheCreationInputTokens", 0)

    if input_tokens == 0 and output_tokens == 0:
        usage = data.get("usage", {})
        input_tokens = usage.get("input_tokens", 0)
        output_tokens = usage.get("output_tokens", 0)
        cache_read = usage.get("cache_read_input_tokens", 0)

    total_input = input_tokens + cache_creation + cache_read

    return CLIResult(
        provider="claude",
        model=model_name or data.get("model", ""),
        input_tokens=total_input,
        output_tokens=output_tokens,
        cache_read_tokens=cache_read,
        cache_creation_tokens=cache_creation,
        total_cost_usd=data.get("total_cost_usd", 0.0),
        wall_time_ms=data.get("duration_ms", 0.0),
        tool_calls=0,
        num_turns=data.get("num_turns", 0),
        raw_response=data.get("result", ""),
        raw_json=data,
    )


def _parse_gemini_result(data: dict, raw: str, model: str | None) -> CLIResult:
    """Read the JSON output of Gemini CLI and add up the counts of all models.

    ``prompt`` is the total number of tokens sent and is reported as input. ``input``
    excludes cached tokens and is used for the cost.
    """
    stats = data.get("stats", {})

    prompt_tokens = 0
    billed_input = 0
    output_tokens = 0
    cached = 0
    wall_time_ms = 0.0
    detected_model = model or ""
    models = stats.get("models", {})
    if models:
        for model_name, model_stats in models.items():
            if not detected_model:
                detected_model = model_name
            tokens = model_stats.get("tokens", {})
            prompt_tokens += tokens.get("prompt", tokens.get("input", 0))
            billed_input += tokens.get("input", 0)
            output_tokens += tokens.get("candidates", 0)
            cached += tokens.get("cached", 0)
            api = model_stats.get("api", {})
            wall_time_ms += api.get("totalLatencyMs", 0)
    else:
        # Some output formats have no breakdown per model.
        prompt_tokens = stats.get("input_tokens", 0)
        billed_input = prompt_tokens
        output_tokens = stats.get("output_tokens", 0)
        cached = stats.get("cached", 0)
        wall_time_ms = stats.get("duration_ms", 0.0)

    cost = compute_cost(detected_model or "gemini-2.5-flash", billed_input, output_tokens, cached)

    tools_stats = stats.get("tools", {})
    tool_calls = tools_stats.get("totalCalls", 0) if isinstance(tools_stats, dict) else 0

    return CLIResult(
        provider="gemini",
        model=detected_model,
        input_tokens=prompt_tokens,
        output_tokens=output_tokens,
        cache_read_tokens=cached,
        total_cost_usd=cost,
        wall_time_ms=wall_time_ms,
        tool_calls=tool_calls,
        num_turns=0,
        raw_response=data.get("response", ""),
        raw_json=data,
    )


def _parse_opencode_result(stdout: str, model: str | None) -> CLIResult:
    """Read the JSON lines of OpenCode.

    Each ``step_finish`` event contains the tokens and the cost of a step, and each
    ``text`` event a part of the response.
    """
    events: list[dict] = []
    for line in stdout.splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            events.append(json.loads(line))
        except json.JSONDecodeError:
            continue

    # `input` excludes cached tokens. The reported input includes them, the cost does not.
    billed_input = 0
    output_tokens = 0
    cache_read = 0
    cache_write = 0
    cost_usd = 0.0
    for event in events:
        if event.get("type") == "step_finish":
            part = event.get("part", {})
            tokens = part.get("tokens", {})
            billed_input += tokens.get("input", 0)
            output_tokens += tokens.get("output", 0)
            cache = tokens.get("cache", {})
            cache_read += cache.get("read", 0)
            cache_write += cache.get("write", 0)
            cost_usd += part.get("cost", 0.0)

    raw_response = ""
    for event in events:
        if event.get("type") == "text":
            part = event.get("part", {})
            text = part.get("text", "")
            if text:
                raw_response += text

    total_content = billed_input + cache_read

    if cost_usd == 0.0 and total_content > 0:
        cost_usd = compute_cost(model or "default", billed_input, output_tokens, cache_read)

    return CLIResult(
        provider="opencode",
        model=model or "",
        input_tokens=total_content,
        output_tokens=output_tokens,
        cache_read_tokens=cache_read,
        cache_creation_tokens=cache_write,
        total_cost_usd=cost_usd,
        raw_response=raw_response,
        raw_json={"events": events},
    )


def _parse_codex_result(stdout: str, model: str | None = None) -> CLIResult:
    """Read the JSON lines of Codex.

    The ``turn.completed`` event contains the usage. The last ``item.completed`` event with
    an ``agent_message`` contains the response.
    """
    events: list[dict] = []
    for line in stdout.splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            events.append(json.loads(line))
        except json.JSONDecodeError:
            continue

    input_tokens = 0
    output_tokens = 0
    cache_read_tokens = 0
    usage_event: dict = {}
    for event in events:
        if event.get("type") == "turn.completed":
            usage_event = event.get("usage", {})
            input_tokens = usage_event.get("input_tokens", 0)
            output_tokens = usage_event.get("output_tokens", 0)
            cache_read_tokens = usage_event.get("cached_input_tokens", 0)
            break

    raw_response = ""
    for event in reversed(events):
        if event.get("type") == "item.completed":
            details = event.get("details", {})
            if details.get("type") == "agent_message":
                content_list = details.get("content", [])
                texts = [
                    c.get("text", "")
                    for c in content_list
                    if isinstance(c, dict) and c.get("type") == "output_text"
                ]
                raw_response = "\n".join(texts)
                break

    model = model or "gpt-5.1-codex"
    # input_tokens includes the cached tokens, which have their own price.
    uncached_tokens = max(0, input_tokens - cache_read_tokens)
    cost = compute_cost(model, uncached_tokens, output_tokens, cache_read_tokens)

    return CLIResult(
        provider="codex",
        model=model,
        input_tokens=input_tokens,
        output_tokens=output_tokens,
        cache_read_tokens=cache_read_tokens,
        total_cost_usd=cost,
        raw_response=raw_response,
        raw_json={"events": events, "usage": usage_event},
    )

"""Rules from TOML files that filter the output of commands.

A project defines rules in ``.gotcontext.toml`` and a user in ``~/.config/gotcontext/filters.toml``.
The first rule whose pattern matches the command is used. ``CLIOutputOptimizer`` applies it to the
result of the built-in strategy.

A rule can use these stages, which are applied in this order:

1. ``strip_ansi`` removes ANSI escape codes.
2. ``strip_lines_matching`` removes the lines that match a regular expression.
3. ``keep_lines_matching`` removes the lines that match no regular expression.
4. ``truncate_lines_at`` cuts each line after N characters.
5. ``head_lines`` keeps the first N lines.
6. ``tail_lines`` keeps the last N lines.
7. ``max_lines`` keeps the first and the last N / 2 lines with a marker between them.
8. ``on_empty`` is returned if nothing remains.
"""

from __future__ import annotations

import logging
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional

try:
    import tomllib
except ImportError:
    try:
        import tomli as tomllib  # type: ignore[no-redef]
    except ImportError:
        tomllib = None  # type: ignore[assignment]

logger = logging.getLogger(__name__)

# CSI sequences, OSC sequences and carriage returns.
_ANSI_RE = re.compile(r"\x1b\[[0-9;]*[a-zA-Z]|\x1b\].*?\x07|\r")


@dataclass
class FilterRule:
    """A filter rule. A stage with an empty value or 0 is not applied."""

    name: str
    description: str = ""
    match_command: str = ""

    strip_ansi: bool = False
    strip_lines_matching: List[str] = field(default_factory=list)
    keep_lines_matching: List[str] = field(default_factory=list)
    truncate_lines_at: int = 0
    head_lines: int = 0
    tail_lines: int = 0
    max_lines: int = 0
    on_empty: str = ""

    def matches(self, command_hint: str) -> bool:
        """Tell whether the rule applies to a command.

        An invalid regular expression in ``match_command`` is compared as plain text.
        """
        if not self.match_command:
            return False
        try:
            return bool(re.search(self.match_command, command_hint, re.IGNORECASE))
        except re.error:
            return self.match_command.lower() in command_hint.lower()

    def apply(self, text: str) -> str:
        """Return the text after all stages.

        A stage with an invalid regular expression is skipped.
        """
        lines = text.splitlines()

        if self.strip_ansi:
            lines = [_ANSI_RE.sub("", line) for line in lines]

        if self.strip_lines_matching:
            try:
                compiled = [re.compile(p) for p in self.strip_lines_matching]
                lines = [line for line in lines if not any(r.search(line) for r in compiled)]
            except re.error:
                pass

        if self.keep_lines_matching:
            try:
                compiled = [re.compile(p) for p in self.keep_lines_matching]
                lines = [line for line in lines if any(r.search(line) for r in compiled)]
            except re.error:
                pass

        if self.truncate_lines_at > 0:
            lines = [line[: self.truncate_lines_at] for line in lines]

        if self.head_lines > 0 and len(lines) > self.head_lines:
            lines = lines[: self.head_lines]

        if self.tail_lines > 0 and len(lines) > self.tail_lines:
            lines = lines[-self.tail_lines :]

        if self.max_lines > 0 and len(lines) > self.max_lines:
            half = self.max_lines // 2
            head = lines[:half]
            tail = lines[-half:] if half > 0 else []
            gap = len(lines) - len(head) - len(tail)
            lines = head + [f"... ({gap} lines omitted) ..."] + tail

        result = "\n".join(lines)

        if not result.strip() and self.on_empty:
            return self.on_empty

        return result


@dataclass
class InlineTest:
    """A test of a filter rule from the ``tests`` section of the file."""

    name: str
    rule_name: str
    input_text: str
    expected: str


@dataclass
class FilterRuleSet:
    """The rules and tests of one TOML file."""

    rules: Dict[str, FilterRule] = field(default_factory=dict)
    tests: List[InlineTest] = field(default_factory=list)
    source_file: str = ""

    def find_matching_rule(self, command_hint: str) -> Optional[FilterRule]:
        """Return the first rule that applies to the command, or None."""
        for rule in self.rules.values():
            if rule.matches(command_hint):
                return rule
        return None


class FilterRuleEngine:
    """Loads the filter rules of a project and a user and applies them."""

    def __init__(self) -> None:
        self._project_rules: Optional[FilterRuleSet] = None
        self._user_rules: Optional[FilterRuleSet] = None

    def load_project_rules(self, project_dir: str) -> FilterRuleSet:
        """Load ``.gotcontext.toml`` from a directory.

        If this file does not exist, ``.token-saver.toml`` is loaded.
        """
        path = Path(project_dir) / ".gotcontext.toml"
        if not path.exists():
            path = Path(project_dir) / ".token-saver.toml"
        self._project_rules = self._load_file(str(path)) if path.exists() else FilterRuleSet()
        return self._project_rules

    def load_user_rules(self) -> FilterRuleSet:
        """Load ``~/.config/gotcontext/filters.toml``."""
        path = Path.home() / ".config" / "gotcontext" / "filters.toml"
        self._user_rules = self._load_file(str(path)) if path.exists() else FilterRuleSet()
        return self._user_rules

    def find_rule(self, command_hint: str) -> Optional[FilterRule]:
        """Return the first rule that applies to the command. Project rules take precedence."""
        if self._project_rules:
            rule = self._project_rules.find_matching_rule(command_hint)
            if rule:
                return rule
        if self._user_rules:
            rule = self._user_rules.find_matching_rule(command_hint)
            if rule:
                return rule
        return None

    def apply(self, text: str, command_hint: str) -> Optional[str]:
        """Return the filtered text, or None if no rule applies to the command."""
        rule = self.find_rule(command_hint)
        if rule is None:
            return None
        return rule.apply(text)

    def verify_tests(self, rule_set: Optional[FilterRuleSet] = None) -> List[Dict[str, Any]]:
        """Run the tests of a rule set, or of all loaded rule sets, and return their results."""
        results = []
        sets = [rule_set] if rule_set else [self._project_rules, self._user_rules]

        for rs in sets:
            if rs is None:
                continue
            for test in rs.tests:
                rule = rs.rules.get(test.rule_name)
                if rule is None:
                    results.append(
                        {
                            "name": test.name,
                            "rule": test.rule_name,
                            "passed": False,
                            "error": f"Rule '{test.rule_name}' not found",
                        }
                    )
                    continue

                actual = rule.apply(test.input_text)
                passed = actual.strip() == test.expected.strip()
                result: Dict[str, Any] = {
                    "name": test.name,
                    "rule": test.rule_name,
                    "passed": passed,
                }
                if not passed:
                    result["expected"] = test.expected
                    result["actual"] = actual
                results.append(result)

        return results

    @staticmethod
    def _load_file(path: str) -> FilterRuleSet:
        """Read a TOML file. Rules with a value of the wrong type are logged and left out."""
        if tomllib is None:
            return FilterRuleSet(source_file=path)

        file_path = Path(path)
        if not file_path.exists():
            return FilterRuleSet(source_file=path)

        try:
            data = tomllib.loads(file_path.read_text(encoding="utf-8"))
        except (OSError, ValueError) as exc:
            logger.warning("Filter rules in %s are not used: %s", path, exc)
            return FilterRuleSet(source_file=path)

        rule_set = FilterRuleSet(source_file=path)

        filters = data.get("filters", {})
        if not isinstance(filters, dict):
            return rule_set
        for name, cfg in filters.items():
            if not isinstance(cfg, dict):
                continue
            rule = FilterRule(
                name=name,
                description=cfg.get("description", ""),
                match_command=cfg.get("match_command", ""),
                strip_ansi=cfg.get("strip_ansi", False),
                strip_lines_matching=cfg.get("strip_lines_matching", []),
                keep_lines_matching=cfg.get("keep_lines_matching", []),
                truncate_lines_at=cfg.get("truncate_lines_at", 0),
                head_lines=cfg.get("head_lines", 0),
                tail_lines=cfg.get("tail_lines", 0),
                max_lines=cfg.get("max_lines", 0),
                on_empty=cfg.get("on_empty", ""),
            )
            if (
                isinstance(rule.match_command, str)
                and isinstance(rule.on_empty, str)
                and isinstance(rule.strip_ansi, bool)
                and all(
                    type(n) is int and n >= 0
                    for n in (
                        rule.truncate_lines_at,
                        rule.head_lines,
                        rule.tail_lines,
                        rule.max_lines,
                    )
                )
                and all(
                    isinstance(patterns, list) and all(isinstance(p, str) for p in patterns)
                    for patterns in (rule.strip_lines_matching, rule.keep_lines_matching)
                )
            ):
                rule_set.rules[name] = rule
                for pattern in rule.strip_lines_matching + rule.keep_lines_matching:
                    try:
                        re.compile(pattern)
                    except re.error as exc:
                        logger.warning(
                            "Filter rule '%s' in %s skips a stage: %r is not a valid regular "
                            "expression (%s)",
                            name,
                            path,
                            pattern,
                            exc,
                        )
            else:
                logger.warning(
                    "Filter rule '%s' in %s is not used: a value has the wrong type", name, path
                )

        tests_section = data.get("tests", {})
        if not isinstance(tests_section, dict):
            return rule_set
        for rule_name, test_list in tests_section.items():
            if not isinstance(test_list, list):
                continue
            for test_cfg in test_list:
                if not isinstance(test_cfg, dict):
                    continue
                inline_test = InlineTest(
                    name=test_cfg.get("name", "unnamed"),
                    rule_name=rule_name,
                    input_text=test_cfg.get("input", ""),
                    expected=test_cfg.get("expected", ""),
                )
                rule_set.tests.append(inline_test)

        return rule_set

    @staticmethod
    def get_project_config_path(project_dir: str) -> str:
        """Return the path of the filter rules of a project."""
        return str(Path(project_dir) / ".gotcontext.toml")

    @staticmethod
    def get_user_config_path() -> str:
        """Return the path of the filter rules of the user."""
        return str(Path.home() / ".config" / "gotcontext" / "filters.toml")

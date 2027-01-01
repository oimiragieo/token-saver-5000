# Filter rules for command output

This page describes the rules that shorten the output of your own commands. It is for developers whose agents pass build, test or deployment output to `filter_cli_output`. The same filters are available in Python as `CLIOutputOptimizer`.

The server includes filters for Git, tests, package installation, linters, JSON, Docker and other common output. Add a rule when a command needs different treatment. Rules transform text. They cannot run commands.

## Configuration files

| Priority | File | Scope |
| --- | --- | --- |
| 1 | `.gotcontext.toml` in the working directory of the server | One project |
| 2 | `.token-saver.toml` in the working directory, when `.gotcontext.toml` does not exist | One project |
| 3 | `~/.config/gotcontext/filters.toml` | One user |

The files are read at each call, so a restart is not necessary. Only the first rule that matches is used. Project rules are checked before user rules, in the order of the file.

## Define a rule

Each rule is a TOML table with the name `filters.<rule name>`:

```toml
[filters.terraform-plan]
description = "Keep the changes and the summary of terraform plan"
match_command = "^terraform plan"
strip_ansi = true
strip_lines_matching = [": Refreshing state\\.\\.\\.", "^\\s*$"]
truncate_lines_at = 200
max_lines = 120
on_empty = "No output remains after filtering."
```

Then pass the command in `command_hint`:

```json
{
  "name": "filter_cli_output",
  "arguments": {
    "text": "aws_vpc.main: Refreshing state... [id=vpc-0]\n\nPlan: 1 to add, 0 to change, 0 to destroy.",
    "command_hint": "terraform plan -out plan"
  }
}
```

The result contains `filtered_text` with the value `Plan: 1 to add, 0 to change, 0 to destroy.` In `strategy_applied`, the suffix `+user_rules` shows that a rule changed the text.

`match_command` is a regular expression without case sensitivity. It is compared with `command_hint`. Without a hint, it is compared with the detected type: `git_diff`, `git_status`, `test_output`, `install_output`, `lint_output`, `json_output`, `ansi_output`, `progress_output`, `tree_output`, `log_output`, `docker_output` or `unknown`.

## Fields

The fields are applied in this order, after the built-in filter for the detected type:

| Order | Field | Type | Effect |
| --- | --- | --- | --- |
| 1 | `strip_ansi` | Boolean | Removes color and control sequences |
| 2 | `strip_lines_matching` | List of regular expressions | Removes lines that match one of them |
| 3 | `keep_lines_matching` | List of regular expressions | Keeps only lines that match one of them |
| 4 | `truncate_lines_at` | Integer | Maximum number of characters in a line |
| 5 | `head_lines` | Integer | Keeps the first lines |
| 6 | `tail_lines` | Integer | Keeps the last lines |
| 7 | `max_lines` | Integer | Keeps the beginning and the end, with a line that states how many lines are omitted |
| 8 | `on_empty` | String | Text to return when nothing remains |

All fields are optional. The value `0` disables a numeric field.

## Test a rule

Add examples next to the rule:

```toml
[[tests.terraform-plan]]
name = "removes refresh messages"
input = """
aws_vpc.main: Refreshing state... [id=vpc-0]
Plan: 1 to add, 0 to change, 0 to destroy."""
expected = "Plan: 1 to add, 0 to change, 0 to destroy."
```

Run them from a source checkout:

```python
from src.filter_rules import FilterRuleEngine

engine = FilterRuleEngine()
engine.load_project_rules(".")
for result in engine.verify_tests():
    print(result)
```

## Limits

- The server does not report errors in a configuration file. An invalid file is ignored, a rule with a value of the wrong type is ignored, and a stage with an invalid regular expression is skipped. Use the tests to confirm that a rule works.
- Filtering removes information. The server keeps recent originals in memory, where `manage_context` can return them with the `tool_key` of the result. When filtering removes at least 80% of the text, the result also contains an `entry_id`, and `get_original_output` can return the original after a restart. See [limits](../deployment/DEPLOYMENT.md#limits).
- Keep failure messages when you write rules for tests and linters. A pattern that is too general can hide the cause of a failure.
- If a program with the name `rtk` is on the `PATH` of the server, the server passes output of more than 500 characters to it, unless a rule matches. Remove the program from the `PATH` to use only the built-in filters.
- Use regular expressions that you trust. The server does not limit their running time.

## Related pages

- [Tools reference](MCP_TOOLS_GUIDE.md)
- [MCP proxy](../reference/PROXY.md), which shortens the results of other MCP servers

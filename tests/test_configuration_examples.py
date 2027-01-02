"""The example settings must describe what the server does without them."""

from __future__ import annotations

import os
import re
import subprocess
import sys
from pathlib import Path

from scripts.audit_env_example import collect_src_env_vars

ROOT = Path(__file__).resolve().parents[1]
LINES = (ROOT / ".env.example").read_text(encoding="utf-8").splitlines()
EXAMPLES = dict(line[1:].split("=", 1) for line in LINES if re.match(r"#[A-Z_]+=", line))


def test_every_example_setting_is_read():
    assert not set(EXAMPLES) - collect_src_env_vars()


def test_an_unchanged_copy_sets_nothing():
    """The container image has other defaults, which "docker run --env-file" would replace."""
    assert EXAMPLES
    assert [line for line in LINES if line and not line.startswith("#")] == []


def test_example_values_and_empty_values_are_the_defaults():
    code = (
        "import json, src.constants as c, src.http_server as h;"
        "print(json.dumps({k: v for m in (c, h) for k, v in vars(m).items()"
        " if k.isupper() and isinstance(v, (int, float, str, bool))}))"
    )
    clean = {key: value for key, value in os.environ.items() if key not in EXAMPLES}
    run = [
        subprocess.run(
            [sys.executable, "-c", code], cwd=ROOT, env=env, capture_output=True, check=True
        ).stdout
        for env in (clean, {**clean, **EXAMPLES}, {**clean, **dict.fromkeys(EXAMPLES, "")})
    ]
    assert run[0] == run[1] == run[2]

"""The example settings must describe what the server does without them."""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

from scripts.audit_env_example import collect_src_env_vars

ROOT = Path(__file__).resolve().parents[1]
EXAMPLES = dict(
    line.split("=", 1)
    for line in (ROOT / ".env.example").read_text(encoding="utf-8").splitlines()
    if "=" in line and not line.startswith("#")
)


def test_every_example_setting_is_read():
    assert not set(EXAMPLES) - collect_src_env_vars()


def test_example_values_do_not_change_the_constants():
    """Copying the file must not loosen a limit."""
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
        for env in (clean, {**clean, **EXAMPLES})
    ]
    assert run[0] == run[1]

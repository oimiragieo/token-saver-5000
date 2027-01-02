#!/usr/bin/env python3
"""Check that the ``claude.md`` index of each code directory is up to date.

Generates the indexes again and compares them with the Git index. Other local changes do not
affect the result. The exit code is 1 if an index differs.

Usage:
    python scripts/check_claude_folder_guides_sync.py
"""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
GENERATOR = REPO_ROOT / "scripts" / "generate_claude_folder_guides.py"


def iter_guide_paths() -> list[Path]:
    out: list[Path] = []
    for sub in ("src", "tests", "scripts"):
        base = REPO_ROOT / sub
        if not base.is_dir():
            continue
        for p in base.rglob("claude.md"):
            if ".egg-info" in p.parts:
                continue
            out.append(p)
    return sorted(out)


def main() -> int:
    gen = subprocess.run([sys.executable, str(GENERATOR)], cwd=REPO_ROOT, check=False)
    if gen.returncode != 0:
        return gen.returncode

    paths = [p.relative_to(REPO_ROOT).as_posix() for p in iter_guide_paths()]
    if not paths:
        print("No claude.md files found.", file=sys.stderr)
        return 1

    diff = subprocess.run(
        ["git", "diff", "--exit-code", "--", *paths],
        cwd=REPO_ROOT,
        check=False,
    )
    if diff.returncode != 0:
        print(
            "\nThe claude.md indexes are out of date.\n"
            "Run python scripts/generate_claude_folder_guides.py and commit the changed files.\n",
            file=sys.stderr,
        )
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

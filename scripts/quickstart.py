#!/usr/bin/env python3
"""Set up a source checkout for development.

Installs the requirements and the package into the current Python environment, verifies the
installation, runs the functional tests and runs the compression example. The embedding model is
downloaded on first use. Activate a virtual environment first.

Usage:
    python scripts/quickstart.py
    python scripts/quickstart.py --skip-install

The script stops at the first step that fails and returns its exit status.
"""

import argparse
import subprocess
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
MIN_PYTHON = (3, 10)

INSTALL_STEP = (
    "Install the requirements and the package",
    ["-m", "pip", "install", "-r", "requirements.txt", "-e", "."],
)
STEPS = [
    ("Verify the installation", ["scripts/check_setup.py"]),
    (
        "Run the functional tests",
        ["-m", "pytest", "-q", "-o", "addopts=", "tests/test_functional.py"],
    ),
    ("Run the compression example", ["examples/example_usage.py"]),
]

NEXT_STEPS = """
Setup complete.

Connect a client:     token-saver-install-mcp --help
Start the server:     gotcontext-mcp
Run all tests:        python -m pytest tests
Setup guide:          docs/getting-started/GETTING_STARTED.md
Troubleshooting:      docs/guides/TROUBLESHOOTING.md"""


def main() -> int:
    parser = argparse.ArgumentParser(description="Set up a source checkout for development")
    parser.add_argument(
        "--skip-install", action="store_true", help="Use the packages that are already installed"
    )
    args = parser.parse_args()

    if sys.version_info < MIN_PYTHON:
        print(f"Python {MIN_PYTHON[0]}.{MIN_PYTHON[1]} or later is required.")
        return 1

    steps = STEPS if args.skip_install else [INSTALL_STEP, *STEPS]
    for number, (name, command) in enumerate(steps, 1):
        print(f"\n[{number}/{len(steps)}] {name}", flush=True)
        status = subprocess.run([sys.executable, *command], cwd=REPO_ROOT, check=False).returncode
        if status != 0:
            print(f"\nStep {number} failed with exit status {status}.")
            return status

    print(NEXT_STEPS)
    return 0


if __name__ == "__main__":
    sys.exit(main())

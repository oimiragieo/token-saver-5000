#!/usr/bin/env bash
# Run the same installer as token-saver-install-mcp from a source checkout.
set -eu

if [[ ! -f src/mcp_install.py ]]; then
    echo "Run this script from the token-saver-5000 repository root." >&2
    exit 1
fi

for python in python python3; do
    if command -v "$python" >/dev/null && "$python" -c 'import sys; sys.exit(not (3, 10) <= sys.version_info[:2] < (3, 15))'; then
        exec "$python" -m src.mcp_install "$@"
    fi
done
echo "Python 3.10 through 3.14 is required." >&2
exit 1

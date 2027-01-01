#!/usr/bin/env python3
"""Run the MCP proxy from a source checkout.

Equivalent to the installed commands ``gotcontext-proxy`` and ``token-saver-proxy``.

Usage:
    python scripts/token_saver_proxy.py [options] [--] command [arguments ...]
    python scripts/token_saver_proxy.py --help
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.proxy_cli import main

if __name__ == "__main__":
    sys.exit(main())

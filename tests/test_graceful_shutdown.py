"""The server saves its state and ends when it receives a stop signal."""

from __future__ import annotations

import json
import os
import signal
import socket
import subprocess
import sys
import time

import pytest

INITIALIZE = {
    "jsonrpc": "2.0",
    "id": 1,
    "method": "initialize",
    "params": {
        "protocolVersion": "2025-06-18",
        "capabilities": {},
        "clientInfo": {"name": "test", "version": "1"},
    },
}


@pytest.mark.skipif(os.name == "nt", reason="Windows cannot send these signals to a process")
@pytest.mark.parametrize("stop_signal", [signal.SIGTERM, signal.SIGINT])
@pytest.mark.parametrize("health_port", [None, "free", "in use"])
def test_stdio_server_saves_its_state_and_ends(tmp_path, stop_signal, health_port):
    occupied = socket.create_server(("127.0.0.1", 0))
    env = {
        **os.environ,
        "GOTCONTEXT_DATA_DIR": str(tmp_path),
        "HTTP_ENABLED": "true" if health_port else "false",
        "HTTP_PORT": str(occupied.getsockname()[1]) if health_port == "in use" else "0",
    }
    with open(tmp_path / "stderr.log", "w+", encoding="utf-8") as log:
        process = subprocess.Popen(
            [sys.executable, "-m", "src"],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=log,
            env=env,
            text=True,
        )
        try:
            process.stdin.write(json.dumps(INITIALIZE) + "\n")
            process.stdin.flush()
            assert json.loads(process.stdout.readline())["id"] == 1

            # The client keeps standard input open, as it does when a container is stopped.
            process.send_signal(stop_signal)
            started = time.monotonic()
            assert process.wait(timeout=10) == 0
            assert time.monotonic() - started < 5
        finally:
            process.kill()
            process.communicate()
            occupied.close()
        log.seek(0)
        output = log.read()
    assert "state_persisted" in output
    assert "Traceback" not in output
    assert ("The HTTP server stopped with an error" in output) == (health_port == "in use")
    assert all(json.loads(line)["level"] for line in output.splitlines())

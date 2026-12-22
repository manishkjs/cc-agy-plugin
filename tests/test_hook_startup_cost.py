"""Hooks run on every prompt and tool call, so they must not load the worker or HTTP stack."""

from __future__ import annotations

from http.server import BaseHTTPRequestHandler, HTTPServer
import json
import os
from pathlib import Path
import subprocess
import sys
import threading
import urllib.error

import pytest

from server import regions
from server.metadata_http import read_metadata_text

REPO_ROOT = Path(__file__).resolve().parent.parent
_HEAVY_MODULES = ("asyncio", "server.agy_runner", "server.genai_ask", "server.jobs", "urllib.request")


@pytest.mark.parametrize("script", ["user_prompt_submit", "post_tool_ledger", "provenance_check"])
def test_hook_does_not_import_heavy_modules(script: str, tmp_path: Path) -> None:
    probe = (
        "import json, runpy, sys\n"
        "try:\n"
        "    runpy.run_path(sys.argv[1], run_name='__main__')\n"
        "except SystemExit:\n"
        "    pass\n"
        f"loaded = [name for name in {_HEAVY_MODULES!r} if name in sys.modules]\n"
        "print(json.dumps(loaded), file=sys.stderr)\n"
    )
    payload = {"prompt": "Fix the bug in src/app.py", "tool_name": "mcp__vertex__doctor", "cwd": str(tmp_path)}

    result = subprocess.run(
        [sys.executable, "-c", probe, str(REPO_ROOT / "scripts" / f"{script}.py")],
        input=json.dumps(payload),
        capture_output=True,
        text=True,
        env={**os.environ, "CC_AGY_DATA_DIR": str(tmp_path / "data")},
        check=True,
        timeout=60,
    )

    assert json.loads(result.stderr.strip().splitlines()[-1]) == []


def test_installer_and_docs_name_the_real_balanced_escalation_model() -> None:
    model = regions.DEFAULT_ESCALATION_MODEL
    for rel in ("scripts/quickstart.sh", "server/install.py", "commands/setup.md", ".claude-plugin/plugin.json"):
        lines = [
            line
            for line in (REPO_ROOT / rel).read_text(encoding="utf-8").splitlines()
            if "escalates to" in line or "retry escalation to" in line
        ]
        assert lines, rel
        assert all(model in line for line in lines), rel


def test_metadata_request_sends_flavor_header_and_rejects_redirects() -> None:
    flavors: list[str | None] = []

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self) -> None:
            flavors.append(self.headers.get("Metadata-Flavor"))
            if self.path == "/redirect":
                self.send_response(302)
                self.send_header("Location", "/token")
                self.end_headers()
                return
            self.send_response(200)
            self.end_headers()
            self.wfile.write(b" token-body \n")

        def log_message(self, format: str, *args: object) -> None:
            del format, args

    server = HTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    base_url = f"http://127.0.0.1:{server.server_port}"
    try:
        assert read_metadata_text(f"{base_url}/token", timeout=5) == "token-body"
        with pytest.raises(urllib.error.HTTPError, match="redirect rejected"):
            read_metadata_text(f"{base_url}/redirect", timeout=5)
    finally:
        server.shutdown()
        server.server_close()

    assert flavors == ["Google", "Google"]

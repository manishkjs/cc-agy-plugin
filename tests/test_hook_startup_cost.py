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


@pytest.mark.parametrize(
    ("script", "tool_name", "extra_env", "expected_loaded"),
    [
        ("user_prompt_submit", "mcp__vertex__doctor", {}, ()),
        ("pre_tool_guard", "Edit", {"CC_AGY_STRICT_MODE": "true"}, ("server.guard_session_state",)),
        ("post_tool_ledger", "mcp__vertex__doctor", {}, ()),
        ("provenance_check", "mcp__vertex__doctor", {}, ()),
    ],
)
def test_hook_does_not_import_heavy_modules(
    script: str,
    tool_name: str,
    extra_env: dict[str, str],
    expected_loaded: tuple[str, ...],
    tmp_path: Path,
) -> None:
    probe = (
        "import json, runpy, sys\n"
        "try:\n"
        "    runpy.run_path(sys.argv[1], run_name='__main__')\n"
        "except SystemExit:\n"
        "    pass\n"
        f"heavy = [name for name in {_HEAVY_MODULES!r} if name in sys.modules]\n"
        f"seen = [name for name in {expected_loaded!r} if name in sys.modules]\n"
        "print(json.dumps({'heavy': heavy, 'seen': seen}), file=sys.stderr)\n"
    )
    payload = {
        "prompt": "Fix the bug in src/app.py",
        "tool_name": tool_name,
        "tool_input": {"file_path": "src/app.py"},
        "cwd": str(tmp_path),
    }

    result = subprocess.run(
        [sys.executable, "-c", probe, str(REPO_ROOT / "scripts" / f"{script}.py")],
        input=json.dumps(payload),
        capture_output=True,
        text=True,
        env={**os.environ, "CC_AGY_DATA_DIR": str(tmp_path / "data"), **extra_env},
        check=True,
        timeout=60,
    )

    report = json.loads(result.stderr.strip().splitlines()[-1])
    assert report["heavy"] == []
    assert report["seen"] == list(expected_loaded)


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


def test_host_installers_back_up_existing_custom_skill_before_replacing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from server import install

    cases = [
        ("cursor", lambda d: install.install_cursor(cursor_config_dir=d, auth_mode="api_key"), "skills/cc-agy-plugin/SKILL.md"),
        (
            "codex",
            lambda d: install.install_codex(
                name="agy",
                profile="balanced",
                auth_mode="api_key",
                project=None,
                location=None,
                dry_run=False,
                codex_home=d,
            ),
            "skills/cc-agy-plugin/SKILL.md",
        ),
        ("agy", lambda d: install.install_agy(agy_config_dir=d, auth_mode="api_key"), "skills/cc-agy-plugin/SKILL.md"),
    ]
    for host, runner, rel_skill in cases:
        cfg_dir = tmp_path / host
        first = runner(cfg_dir)
        assert first["status"] == "installed", host
        assert "skill_backup_path" not in first, host
        assert "plugin_backup_paths" not in first, host

        # Reinstalling with no changes stays unchanged and writes no extra backups.
        second = runner(cfg_dir)
        assert second["status"] == "unchanged", host
        assert "skill_backup_path" not in second, host

        # Modifying only SKILL.md (including CRLF bytes) backs up exact bytes and reports installed.
        skill_path = cfg_dir / rel_skill
        skill_path.write_bytes(b"my custom skill\r\n")
        third = runner(cfg_dir)
        assert third["status"] == "installed", host
        backup = third.get("skill_backup_path")
        assert backup, host
        assert Path(backup).read_bytes() == b"my custom skill\r\n"
        assert skill_path.read_bytes() != b"my custom skill\r\n"

    # Antigravity also backs up its plugin-local skill and reports installed when modified.
    agy_dir = tmp_path / "agy"
    plugin_skill = agy_dir / "plugins" / "cc-agy-plugin" / "skills" / "vertex" / "SKILL.md"
    plugin_skill.write_bytes(b"custom plugin skill\r\n")
    agy_reinstall = install.install_agy(agy_config_dir=agy_dir, auth_mode="api_key")
    assert agy_reinstall["status"] == "installed"
    plugin_backups = agy_reinstall.get("plugin_backup_paths") or []
    assert any(Path(bp).read_bytes() == b"custom plugin skill\r\n" for bp in plugin_backups)

    # Codex and Antigravity unlink symlinked SKILL.md instead of clobbering external targets.
    for host, runner in (
        (
            "codex_link",
            lambda d: install.install_codex(
                name="agy",
                profile="balanced",
                auth_mode="api_key",
                project=None,
                location=None,
                dry_run=False,
                codex_home=d,
            ),
        ),
        ("agy_link", lambda d: install.install_agy(agy_config_dir=d, auth_mode="api_key")),
    ):
        cfg_dir = tmp_path / host
        ext_target = tmp_path / f"{host}_external.md"
        ext_target.write_bytes(b"external dotfile\r\n")
        link_path = cfg_dir / "skills" / "cc-agy-plugin" / "SKILL.md"
        link_path.parent.mkdir(parents=True, exist_ok=True)
        link_path.symlink_to(ext_target)
        res = runner(cfg_dir)
        assert res["status"] == "installed", host
        assert not link_path.is_symlink(), host
        assert ext_target.read_bytes() == b"external dotfile\r\n", host
        assert Path(res["skill_backup_path"]).read_bytes() == b"external dotfile\r\n", host

    # Simulated Windows text-mode os.fdopen must not cause repeated backups on unchanged reinstalls.
    win_agy = tmp_path / "win_agy"
    orig_fdopen = os.fdopen

    def _win_fdopen(fd: int, mode: str = "r", *args: object, **kwargs: object) -> object:
        if "b" not in mode and "newline" not in kwargs:
            kwargs["newline"] = "\r\n"
        return orig_fdopen(fd, mode, *args, **kwargs)  # type: ignore[arg-type]

    monkeypatch.setattr(os, "fdopen", _win_fdopen)
    first_win = install.install_agy(agy_config_dir=win_agy, auth_mode="api_key")
    second_win = install.install_agy(agy_config_dir=win_agy, auth_mode="api_key")
    monkeypatch.undo()
    assert first_win["status"] == "installed"
    assert second_win["status"] == "unchanged"
    assert "plugin_backup_paths" not in second_win

    # Directory symlinks at managed destinations are refused without unlinking the symlink.
    dir_link_cfg = tmp_path / "dir_link_agy"
    target_dir = tmp_path / "notes_dir"
    target_dir.mkdir()
    skill_dir_link = dir_link_cfg / "skills" / "cc-agy-plugin" / "SKILL.md"
    skill_dir_link.parent.mkdir(parents=True, exist_ok=True)
    skill_dir_link.symlink_to(target_dir, target_is_directory=True)
    with pytest.raises(IsADirectoryError):
        install.install_agy(agy_config_dir=dir_link_cfg, auth_mode="api_key")
    assert skill_dir_link.is_symlink()
    assert target_dir.is_dir()

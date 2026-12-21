"""Tests for auth-failure marker tracking, cache invalidation on re-login, and login prompt text."""

from __future__ import annotations

import json
import os
from pathlib import Path
import queue
import subprocess
import sys
import time
from typing import Any

import pytest

from server import agy_acp
from server import agy_cli
from server import agy_login
from server import agy_state

REPO_ROOT = Path(__file__).resolve().parent.parent
EXPECTED_BROWSER_NOTICE = (
    "Checking your Gemini Enterprise sign-in. On a local desktop, a browser window may open "
    "for Google sign-in (waits up to 90 seconds); over SSH or headless Linux, a sign-in link will appear next."
)
_LICENSE_OK = {
    "user_tier": "gcp-ge-plus-tier",
    "tier_display_name": "Gemini Enterprise Plus",
    "project_id": "proj-alpha",
    "region": "global",
}


def _make_fake_agy(
    path: Path,
    *,
    mode: str = "ok",
    models_output: str = "gemini-4-hydrogen-medium  Gemini 4 Hydrogen\n",
    error_text: str = "HTTP 401 Unauthorized: token has been expired or revoked",
) -> Path:
    """Create a lightweight fake external `agy` executable (no network, no real CLI)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    script = f"""#!{sys.executable}
import json
import os
import sys

args = sys.argv[1:]
if "--help" in args:
    print("Antigravity CLI --output-format --mode")
    sys.exit(0)
if "--version" in args:
    print("agy 1.2.3")
    sys.exit(0)
if "models" in args:
    mode_file = os.environ.get("FAKE_AGY_MODE_FILE")
    cur_mode = open(mode_file, encoding="utf-8").read().strip() if mode_file and os.path.exists(mode_file) else {mode!r}
    count_file = os.environ.get("FAKE_AGY_MODELS_COUNT_FILE")
    if count_file:
        prev = int(open(count_file, encoding="utf-8").read().strip()) if os.path.exists(count_file) else 0
        open(count_file, "w", encoding="utf-8").write(str(prev + 1))
    if cur_mode == "auth_error":
        sys.stderr.write({error_text!r} + "\\n")
        sys.exit(1)
    sys.stdout.write({models_output!r})
    sys.exit(0)

_prompt = sys.stdin.read()
mode_file = os.environ.get("FAKE_AGY_MODE_FILE")
cur_mode = open(mode_file, encoding="utf-8").read().strip() if mode_file and os.path.exists(mode_file) else {mode!r}
is_stream = "stream-json" in args

if cur_mode == "auth_error":
    if is_stream:
        print(json.dumps({{"event": "result", "status": "ERROR", "error": {error_text!r}}}))
    else:
        print(json.dumps({{"status": "ERROR", "error": {error_text!r}}}))
    sys.exit(1)

if cur_mode == "quota_error":
    msg = "429 RESOURCE_EXHAUSTED: quota exceeded"
    if is_stream:
        print(json.dumps({{"event": "result", "status": "ERROR", "error": msg}}))
    else:
        print(json.dumps({{"status": "ERROR", "error": msg}}))
    sys.exit(1)

used_model = ""
if "--model" in args:
    used_model = args[args.index("--model") + 1]

if is_stream:
    print(
        json.dumps(
            {{
                "event": "result",
                "status": "OK",
                "response": f"worker-ok:{{used_model}}",
                "conversation_id": "conv-worker-1",
                "num_turns": 1,
                "usage": {{"input_tokens": 10, "output_tokens": 5}},
            }}
        )
    )
else:
    print(
        json.dumps(
            {{
                "status": "OK",
                "response": f"ok:{{used_model}}",
                "conversation_id": "conv-ask-1",
                "num_turns": 1,
                "usage": {{"input_tokens": 10, "output_tokens": 5}},
            }}
        )
    )
sys.exit(0)
"""
    path.write_text(script, encoding="utf-8")
    path.chmod(0o755)
    return path


def _env(home: Path, cfg_dir: Path, agy_bin: Path | None = None, **extra: str) -> dict[str, str]:
    base = {
        "HOME": str(home),
        "PATH": os.environ.get("PATH", "/usr/bin:/bin"),
        "CC_AGY_CLI_CONFIG_DIR": str(cfg_dir),
        "CC_AGY_STATE_DIR": str(home / "agy-state"),
        "CC_AGY_ALLOW_TEST_LICENSE_FETCH": "1",
        "CC_AGY_WORKER_SANDBOX": "off",
        "CC_AGY_MODEL_CATALOG": "0",
        **extra,
    }
    if agy_bin is not None:
        base["CC_AGY_CLI_BIN"] = str(agy_bin)
    return base


def _write_onboarding(cfg_dir: Path, project: str = "proj-alpha", tier: str = "gcp-ge-plus-tier") -> Path:
    onboarding = cfg_dir / "cache" / "onboarding.json"
    onboarding.parent.mkdir(parents=True, exist_ok=True)
    onboarding.write_text(
        json.dumps(
            {
                "enterpriseOnboardingComplete": True,
                "previousAuthMethod": "gcp",
                "cloudaicompanionProject": project,
                "tierId": tier,
            }
        ),
        encoding="utf-8",
    )
    return onboarding


def _write_valid_token(cfg_dir: Path) -> Path:
    cfg_dir.mkdir(parents=True, exist_ok=True)
    token = cfg_dir / "antigravity-oauth-token"
    token.write_text(
        json.dumps(
            {
                "token": {"access_token": "acc-1", "refresh_token": "ref-1"},
                "auth_method": "gcp",
                "user_tier": "gcp-ge-plus-tier",
                "project_id": "proj-alpha",
            }
        ),
        encoding="utf-8",
    )
    return token


# --- Auth-failure marker writing & best-effort safety -----------------------------------------


def test_auth_failure_writes_marker_across_worker_ask_and_writer(tmp_path: Path):
    cfg_dir = tmp_path / "cfg"
    fake_agy = _make_fake_agy(tmp_path / "bin" / "agy", mode="auth_error")
    env = _env(tmp_path, cfg_dir, fake_agy, CC_AGY_TOKEN_IN_KEYCHAIN="1")
    marker = agy_cli.auth_failure_marker_path(cfg_dir)

    with pytest.raises(RuntimeError, match="/cc-agy-plugin:login"):
        agy_cli.run_agy_cli_ask({"prompt": "hi", "model": "gemini-4-hydrogen", "env": env})
    assert marker.is_file()
    ts = float(marker.read_text(encoding="utf-8").strip())
    assert ts > 0

    marker.unlink()
    ws = tmp_path / "ws"
    ws.mkdir()
    with pytest.raises(RuntimeError, match="/cc-agy-plugin:login"):
        agy_cli.run_agy_cli_worker(
            {"prompt": "edit", "workspace_dir": str(ws), "model": "gemini-4-hydrogen", "env": env}
        )
    assert marker.is_file()

    marker.unlink()
    with pytest.raises(RuntimeError, match="/cc-agy-plugin:login"):
        agy_cli.run_agy_cli_structured_writer(
            prompt="gen",
            system_instruction="sys",
            model="gemini-4-hydrogen",
            thinking_level="LOW",
            json_schema={"type": "object"},
            env=env,
        )
    assert marker.is_file()


def test_non_auth_error_does_not_write_auth_failure_marker(tmp_path: Path):
    cfg_dir = tmp_path / "cfg"
    fake_agy = _make_fake_agy(tmp_path / "bin" / "agy", mode="quota_error")
    env = _env(tmp_path, cfg_dir, fake_agy)
    marker = agy_cli.auth_failure_marker_path(cfg_dir)

    with pytest.raises(RuntimeError, match="429"):
        agy_cli.run_agy_cli_ask({"prompt": "hi", "model": "gemini-4-hydrogen", "env": env})
    assert not marker.exists()


def test_record_auth_failure_marker_is_best_effort_and_never_raises(tmp_path: Path):
    cfg_dir = tmp_path / "cfg"
    cfg_dir.mkdir()
    # Block cache directory creation by placing a regular file at `<cfg_dir>/cache`.
    (cfg_dir / "cache").write_text("not-a-dir", encoding="utf-8")

    assert agy_cli.record_auth_failure_marker(cfg_dir) is None
    assert agy_cli.clear_auth_failure_marker(cfg_dir) is False


# --- Offline inspector & /login honesty -------------------------------------------------------


def test_keychain_inspector_reports_not_signed_in_when_marker_newer_than_onboarding(tmp_path: Path):
    cfg_dir = tmp_path / "cfg"
    fake_agy = _make_fake_agy(tmp_path / "bin" / "agy", mode="ok")
    onboarding = _write_onboarding(cfg_dir)
    env = _env(tmp_path, cfg_dir, fake_agy, CC_AGY_TOKEN_IN_KEYCHAIN="1")

    before = agy_cli.inspect_agy_cli_offline(env)
    assert before["ok"] is True
    assert before["auth_configured"] is True

    marker = agy_cli.record_auth_failure_marker(cfg_dir)
    assert marker is not None and marker.is_file()

    after = agy_cli.inspect_agy_cli_offline(env)
    assert after["ok"] is False
    assert after["auth_configured"] is False
    assert "rejected the saved sign-in" in (after["error"] or "")

    # If onboarding.json is later updated (newer than the marker), inspector trusts it again.
    newer_ns = marker.stat().st_mtime_ns + 5_000_000_000
    os.utime(onboarding, ns=(newer_ns, newer_ns))
    recovered = agy_cli.inspect_agy_cli_offline(env)
    assert recovered["ok"] is True
    assert recovered["auth_configured"] is True


def test_token_file_inspector_reports_not_signed_in_when_marker_newer_than_token(tmp_path: Path):
    cfg_dir = tmp_path / "cfg"
    fake_agy = _make_fake_agy(tmp_path / "bin" / "agy", mode="ok")
    token_file = _write_valid_token(cfg_dir)
    _write_onboarding(cfg_dir)
    env = _env(tmp_path, cfg_dir, fake_agy, CC_AGY_TOKEN_IN_KEYCHAIN="0")

    assert agy_cli.inspect_agy_cli_offline(env)["auth_configured"] is True

    marker = agy_cli.record_auth_failure_marker(cfg_dir)
    assert marker is not None
    status = agy_cli.inspect_agy_cli_offline(env)
    assert status["auth_configured"] is False
    assert "rejected the saved sign-in" in (status["error"] or "")

    # Refreshing token_file makes it newer than the marker again.
    newer_ns = marker.stat().st_mtime_ns + 5_000_000_000
    os.utime(token_file, ns=(newer_ns, newer_ns))
    assert agy_cli.inspect_agy_cli_offline(env)["auth_configured"] is True


def test_login_skips_already_signed_in_when_marker_is_active(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    cfg_dir = tmp_path / "cfg"
    fake_agy = _make_fake_agy(tmp_path / "bin" / "agy", mode="ok")
    _write_onboarding(cfg_dir)
    agy_cli.record_auth_failure_marker(cfg_dir)
    env = _env(tmp_path, cfg_dir, fake_agy, CC_AGY_TOKEN_IN_KEYCHAIN="1")

    called: list[str] = []

    def _fake_browser(_agy: str, *, env: dict[str, str], timeout_seconds: float) -> tuple[bool, str]:
        called.append("browser")
        agy_login._mark_enterprise_onboarding_complete(cfg_dir, env=env)
        return True, ""

    monkeypatch.setattr(agy_login, "can_use_local_browser_loopback", lambda _env: True)
    monkeypatch.setattr(agy_login, "try_acp_business_browser_login", _fake_browser)

    res = agy_login.start_two_step_login(env)
    assert res == {"ok": True, "signed_in": True, "method": "browser"}
    assert called == ["browser"]
    assert not agy_cli.auth_failure_marker_path(cfg_dir).exists()
    assert agy_cli.inspect_agy_cli_offline(env)["auth_configured"] is True


# --- Clearing the marker on sign-in & successful calls ---------------------------------------


def test_marker_cleared_on_verified_finalize_and_not_on_unverified(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    cfg_dir = tmp_path / "cfg"
    cfg_dir.mkdir(parents=True, exist_ok=True)
    (cfg_dir / "antigravity-oauth-token").write_text(
        json.dumps({"token": {"access_token": "acc"}, "auth_method": "gcp"}), encoding="utf-8"
    )
    marker = agy_cli.record_auth_failure_marker(cfg_dir)
    assert marker is not None and marker.exists()

    # Unverified sign-in (no license) must NOT clear the marker.
    monkeypatch.setattr(agy_login, "fetch_enterprise_licenses", lambda *_a, **_k: [])
    monkeypatch.setattr(agy_login, "self_assign_enterprise_license", lambda *_a, **_k: None)
    bad = agy_login.finalize_enterprise_onboarding(
        cfg_dir,
        tmp_path,
        had_standalone_token_before=True,
        env=_env(tmp_path, cfg_dir, CC_AGY_TOKEN_IN_KEYCHAIN="0"),
    )
    assert bad["verified"] is False
    assert marker.exists()

    # Verified sign-in clears the marker.
    monkeypatch.setattr(agy_login, "fetch_enterprise_licenses", lambda *_a, **_k: [dict(_LICENSE_OK)])
    good = agy_login.finalize_enterprise_onboarding(
        cfg_dir,
        tmp_path,
        had_standalone_token_before=True,
        env=_env(tmp_path, cfg_dir, CC_AGY_TOKEN_IN_KEYCHAIN="0"),
    )
    assert good["verified"] is True
    assert not marker.exists()


def test_marker_cleared_after_any_successful_agy_call(tmp_path: Path):
    cfg_dir = tmp_path / "cfg"
    fake_agy = _make_fake_agy(tmp_path / "bin" / "agy", mode="ok")
    _write_onboarding(cfg_dir)
    env = _env(tmp_path, cfg_dir, fake_agy, CC_AGY_TOKEN_IN_KEYCHAIN="1")
    marker = agy_cli.auth_failure_marker_path(cfg_dir)

    agy_cli.record_auth_failure_marker(cfg_dir)
    assert marker.exists()
    agy_cli.run_agy_cli_ask({"prompt": "hi", "model": "gemini-4-hydrogen", "env": env})
    assert not marker.exists()

    ws = tmp_path / "ws"
    ws.mkdir()
    agy_cli.record_auth_failure_marker(cfg_dir)
    assert marker.exists()
    agy_cli.run_agy_cli_worker(
        {"prompt": "hi", "workspace_dir": str(ws), "model": "gemini-4-hydrogen", "env": env}
    )
    assert not marker.exists()

    agy_cli.record_auth_failure_marker(cfg_dir)
    assert marker.exists()
    agy_cli.run_agy_cli_structured_writer(
        prompt="hi",
        system_instruction="sys",
        model="gemini-4-hydrogen",
        thinking_level="LOW",
        json_schema={"type": "object"},
        env=env,
    )
    assert not marker.exists()


# --- Bug (c): in-process and cross-process model cache invalidation ---------------------------


def _register_dummy_warm_acp_session(job_id: str) -> subprocess.Popen[bytes]:
    proc = subprocess.Popen(
        [sys.executable, "-c", "import time; time.sleep(30)"],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        start_new_session=(os.name != "nt"),
    )
    sess = agy_acp.WarmAcpSession(
        job_id=job_id,
        agy_bin="/fake/agy",
        cwd="/tmp",
        proc=proc,
        spawn_cookie="test-cookie",
        pipe_inodes=set(),
        line_q=queue.Queue(),
        stderr_chunks=[],
    )
    agy_acp._WARM_ACP_POOL.put(sess)
    return proc


def test_signin_invalidates_model_caches_without_touching_acp_or_conversations(tmp_path: Path):
    cfg_dir = tmp_path / "cfg"
    fake_agy = _make_fake_agy(tmp_path / "bin" / "agy", mode="ok")
    env = _env(tmp_path, cfg_dir, fake_agy, CC_AGY_TOKEN_IN_KEYCHAIN="1", CC_AGY_MODEL_CATALOG="1")
    cfg_key = str(cfg_dir)

    # Seed model caches alongside active ACP session and conversation ledger/disk state.
    agy_cli._MODEL_FALLBACK_CACHE[(str(fake_agy), cfg_key, "gemini-4-carbon", "high")] = "stale-model"
    agy_cli._CONVERSATION_USAGE_LEDGER[(cfg_key, "conv-active")] = (1, {"prompt_token_count": 50})
    catalog = agy_state.load_agy_model_catalog(str(fake_agy), env)
    assert catalog == ("gemini-4-hydrogen-medium",)
    agy_state.remember_conversation("conv-key", "conv-active", turns=1, usage={"prompt_token_count": 50}, env=env)
    assert (Path(env["CC_AGY_STATE_DIR"]) / "agy_model_catalog.json").is_file()
    assert (Path(env["CC_AGY_STATE_DIR"]) / "agy_conversations.json").is_file()
    proc = _register_dummy_warm_acp_session("parallel-job-1")
    try:
        assert "parallel-job-1" in agy_acp.active_warm_acp_jobs()

        agy_login._mark_enterprise_onboarding_complete(cfg_dir, env=env)

        assert (str(fake_agy), cfg_key, "gemini-4-carbon", "high") not in agy_cli._MODEL_FALLBACK_CACHE
        assert not agy_state._CATALOG_MEMORY
        assert not (Path(env["CC_AGY_STATE_DIR"]) / "agy_model_catalog.json").exists()
        # Active ACP sessions and conversation state must stay intact.
        assert (cfg_key, "conv-active") in agy_cli._CONVERSATION_USAGE_LEDGER
        assert (Path(env["CC_AGY_STATE_DIR"]) / "agy_conversations.json").is_file()
        assert "parallel-job-1" in agy_acp.active_warm_acp_jobs()
        assert proc.poll() is None
    finally:
        agy_acp.close_acp_job_session("parallel-job-1")
        if proc.poll() is None:
            proc.kill()
            proc.wait(timeout=3)
        agy_cli._CONVERSATION_USAGE_LEDGER.pop((cfg_key, "conv-active"), None)


def test_cross_process_signin_invalidates_stale_model_caches_before_first_call(tmp_path: Path):
    """Simulate sign-in running in a separate process: onboarding.json mtime change invalidates model caches."""
    cfg_dir = tmp_path / "cfg"
    mode_file = tmp_path / "mode.txt"
    count_file = tmp_path / "models_count.txt"
    mode_file.write_text("auth_error", encoding="utf-8")

    fake_agy = _make_fake_agy(
        tmp_path / "bin" / "agy",
        mode="ok",
        models_output="gemini-4-hydrogen-medium  Gemini 4 Hydrogen\n",
    )
    onboarding = _write_onboarding(cfg_dir, project="proj-old")
    env = _env(
        tmp_path,
        cfg_dir,
        fake_agy,
        CC_AGY_TOKEN_IN_KEYCHAIN="1",
        CC_AGY_MODEL_CATALOG="1",
        CC_AGY_MODEL_CATALOG_TTL_SECONDS="60",
        FAKE_AGY_MODE_FILE=str(mode_file),
        FAKE_AGY_MODELS_COUNT_FILE=str(count_file),
    )

    # 1. Long-running MCP server observes initial auth state and caches a failed `agy models` lookup
    #    (None for 60s) and a stale model fallback.
    assert agy_cli.inspect_agy_cli_offline(env)["auth_configured"] is True
    assert agy_state.load_agy_model_catalog(str(fake_agy), env) is None
    assert count_file.read_text(encoding="utf-8") == "1"
    # Second call within 60s hits the cached None without invoking `agy models`.
    assert agy_state.load_agy_model_catalog(str(fake_agy), env) is None
    assert count_file.read_text(encoding="utf-8") == "1"

    agy_cli._MODEL_FALLBACK_CACHE[(str(fake_agy), str(cfg_dir), "gemini-4-hydrogen", "")] = "stale-old-model"

    # 2. Separate process completes sign-in: updates onboarding.json on disk (new mtime/inode)
    #    and tokens now work, WITHOUT calling any in-process invalidation helper here.
    mode_file.write_text("ok", encoding="utf-8")
    new_onboarding = cfg_dir / "cache" / "onboarding.json.tmp"
    new_onboarding.write_text(
        json.dumps(
            {
                "enterpriseOnboardingComplete": True,
                "previousAuthMethod": "gcp",
                "cloudaicompanionProject": "proj-new",
                "tierId": "gcp-ge-plus-tier",
            }
        ),
        encoding="utf-8",
    )
    newer_ns = onboarding.stat().st_mtime_ns + 5_000_000_000
    os.utime(new_onboarding, ns=(newer_ns, newer_ns))
    new_onboarding.replace(onboarding)

    # 3. Very first call in the MCP server after cross-process sign-in must invalidate stale model
    #    caches, re-query `agy models`, and succeed immediately.
    res = agy_cli.run_agy_cli_ask({"prompt": "hello", "model": "gemini-4-hydrogen", "env": env})
    assert res["text"] == "ok:gemini-4-hydrogen"
    assert int(count_file.read_text(encoding="utf-8")) == 2
    assert (str(fake_agy), str(cfg_dir), "gemini-4-hydrogen", "") not in agy_cli._MODEL_FALLBACK_CACHE

    # 4. Subsequent call with unchanged onboarding.json reuses the fresh catalog cache (no extra `agy models`).
    res2 = agy_cli.run_agy_cli_ask({"prompt": "again", "model": "gemini-4-hydrogen", "env": env})
    assert res2["text"] == "ok:gemini-4-hydrogen"
    assert int(count_file.read_text(encoding="utf-8")) == 2


def test_routine_token_refresh_and_auth_error_preserve_acp_and_conversation_ledger(tmp_path: Path):
    """Routine hourly token refresh or an auth failure must not kill parallel ACP jobs or drop usage ledgers."""
    cfg_dir = tmp_path / "cfg"
    cfg_key = str(cfg_dir)
    mode_file = tmp_path / "mode.txt"
    mode_file.write_text("ok", encoding="utf-8")
    fake_agy = _make_fake_agy(tmp_path / "bin" / "agy", mode="ok")
    token_file = _write_valid_token(cfg_dir)
    env = _env(
        tmp_path,
        cfg_dir,
        fake_agy,
        CC_AGY_TOKEN_IN_KEYCHAIN="0",
        CC_AGY_MODEL_CATALOG="1",
        FAKE_AGY_MODE_FILE=str(mode_file),
    )

    assert agy_cli.inspect_agy_cli_offline(env)["auth_configured"] is True
    agy_cli._MODEL_FALLBACK_CACHE[(str(fake_agy), cfg_key, "gemini-4-carbon", "high")] = "cached-fallback"
    agy_cli._CONVERSATION_USAGE_LEDGER[(cfg_key, "conv-inflight")] = (2, {"prompt_token_count": 120})
    agy_state.remember_conversation(
        "conv-inflight-key", "conv-inflight", turns=2, usage={"prompt_token_count": 120}, env=env
    )
    proc = _register_dummy_warm_acp_session("inflight-acp-job")
    try:
        # 1. Simulate agy's routine hourly token file rewrite on Linux.
        refreshed = token_file.with_suffix(".tmp")
        refreshed.write_text(
            json.dumps(
                {
                    "token": {"access_token": "acc-refreshed", "refresh_token": "ref-1"},
                    "auth_method": "gcp",
                    "user_tier": "gcp-ge-plus-tier",
                    "project_id": "proj-alpha",
                }
            ),
            encoding="utf-8",
        )
        newer_ns = token_file.stat().st_mtime_ns + 5_000_000_000
        os.utime(refreshed, ns=(newer_ns, newer_ns))
        refreshed.replace(token_file)

        # Trigger sync path on another call.
        assert agy_cli.inspect_agy_cli_offline(env)["auth_configured"] is True
        # Model fallback cache refreshed, while ACP session and conversation state survive.
        assert (str(fake_agy), cfg_key, "gemini-4-carbon", "high") not in agy_cli._MODEL_FALLBACK_CACHE
        assert "inflight-acp-job" in agy_acp.active_warm_acp_jobs()
        assert proc.poll() is None
        assert agy_cli._CONVERSATION_USAGE_LEDGER.get((cfg_key, "conv-inflight")) == (2, {"prompt_token_count": 120})
        assert (Path(env["CC_AGY_STATE_DIR"]) / "agy_conversations.json").is_file()

        # 2. Simulate an auth error from a sibling call; ACP session and conversation ledger still survive.
        mode_file.write_text("auth_error", encoding="utf-8")
        with pytest.raises(RuntimeError, match="/cc-agy-plugin:login"):
            agy_cli.run_agy_cli_ask({"prompt": "hi", "model": "gemini-4-hydrogen", "env": env})

        assert "inflight-acp-job" in agy_acp.active_warm_acp_jobs()
        assert proc.poll() is None
        assert agy_cli._CONVERSATION_USAGE_LEDGER.get((cfg_key, "conv-inflight")) == (2, {"prompt_token_count": 120})
        assert (Path(env["CC_AGY_STATE_DIR"]) / "agy_conversations.json").is_file()
    finally:
        agy_acp.close_acp_job_session("inflight-acp-job")
        if proc.poll() is None:
            proc.kill()
            proc.wait(timeout=3)
        agy_cli._CONVERSATION_USAGE_LEDGER.pop((cfg_key, "conv-inflight"), None)


# --- Login text contract ----------------------------------------------------------------------


@pytest.mark.parametrize(
    "rel_path",
    [
        "commands/login.md",
        ".opencode/commands/login.md",
    ],
)
def test_login_commands_announce_browser_wait_before_start_without_em_dashes(rel_path: str):
    text = (REPO_ROOT / rel_path).read_text(encoding="utf-8")
    assert EXPECTED_BROWSER_NOTICE in text
    assert text.index(EXPECTED_BROWSER_NOTICE) < text.index("--start --json")
    assert "\u2014" not in text


def test_quickstart_agent_text_announces_browser_wait_before_start():
    script = (REPO_ROOT / "scripts" / "quickstart.sh").read_text(encoding="utf-8")
    step4_start = script.index("4. Gemini Enterprise only")
    step5_start = script.index("5. Verify:", step4_start)
    step4 = script[step4_start:step5_start]

    assert EXPECTED_BROWSER_NOTICE in step4
    assert step4.index(EXPECTED_BROWSER_NOTICE) < step4.index("--start --json")
    assert "\u2014" not in step4


# --- Round-5 edge-case fixes ------------------------------------------------------------------


@pytest.mark.parametrize(
    "msg",
    [
        "GET https://api.github.com/repos/org/repo returned HTTP 403 Forbidden",
        "npm ERR! 403 Forbidden - GET https://registry.npmjs.org/@scope/pkg",
        "ERROR: HTTP 403 Forbidden from https://pypi.org/simple/pkg/",
        "fatal: unable to access 'https://github.com/org/repo.git/': The requested URL returned error: 403",
        "HTTP 403 Forbidden: Request is prohibited by organization's policy (VPC Service Controls)",
        "HTTP 403 PermissionDenied: Caller does not have permission on project foo",
        "HTTP 403 accessNotConfigured: Cloud Code API has not been used in project",
        "Action unauthorized for protected branch",
    ],
)
def test_third_party_403_and_vpc_sc_iam_denials_are_not_agy_auth_errors(msg: str):
    assert agy_cli.is_agy_auth_error(msg) is False
    assert agy_cli.is_agy_oauth_credential_rejected(msg) is False


def test_oauth_rejection_classifier_is_strict_and_never_writes_marker_on_403(tmp_path: Path):
    # Strictly rejected/missing/expired Google OAuth credential errors.
    for oauth_err in (
        "HTTP 401 from cloudcode-pa.googleapis.com",
        "invalid_grant: token has been expired or revoked",
        "invalid_token: credentials are invalid",
        "Not logged in. Please sign in with Google.",
        "incomplete GCP onboarding",
        "UNAUTHENTICATED: missing required authentication credential",
        "Reauthentication required",
    ):
        assert agy_cli.is_agy_oauth_credential_rejected(oauth_err) is True, oauth_err

    # 403s and bare 401/unauthorized without OAuth context must never trip the failure marker.
    for non_marker_err in (
        "RPC failed: status = 403",
        "HTTP 403 Forbidden",
        "cloudcode-pa.googleapis.com returned 403",
        "HTTP 401 Unauthorized",
        "unauthorized",
    ):
        assert agy_cli.is_agy_oauth_credential_rejected(non_marker_err) is False, non_marker_err

    cfg_dir = tmp_path / "cfg"
    _write_valid_token(cfg_dir)
    _write_onboarding(cfg_dir)
    marker = agy_cli.auth_failure_marker_path(cfg_dir)

    for err_text, expect_remediation in (
        ("GET https://api.github.com/repos/a/b returned HTTP 403 Forbidden", False),
        ("HTTP 403 PermissionDenied: VPC Service Controls blocked request", False),
        ("RPC failed: status = 403", True),
    ):
        fake_agy = _make_fake_agy(tmp_path / f"bin-{abs(hash(err_text))}" / "agy", mode="auth_error", error_text=err_text)
        env = _env(tmp_path, cfg_dir, fake_agy, CC_AGY_TOKEN_IN_KEYCHAIN="0")
        with pytest.raises(RuntimeError) as exc_info:
            agy_cli.run_agy_cli_ask({"prompt": "hi", "model": "gemini-4-hydrogen", "env": env})
        assert not marker.exists(), err_text
        assert ("/cc-agy-plugin:login" in str(exc_info.value)) is expect_remediation


def test_auto_mode_routes_to_gemini_enterprise_when_only_failure_marker_active(tmp_path: Path):
    from server.regions import resolve_auth_config

    fake_agy = _make_fake_agy(tmp_path / "bin" / "agy", mode="ok")

    # 1. File-based valid token + active failure marker -> doctor sees ok=False, auto mode still routes to agy.
    cfg_file = tmp_path / "cfg-file"
    _write_valid_token(cfg_file)
    _write_onboarding(cfg_file)
    agy_cli.record_auth_failure_marker(cfg_file)
    env_file = _env(tmp_path, cfg_file, fake_agy, CC_AGY_TOKEN_IN_KEYCHAIN="0")
    status_file = agy_cli.inspect_agy_cli_offline(env_file)
    assert status_file["ok"] is False
    assert status_file["auth_configured"] is False
    assert status_file["auth_failure_marker_active"] is True
    assert status_file["recoverable_auto_agy"] is True
    assert resolve_auth_config(env=env_file)["auth_mode"] == "gemini_enterprise"

    # 2. Keychain enterprise onboarding.json + active failure marker -> auto mode still routes to agy.
    cfg_kc = tmp_path / "cfg-kc"
    _write_onboarding(cfg_kc)
    agy_cli.record_auth_failure_marker(cfg_kc)
    env_kc = _env(tmp_path, cfg_kc, fake_agy, CC_AGY_TOKEN_IN_KEYCHAIN="1")
    status_kc = agy_cli.inspect_agy_cli_offline(env_kc)
    assert status_kc["ok"] is False
    assert status_kc["auth_failure_marker_active"] is True
    assert status_kc["recoverable_auto_agy"] is True
    assert resolve_auth_config(env=env_kc)["auth_mode"] == "gemini_enterprise"

    # 3. Consumer-only onboarding + active marker must NOT be recoverable in auto mode.
    cfg_cons = tmp_path / "cfg-cons"
    (cfg_cons / "cache").mkdir(parents=True)
    (cfg_cons / "cache" / "onboarding.json").write_text(
        json.dumps({"consumerOnboardingComplete": True, "tierId": "free-tier"}), encoding="utf-8"
    )
    agy_cli.record_auth_failure_marker(cfg_cons)
    env_cons = _env(tmp_path, cfg_cons, fake_agy, CC_AGY_TOKEN_IN_KEYCHAIN="1")
    assert agy_cli.inspect_agy_cli_offline(env_cons)["recoverable_auto_agy"] is False
    with pytest.raises(ValueError, match="Missing credentials"):
        resolve_auth_config(env=env_cons)

    # 4. Version mismatch + active marker must NOT be recoverable in auto mode.
    (fake_agy.parent / "agy.manifest.json").write_text(json.dumps({"version": "1.2.3"}), encoding="utf-8")
    env_ver = {**env_file, "CC_AGY_CLI_VERSION": "9.9.9"}
    assert agy_cli.inspect_agy_cli_offline(env_ver)["recoverable_auto_agy"] is False
    with pytest.raises(ValueError, match="Missing credentials"):
        resolve_auth_config(env=env_ver)


def test_unverified_finalize_preserves_working_token_and_keeps_marker_active(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    fake_agy = _make_fake_agy(tmp_path / "bin" / "agy", mode="ok")
    monkeypatch.setattr(agy_login, "fetch_enterprise_licenses", lambda *_a, **_k: [])
    monkeypatch.setattr(agy_login, "self_assign_enterprise_license", lambda *_a, **_k: None)

    # 1. Healthy existing CLI token (no failure marker) + newer unlicensed standalone (e.g. --force
    #    on a personal account) must preserve the working CLI token untouched.
    cfg_healthy = tmp_path / "cfg-healthy"
    home_healthy = tmp_path / "home-healthy"
    cli_token = _write_valid_token(cfg_healthy)
    _write_onboarding(cfg_healthy)
    orig_bytes = cli_token.read_bytes()
    orig_mtime_ns = cli_token.stat().st_mtime_ns

    standalone = home_healthy / ".gemini" / "jetski-standalone-oauth-token"
    standalone.parent.mkdir(parents=True, exist_ok=True)
    standalone.write_text(json.dumps({"token": {"access_token": "unlicensed"}, "auth_method": "gcp"}), encoding="utf-8")
    newer_ns = orig_mtime_ns + 5_000_000_000
    os.utime(standalone, ns=(newer_ns, newer_ns))

    env_healthy = _env(home_healthy, cfg_healthy, fake_agy, CC_AGY_TOKEN_IN_KEYCHAIN="0")
    res_healthy = agy_login.finalize_enterprise_onboarding(
        cfg_healthy, home_healthy, had_standalone_token_before=False, env=env_healthy
    )
    assert res_healthy["verified"] is False
    assert cli_token.read_bytes() == orig_bytes
    assert cli_token.stat().st_mtime_ns == orig_mtime_ns
    assert agy_cli.inspect_agy_cli_offline(env_healthy)["auth_configured"] is True

    # 2. Failed heal on an already-on-disk revoked token (e.g. --project switch with no seat, no
    #    newer standalone) must NEVER bump cli_token_file's mtime past cc-agy-auth-failed.
    cfg_failed = tmp_path / "cfg-failed"
    home_failed = tmp_path / "home-failed"
    revoked_token = _write_valid_token(cfg_failed)
    _write_onboarding(cfg_failed)
    revoked_bytes = revoked_token.read_bytes()
    revoked_mtime_ns = revoked_token.stat().st_mtime_ns
    marker = agy_cli.record_auth_failure_marker(cfg_failed)
    assert marker is not None

    env_failed = _env(
        home_failed,
        cfg_failed,
        fake_agy,
        CC_AGY_TOKEN_IN_KEYCHAIN="0",
        CC_AGY_ENTERPRISE_PROJECT="proj-beta",
    )
    res_failed = agy_login.finalize_enterprise_onboarding(
        cfg_failed, home_failed, had_standalone_token_before=True, env=env_failed
    )
    assert res_failed["verified"] is False
    assert revoked_token.read_bytes() == revoked_bytes
    assert revoked_token.stat().st_mtime_ns == revoked_mtime_ns
    status_failed = agy_cli.inspect_agy_cli_offline(env_failed)
    assert status_failed["auth_configured"] is False
    assert status_failed["auth_failure_marker_active"] is True


def test_unverified_first_time_and_failed_standalone_token_is_preserved_for_retry(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    fake_agy = _make_fake_agy(tmp_path / "bin" / "agy", mode="ok")

    # 1. First-time SSH login hits transient lookup_failed: fresh standalone token is preserved
    #    as an unverified (license-stripped) CLI token so retry via heal_enterprise_token succeeds
    #    without repeating Google OAuth, while doctor still reports auth_configured=False until healed.
    home_1 = tmp_path / "home1"
    cfg_1 = home_1 / ".gemini" / "antigravity-cli"
    cfg_1.mkdir(parents=True)
    standalone_1 = home_1 / ".gemini" / "jetski-standalone-oauth-token"
    standalone_1.write_text(
        json.dumps(
            {
                "token": {"access_token": "fresh-ssh-tok", "refresh_token": "ref-ssh"},
                "auth_method": "gcp",
                "user_tier": "",
                "project_id": "",
            }
        ),
        encoding="utf-8",
    )

    def _raise_net(*_a: Any, **_k: Any) -> list[dict[str, str]]:
        raise agy_login.LicenseLookupError("couldn't reach the license service (temporary DNS error)")

    monkeypatch.setattr(agy_login, "fetch_enterprise_licenses", _raise_net)
    env_1 = _env(home_1, cfg_1, fake_agy, CC_AGY_TOKEN_IN_KEYCHAIN="0")
    res_1 = agy_login.finalize_enterprise_onboarding(cfg_1, home_1, had_standalone_token_before=False, env=env_1)

    assert res_1["verified"] is False
    assert res_1["problem"] == "lookup_failed"
    assert not standalone_1.exists()
    cli_1 = cfg_1 / "antigravity-oauth-token"
    assert cli_1.is_file()
    saved_1 = json.loads(cli_1.read_text(encoding="utf-8"))
    assert saved_1["token"]["access_token"] == "fresh-ssh-tok"
    assert not saved_1.get("user_tier") and not saved_1.get("project_id")
    assert agy_cli.inspect_agy_cli_offline(env_1)["auth_configured"] is False

    # Network recovers -> heal_enterprise_token finishes without a second Google OAuth.
    monkeypatch.setattr(agy_login, "fetch_enterprise_licenses", lambda *_a, **_k: [dict(_LICENSE_OK)])
    healed_1 = agy_login.heal_enterprise_token(env_1)
    assert healed_1["healed"] is True
    assert healed_1["project_id"] == "proj-alpha"
    assert agy_cli.inspect_agy_cli_offline(env_1)["auth_configured"] is True

    # 2. Prior rejected CLI token (active marker) + fresh standalone token with no_license:
    #    fresh token replaces the rejected token (stripped of license fields) so `--project` can heal it.
    home_2 = tmp_path / "home2"
    cfg_2 = home_2 / ".gemini" / "antigravity-cli"
    _write_valid_token(cfg_2)
    _write_onboarding(cfg_2)
    marker_2 = agy_cli.record_auth_failure_marker(cfg_2)
    assert marker_2 is not None
    standalone_2 = home_2 / ".gemini" / "jetski-standalone-oauth-token"
    standalone_2.parent.mkdir(parents=True, exist_ok=True)
    standalone_2.write_text(
        json.dumps({"token": {"access_token": "fresh-relogin-tok", "refresh_token": "ref-2"}, "auth_method": "gcp"}),
        encoding="utf-8",
    )
    newer_ns = marker_2.stat().st_mtime_ns + 5_000_000_000
    os.utime(standalone_2, ns=(newer_ns, newer_ns))

    monkeypatch.setattr(agy_login, "fetch_enterprise_licenses", lambda *_a, **_k: [])
    monkeypatch.setattr(agy_login, "self_assign_enterprise_license", lambda *_a, **_k: None)
    env_2 = _env(home_2, cfg_2, fake_agy, CC_AGY_TOKEN_IN_KEYCHAIN="0")
    res_2 = agy_login.finalize_enterprise_onboarding(cfg_2, home_2, had_standalone_token_before=False, env=env_2)
    assert res_2["verified"] is False
    assert res_2["problem"] == "no_license"
    saved_2 = json.loads((cfg_2 / "antigravity-oauth-token").read_text(encoding="utf-8"))
    assert saved_2["token"]["access_token"] == "fresh-relogin-tok"
    assert agy_cli.inspect_agy_cli_offline(env_2)["auth_configured"] is False


def test_keychain_browser_login_preserves_new_fallback_token_and_drops_stale_ssh_token(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    # Case A (fable-3 P2-T3): Linux desktop where agy falls back to writing a license-less
    # antigravity-oauth-token during THIS login and license lookup fails/is disabled:
    # token_file must NOT be deleted and doctor must NOT lie signed_in=True.
    cfg_a = tmp_path / "cfg-a"
    cfg_a.mkdir()
    acp_writes_token = tmp_path / "bin-a" / "agy"
    acp_writes_token.parent.mkdir(parents=True)
    acp_writes_token.write_text(
        f"#!{sys.executable}\nimport json, os, pathlib, sys\n"
        "if '--help' in sys.argv: print('Antigravity CLI --output-format --mode'); sys.exit(0)\n"
        "for raw in sys.stdin:\n"
        "    msg = json.loads(raw)\n"
        "    if msg.get('method') == 'authenticate':\n"
        "        p = pathlib.Path(os.environ['CC_AGY_CLI_CONFIG_DIR']) / 'antigravity-oauth-token'\n"
        "        p.write_text(json.dumps({'token': {'access_token': 'fallback-tok'}, 'auth_method': 'gcp'}))\n"
        "    print(json.dumps({'jsonrpc': '2.0', 'id': msg['id'], 'result': {}}), flush=True)\n",
        encoding="utf-8",
    )
    acp_writes_token.chmod(0o755)
    monkeypatch.setattr(agy_login, "fetch_enterprise_licenses", lambda *_a, **_k: [])
    monkeypatch.setattr(agy_login, "self_assign_enterprise_license", lambda *_a, **_k: None)
    env_a = _env(tmp_path, cfg_a, acp_writes_token, CC_AGY_TOKEN_IN_KEYCHAIN="1")

    ok_a, reason_a = agy_login.try_acp_business_browser_login(str(acp_writes_token), env=env_a, timeout_seconds=10)
    assert ok_a is False
    assert "no Gemini Enterprise license" in reason_a
    assert (cfg_a / "antigravity-oauth-token").is_file()
    assert not (cfg_a / "cache" / "onboarding.json").exists()
    assert agy_cli.inspect_agy_cli_offline(env_a)["auth_configured"] is False

    # Case B (carbon-3 P2): macOS keychain where a valid pre-existing SSH antigravity-oauth-token
    # existed BEFORE login, and agy saves the new browser token to OS keychain (leaving the file
    # untouched): stale SSH token file must be unlinked so it cannot shadow the new keychain login.
    cfg_b = tmp_path / "cfg-b"
    stale_ssh_tok = _write_valid_token(cfg_b)
    (cfg_b / "settings.json").write_text(json.dumps({"gcp": {"project": "proj-beta"}}), encoding="utf-8")
    acp_keychain = tmp_path / "bin-b" / "agy"
    acp_keychain.parent.mkdir(parents=True)
    acp_keychain.write_text(
        f"#!{sys.executable}\nimport json, sys\n"
        "if '--help' in sys.argv: print('Antigravity CLI --output-format --mode'); sys.exit(0)\n"
        "for raw in sys.stdin:\n"
        "    msg = json.loads(raw)\n"
        "    print(json.dumps({'jsonrpc': '2.0', 'id': msg['id'], 'result': {}}), flush=True)\n",
        encoding="utf-8",
    )
    acp_keychain.chmod(0o755)
    env_b = _env(tmp_path, cfg_b, acp_keychain, CC_AGY_TOKEN_IN_KEYCHAIN="1")
    monkeypatch.setattr(agy_login.sys, "platform", "darwin")

    ok_b, reason_b = agy_login.try_acp_business_browser_login(str(acp_keychain), env=env_b, timeout_seconds=10)
    assert (ok_b, reason_b) == (True, "")
    assert not stale_ssh_tok.exists()
    onboarding_b = json.loads((cfg_b / "cache" / "onboarding.json").read_text(encoding="utf-8"))
    assert onboarding_b["cloudaicompanionProject"] == "proj-beta"
    assert agy_cli.inspect_agy_cli_offline(env_b)["auth_configured"] is True

    # Case C (fable-3 P2-U2): Linux desktop where a healthy pre-existing file token is already on
    # disk (no failure marker) and agy acp succeeds without rewriting it: preserve the healthy file.
    cfg_c = tmp_path / "cfg-c"
    healthy_linux_tok = _write_valid_token(cfg_c)
    orig_linux_bytes = healthy_linux_tok.read_bytes()
    env_c = _env(tmp_path, cfg_c, acp_keychain, CC_AGY_TOKEN_IN_KEYCHAIN="1")
    monkeypatch.setattr(agy_login.sys, "platform", "linux")

    ok_c, reason_c = agy_login.try_acp_business_browser_login(str(acp_keychain), env=env_c, timeout_seconds=10)
    assert (ok_c, reason_c) == (True, "")
    assert healthy_linux_tok.is_file()
    assert healthy_linux_tok.read_bytes() == orig_linux_bytes
    assert agy_cli.inspect_agy_cli_offline(env_c)["auth_configured"] is True


def test_generalized_third_party_http_url_errors_are_excluded():
    for third_party_err in (
        "GET https://artifactory.corp.internal/api/npm/pkg returned HTTP 401 Unauthorized",
        "POST https://api.stripe.com/v1/charges failed: HTTP 401 authentication failed",
        "GET https://evilgoogle.com/v1/token returned HTTP 401 Unauthorized",
        "HTTP 403 Forbidden from https://nexus.internal.example:8443/repository/pypi",
        "GET http://[::1]:8080/api/secret returned HTTP 401 Unauthorized",
        "POST https://[2001:db8::1]/v1/items failed: HTTP 403 Forbidden",
    ):
        assert agy_cli.is_agy_auth_error(third_party_err) is False, third_party_err
        assert agy_cli.is_agy_oauth_credential_rejected(third_party_err) is False, third_party_err

    assert agy_cli.is_agy_auth_error("GET https://accounts.google.com/o/oauth2/token returned HTTP 401 Unauthorized") is True
    assert agy_cli.is_agy_oauth_credential_rejected("GET https://cloudcode-pa.googleapis.com/v1:generateContent returned HTTP 401") is True


def test_remediations_and_host_docs_include_host_neutral_terminal_signin(tmp_path: Path):
    cfg_dir = tmp_path / "cfg"
    fake_agy = _make_fake_agy(tmp_path / "bin" / "agy", mode="ok")

    # 1. Without an installed XDG pointer, fallback resolves dynamically to this repo's scripts/agy_signin.sh.
    env = _env(tmp_path, cfg_dir, fake_agy, CC_AGY_TOKEN_IN_KEYCHAIN="0")
    repo_signin = str(REPO_ROOT / "scripts" / "agy_signin.sh")
    s_missing = agy_cli.inspect_agy_cli_offline(env)
    assert "Run `/cc-agy-plugin:login` in Claude Code" in (s_missing["remediation"] or "")
    assert f"bash {repo_signin}" in (s_missing["remediation"] or "")

    # 2. When XDG_DATA_HOME/cc-agy-plugin/current/scripts/agy_signin.sh exists, prefer that path.
    xdg_data = tmp_path / "custom-xdg"
    xdg_signin = xdg_data / "cc-agy-plugin" / "current" / "scripts" / "agy_signin.sh"
    xdg_signin.parent.mkdir(parents=True)
    xdg_signin.write_text("#!/bin/bash\nexit 0\n", encoding="utf-8")
    env_xdg = {**env, "XDG_DATA_HOME": str(xdg_data)}

    _write_valid_token(cfg_dir)
    agy_cli.record_auth_failure_marker(cfg_dir)
    s_marker = agy_cli.inspect_agy_cli_offline(env_xdg)
    assert "Run `/cc-agy-plugin:login` in Claude Code" in (s_marker["remediation"] or "")
    assert f"bash {xdg_signin}" in (s_marker["remediation"] or "")

    formatted = agy_cli._format_auth_remediation("HTTP 401 from cloudcode-pa.googleapis.com", str(fake_agy), env=env_xdg)
    assert "Run `/cc-agy-plugin:login` in Claude Code" in formatted
    assert f"bash {xdg_signin}" in formatted

    # Cursor rule and Codex skill point to XDG-aware host-neutral sign-in helpers without em-dashes.
    for rel in ("cursor/rules/cc-agy-coexistence.mdc", "plugins/cc-agy-plugin/skills/vertex/SKILL.md"):
        doc_text = (REPO_ROOT / rel).read_text(encoding="utf-8")
        assert "${XDG_DATA_HOME:-$HOME/.local/share}/cc-agy-plugin/current/scripts/agy_signin.sh" in doc_text, rel
        assert "agy_login.py" in doc_text and "--start --json" in doc_text, rel
        assert "\u2014" not in doc_text, rel


def test_keychain_browser_login_ignores_stale_standalone_and_clears_marker(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    cfg_dir = tmp_path / "cfg"
    _write_onboarding(cfg_dir)
    stale_cli_tok = _write_valid_token(cfg_dir)
    marker = agy_cli.record_auth_failure_marker(cfg_dir)
    assert marker is not None

    # Stale unlicensed standalone token sitting in ~/.gemini/ must not poison keychain browser login.
    standalone = tmp_path / ".gemini" / "jetski-standalone-oauth-token"
    standalone.parent.mkdir(parents=True, exist_ok=True)
    standalone.write_text(json.dumps({"token": {"access_token": "stale"}, "auth_method": "gcp"}), encoding="utf-8")

    acp_agy = tmp_path / "bin" / "agy"
    acp_agy.parent.mkdir(parents=True, exist_ok=True)
    acp_agy.write_text(
        f"#!{sys.executable}\nimport json, sys\n"
        "if '--help' in sys.argv: print('Antigravity CLI --output-format --mode'); sys.exit(0)\n"
        "for raw in sys.stdin:\n"
        "    msg = json.loads(raw)\n"
        "    print(json.dumps({'jsonrpc': '2.0', 'id': msg['id'], 'result': {}}), flush=True)\n",
        encoding="utf-8",
    )
    acp_agy.chmod(0o755)
    monkeypatch.setattr(agy_login, "fetch_enterprise_licenses", lambda *_a, **_k: [])
    env = _env(tmp_path, cfg_dir, acp_agy, CC_AGY_TOKEN_IN_KEYCHAIN="1")

    ok, reason = agy_login.try_acp_business_browser_login(str(acp_agy), env=env, timeout_seconds=10)

    assert (ok, reason) == (True, "")
    assert not stale_cli_tok.exists()
    assert not marker.exists()
    status = agy_cli.inspect_agy_cli_offline(env)
    assert status["ok"] is True
    assert status["auth_configured"] is True


def test_explicit_project_switch_falls_through_when_token_expired_or_marker_active(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    cfg_dir = tmp_path / "cfg"
    fake_agy = _make_fake_agy(tmp_path / "bin" / "agy", mode="ok")
    _write_valid_token(cfg_dir)
    _write_onboarding(cfg_dir, project="proj-alpha")

    browser_calls: list[str] = []

    def _fake_browser(_agy: str, *, env: dict[str, str], timeout_seconds: float) -> tuple[bool, str]:
        del _agy, env, timeout_seconds
        browser_calls.append("browser")
        return True, ""

    monkeypatch.setattr(agy_login, "can_use_local_browser_loopback", lambda _env: True)
    monkeypatch.setattr(agy_login, "try_acp_business_browser_login", _fake_browser)

    # 1. Active failure marker + explicit project -> falls through to fresh sign-in.
    agy_cli.record_auth_failure_marker(cfg_dir)
    monkeypatch.setattr(agy_login, "fetch_enterprise_licenses", lambda *_a, **_k: [dict(_LICENSE_OK)])
    monkeypatch.setattr(agy_login, "self_assign_enterprise_license", lambda *_a, **_k: None)
    env = _env(
        tmp_path,
        cfg_dir,
        fake_agy,
        CC_AGY_TOKEN_IN_KEYCHAIN="0",
        CC_AGY_ENTERPRISE_PROJECT="proj-beta",
    )
    res_marker = agy_login.start_two_step_login(env)
    assert res_marker == {"ok": True, "signed_in": True, "method": "browser"}
    assert browser_calls == ["browser"]

    # 2. No failure marker, but token rejected with HTTP 401 -> falls through to fresh sign-in
    #    in both start_two_step_login and run_interactive_or_url_login.
    agy_cli.clear_auth_failure_marker(cfg_dir)

    def _raise_401(*_a: Any, **_k: Any) -> list[dict[str, str]]:
        raise agy_login.LicenseLookupError("the license service rejected the saved token (HTTP 401); it has probably expired")

    monkeypatch.setattr(agy_login, "fetch_enterprise_licenses", _raise_401)
    browser_calls.clear()
    res_401 = agy_login.start_two_step_login(env)
    assert res_401 == {"ok": True, "signed_in": True, "method": "browser"}
    assert browser_calls == ["browser"]

    browser_calls.clear()
    rc_401 = agy_login.run_interactive_or_url_login(env)
    assert rc_401 == 0
    assert browser_calls == ["browser"]

    # 3. Live usable token with no seat on proj-beta -> run_interactive_or_url_login fails early (rc=1).
    monkeypatch.setattr(agy_login, "fetch_enterprise_licenses", lambda *_a, **_k: [dict(_LICENSE_OK)])
    browser_calls.clear()
    rc_no_seat = agy_login.run_interactive_or_url_login(env)
    assert rc_no_seat == 1
    assert browser_calls == []


def _make_fake_acp_login_agy(
    path: Path,
    *,
    version: str = "1.6.1",
    auth_methods: list[dict[str, str]] | None = None,
    accepted_methods: tuple[str, ...] = ("oauth-personal",),
    auth_result: dict[str, Any] | None = None,
    logout_supported: bool = True,
    live_status_output: str = "Signed in as dev@example.com (Google Cloud / Enterprise, project: proj-alpha, tier: gcp-ge-plus-tier).",
    log_path: Path | None = None,
) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    init_res: dict[str, Any] = {
        "protocolVersion": 1,
        "agentInfo": {"name": "Antigravity ACP Server", "version": version},
    }
    if auth_methods is not None:
        init_res["authMethods"] = auth_methods
    res_payload = {} if auth_result is None else auth_result
    script = (
        f"#!{sys.executable}\n"
        "import json, pathlib, sys\n"
        f"INIT_RES = json.loads({json.dumps(json.dumps(init_res))})\n"
        f"ACCEPTED = json.loads({json.dumps(json.dumps(list(accepted_methods)))})\n"
        f"AUTH_RES = json.loads({json.dumps(json.dumps(res_payload))})\n"
        f"LOGOUT_OK = {bool(logout_supported)!r}\n"
        f"STATUS_OUT = {json.dumps(live_status_output)}\n"
        f"LOG_PATH = {json.dumps(str(log_path) if log_path else '')}\n"
        "args = sys.argv[1:]\n"
        "if '--version' in args:\n"
        f"    print({json.dumps(version)})\n"
        "    sys.exit(0)\n"
        "if '--help' in args:\n"
        "    print('Antigravity CLI --output-format --mode')\n"
        "    sys.exit(0)\n"
        "if args[:2] == ['login', '--status']:\n"
        "    print(STATUS_OUT)\n"
        "    sys.exit(0)\n"
        "for raw in sys.stdin:\n"
        "    msg = json.loads(raw)\n"
        "    mid = msg.get('id')\n"
        "    method = msg.get('method')\n"
        "    if LOG_PATH:\n"
        "        with open(LOG_PATH, 'a', encoding='utf-8') as fh:\n"
        "            fh.write(json.dumps({'method': method, 'params': msg.get('params')}) + '\\n')\n"
        "    if method == 'initialize':\n"
        "        print(json.dumps({'jsonrpc': '2.0', 'id': mid, 'result': INIT_RES}), flush=True)\n"
        "    elif method == 'logout':\n"
        "        if LOGOUT_OK:\n"
        "            print(json.dumps({'jsonrpc': '2.0', 'id': mid, 'result': {}}), flush=True)\n"
        "        else:\n"
        "            print(json.dumps({'jsonrpc': '2.0', 'id': mid, 'error': {'code': -32601, 'message': 'Method not found'}}), flush=True)\n"
        "    elif method == 'authenticate':\n"
        "        chosen = (msg.get('params') or {}).get('methodId')\n"
        "        if chosen not in ACCEPTED:\n"
        "            print(json.dumps({'jsonrpc': '2.0', 'id': mid, 'error': {'code': -32602, 'message': f'Unsupported auth method: \"{chosen}\"'}}), flush=True)\n"
        "        else:\n"
        "            print(json.dumps({'jsonrpc': '2.0', 'id': mid, 'result': AUTH_RES}), flush=True)\n"
    )
    path.write_text(script, encoding="utf-8")
    path.chmod(0o755)
    return path


def test_select_acp_oauth_method_handles_161_legacy_and_policy_blocked():
    from server.agy_acp import extract_acp_auth_methods, select_acp_oauth_method

    agy_161_init = {
        "authMethods": [
            {"id": "oauth-personal", "name": "Continue with Google"},
            {"id": "gemini-api-key", "name": "Gemini API key"},
            {"id": "agent-platform", "name": "Gemini Enterprise Agent Platform"},
        ]
    }
    assert extract_acp_auth_methods(agy_161_init) == ["oauth-personal", "gemini-api-key", "agent-platform"]
    assert select_acp_oauth_method(extract_acp_auth_methods(agy_161_init)) == "oauth-personal"
    assert select_acp_oauth_method(["oauth-business", "oauth-personal", "agent-platform"]) == "oauth-business"
    assert select_acp_oauth_method(["gemini-api-key", "agent-platform"]) is None
    assert select_acp_oauth_method([]) is None
    assert extract_acp_auth_methods({"authMethods": ["oauth-personal", "agent-platform"]}) == [
        "oauth-personal",
        "agent-platform",
    ]
    assert extract_acp_auth_methods({}) is None
    assert select_acp_oauth_method(None) == "oauth-business"


def test_agy_161_unified_oauth_login_persists_enterprise_tier_and_rejects_consumer(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    agy_161_methods = [
        {"id": "oauth-personal", "name": "Continue with Google"},
        {"id": "gemini-api-key", "name": "Gemini API key"},
        {"id": "agent-platform", "name": "Gemini Enterprise Agent Platform"},
    ]

    # 1. agy 1.6.1 enterprise sign-in via negotiated oauth-personal succeeds and saves tier metadata.
    cfg_ent = tmp_path / "cfg-ent"
    cfg_ent.mkdir()
    rpc_log = tmp_path / "rpc-ent.jsonl"
    agy_ent = _make_fake_acp_login_agy(
        tmp_path / "bin-ent" / "agy",
        auth_methods=agy_161_methods,
        accepted_methods=("oauth-personal",),
        auth_result={"_meta": {"antigravity": {"tier": {"id": "gcp-ge-plus-tier", "name": "Gemini Enterprise Plus"}}}},
        log_path=rpc_log,
    )
    env_ent = _env(tmp_path, cfg_ent, agy_ent, CC_AGY_TOKEN_IN_KEYCHAIN="1")
    monkeypatch.setattr(agy_login.sys, "platform", "darwin")

    ok_ent, reason_ent = agy_login.try_acp_business_browser_login(str(agy_ent), env=env_ent, timeout_seconds=10)
    assert (ok_ent, reason_ent) == (True, "")
    sent = [json.loads(ln) for ln in rpc_log.read_text(encoding="utf-8").splitlines()]
    assert [m["method"] for m in sent] == ["initialize", "authenticate"]
    assert sent[1]["params"]["methodId"] == "oauth-personal"
    onboarding_ent = json.loads((cfg_ent / "cache" / "onboarding.json").read_text(encoding="utf-8"))
    assert onboarding_ent["enterpriseOnboardingComplete"] is True
    assert onboarding_ent["tierId"] == "gcp-ge-plus-tier"
    assert onboarding_ent["tierName"] == "Gemini Enterprise Plus"
    status_ent = agy_cli.inspect_agy_cli_offline(env_ent)
    assert status_ent["ok"] is True
    assert status_ent["tier_verified_enterprise"] is True
    assert status_ent["tier_id"] == "gcp-ge-plus-tier"

    # 2. agy 1.6.1 consumer tier (g1-pro-tier) MUST be rejected by default without marking enterprise complete.
    cfg_cons = tmp_path / "cfg-cons"
    cfg_cons.mkdir()
    agy_cons = _make_fake_acp_login_agy(
        tmp_path / "bin-cons" / "agy",
        auth_methods=agy_161_methods,
        accepted_methods=("oauth-personal",),
        auth_result={"_meta": {"antigravity": {"tier": {"id": "g1-pro-tier", "name": "Google AI Pro"}}}},
    )
    env_cons = _env(tmp_path, cfg_cons, agy_cons, CC_AGY_TOKEN_IN_KEYCHAIN="1")
    ok_cons, reason_cons = agy_login.try_acp_business_browser_login(str(agy_cons), env=env_cons, timeout_seconds=10)
    assert ok_cons is False
    assert "g1-pro-tier" in reason_cons
    assert "--force" in reason_cons
    assert not (cfg_cons / "cache" / "onboarding.json").exists()

    # 2b. start_two_step_login on macOS surfaces the specific consumer guidance without contradicting it.
    res_mac = agy_login.start_two_step_login(env_cons)
    assert res_mac["ok"] is False
    assert "g1-pro-tier" in res_mac["error"]
    assert "browser window that opens" not in res_mac["error"]

    # 3. Same g1-pro-tier succeeds when CC_AGY_ALLOW_CONSUMER_AGY=1 is explicitly enabled,
    #    and never falsely sets enterpriseOnboardingComplete=True.
    env_allow = {**env_cons, "CC_AGY_ALLOW_CONSUMER_AGY": "1"}
    ok_allow, reason_allow = agy_login.try_acp_business_browser_login(str(agy_cons), env=env_allow, timeout_seconds=10)
    assert (ok_allow, reason_allow) == (True, "")
    onboarding_allow = json.loads((cfg_cons / "cache" / "onboarding.json").read_text(encoding="utf-8"))
    assert onboarding_allow["consumerOnboardingComplete"] is True
    assert onboarding_allow["enterpriseOnboardingComplete"] is False
    assert onboarding_allow["tierId"] == "g1-pro-tier"

    # 4. Inspecting g1-pro-tier / g1-ultra-tier offline without opt-in flags consumer_account_detected=True.
    status_blocked = agy_cli.inspect_agy_cli_offline(env_cons)
    assert status_blocked["consumer_account_detected"] is True
    assert status_blocked["ok"] is False

    # 5. Tierless {}, cached-consumer Cycle-2, unknown tier (g1-plus-tier), and negated enterprise
    #    (non-enterprise-trial) MUST fail closed on unified oauth-personal in default GE mode.
    for case_tag, seed_ob, auth_res in (
        ("empty-fresh", None, {}),
        ("cycle2-consumer-empty", {"consumerOnboardingComplete": True, "tierId": "free-tier"}, {}),
        ("unknown-tier", None, {"_meta": {"antigravity": {"tier": {"id": "g1-plus-tier", "name": "Google AI Plus"}}}}),
        ("negated-ent", None, {"_meta": {"antigravity": {"tier": {"id": "non-enterprise-trial"}}}}),
        ("bare-str-consumer", None, {"_meta": {"antigravity": {"tier": "g1-pro-tier"}}}),
    ):
        cfg_case = tmp_path / f"cfg-{case_tag}"
        cfg_case.mkdir()
        if seed_ob is not None:
            (cfg_case / "cache").mkdir(parents=True, exist_ok=True)
            (cfg_case / "cache" / "onboarding.json").write_text(json.dumps(seed_ob), encoding="utf-8")
        agy_case = _make_fake_acp_login_agy(
            tmp_path / f"bin-{case_tag}" / "agy",
            auth_methods=agy_161_methods,
            accepted_methods=("oauth-personal",),
            auth_result=auth_res,
        )
        env_case = _env(tmp_path, cfg_case, agy_case, CC_AGY_TOKEN_IN_KEYCHAIN="1")
        ok_case, reason_case = agy_login.try_acp_business_browser_login(str(agy_case), env=env_case, timeout_seconds=10)
        assert ok_case is False, (case_tag, reason_case)
        st_case = agy_cli.inspect_agy_cli_offline(env_case)
        assert st_case["tier_verified_enterprise"] is False, (case_tag, st_case)

    # 6. Non-string tierId and space-separated negative display names must not crash or verify enterprise.
    assert agy_cli.is_enterprise_tier_id(123) is False
    assert agy_cli.is_consumer_tier_id(["bad"]) is False
    assert agy_cli.is_enterprise_tier_id("non-enterprise-trial") is False
    assert agy_cli.is_enterprise_tier_id("Not Enterprise") is False
    assert agy_cli.is_enterprise_tier_id("No Enterprise License") is False

    # 7. Non-force Cycle-2 silent reuse of a legitimate enterprise onboarding.json with {} reply
    #    must succeed without destructively logging out or deleting onboarding.json.
    cfg_reuse = tmp_path / "cfg-reuse"
    _write_onboarding(cfg_reuse, project="proj-reuse", tier="gcp-ge-plus-tier")
    rpc_log_reuse = tmp_path / "rpc-reuse.jsonl"
    agy_reuse = _make_fake_acp_login_agy(
        tmp_path / "bin-reuse" / "agy",
        auth_methods=agy_161_methods,
        accepted_methods=("oauth-personal",),
        auth_result={},
        log_path=rpc_log_reuse,
    )
    env_reuse = _env(tmp_path, cfg_reuse, agy_reuse, CC_AGY_TOKEN_IN_KEYCHAIN="1")
    ok_reuse, reason_reuse = agy_login.try_acp_business_browser_login(str(agy_reuse), env=env_reuse, timeout_seconds=10)
    assert (ok_reuse, reason_reuse) == (True, "")
    assert [json.loads(ln)["method"] for ln in rpc_log_reuse.read_text(encoding="utf-8").splitlines()] == [
        "initialize",
        "authenticate",
    ]
    assert (cfg_reuse / "cache" / "onboarding.json").is_file()

    # 8. String "false" for enterpriseOnboardingComplete must NOT count as literal True.
    cfg_strfalse = tmp_path / "cfg-strfalse"
    (cfg_strfalse / "cache").mkdir(parents=True)
    (cfg_strfalse / "cache" / "onboarding.json").write_text(
        json.dumps({"enterpriseOnboardingComplete": "false"}), encoding="utf-8"
    )
    assert agy_login._read_onboarding_explicit_enterprise(cfg_strfalse / "cache" / "onboarding.json") is False
    st_sf = agy_cli.inspect_agy_cli_offline(_env(tmp_path, cfg_strfalse, agy_reuse, CC_AGY_TOKEN_IN_KEYCHAIN="1"))
    assert st_sf["tier_verified_enterprise"] is False

    # 10. Active cc-agy-auth-failed marker and pending --project switch must NOT be silently
    #     accepted by reused_ent_confirmed (and non-force project switch must stay non-destructive).
    cfg_mark = tmp_path / "cfg-mark"
    _write_onboarding(cfg_mark, project="proj-old", tier="gcp-ge-plus-tier")
    agy_cli.record_auth_failure_marker(cfg_mark)
    env_mark = _env(tmp_path, cfg_mark, agy_reuse, CC_AGY_TOKEN_IN_KEYCHAIN="1")
    ok_mark, _ = agy_login.try_acp_business_browser_login(str(agy_reuse), env=env_mark, timeout_seconds=10)
    assert ok_mark is False
    assert agy_cli.auth_failure_marker_path(cfg_mark).exists()

    cfg_ps = tmp_path / "cfg-projswitch"
    _write_onboarding(cfg_ps, project="proj-old", tier="gcp-ge-plus-tier")
    rpc_log_ps = tmp_path / "rpc-projswitch.jsonl"
    agy_ps = _make_fake_acp_login_agy(
        tmp_path / "bin-ps" / "agy",
        auth_methods=agy_161_methods,
        accepted_methods=("oauth-personal",),
        auth_result={},
        log_path=rpc_log_ps,
    )
    env_ps = _env(tmp_path, cfg_ps, agy_ps, CC_AGY_TOKEN_IN_KEYCHAIN="1", CC_AGY_ENTERPRISE_PROJECT="proj-new")
    res_ps = agy_login.start_two_step_login(env_ps, force=False)
    assert res_ps["ok"] is False
    assert [json.loads(ln)["method"] for ln in rpc_log_ps.read_text(encoding="utf-8").splitlines()] == [
        "initialize",
        "authenticate",
    ]
    assert (cfg_ps / "cache" / "onboarding.json").is_file()
    assert json.loads((cfg_ps / "cache" / "onboarding.json").read_text(encoding="utf-8"))["cloudaicompanionProject"] == "proj-old"

    # 11. Failed --force --project switch must NOT resurrect stripped legacy onboarding keys in settings.json.
    cfg_rb = tmp_path / "cfg-rollback"
    cfg_rb.mkdir()
    (cfg_rb / "settings.json").write_text(
        json.dumps(
            {
                "theme": "dark",
                "gcp": {"project": "proj-old", "location": "global"},
                "enterpriseOnboardingComplete": True,
                "previousAuthMethod": "gcp",
                "tierId": "gcp-ge-plus-tier",
                "cloudaicompanionProject": "proj-old",
            }
        ),
        encoding="utf-8",
    )
    agy_rb = _make_fake_acp_login_agy(
        tmp_path / "bin-rb" / "agy",
        auth_methods=agy_161_methods,
        accepted_methods=("oauth-personal",),
        auth_result={"_meta": {"antigravity": {"tier": {"id": "g1-pro-tier"}}}},
    )
    env_rb = _env(tmp_path, cfg_rb, agy_rb, CC_AGY_TOKEN_IN_KEYCHAIN="1", CC_AGY_ENTERPRISE_PROJECT="proj-new")
    res_rb = agy_login.start_two_step_login(env_rb, force=True)
    assert res_rb["ok"] is False
    rb_settings = json.loads((cfg_rb / "settings.json").read_text(encoding="utf-8"))
    assert rb_settings == {"theme": "dark", "gcp": {"project": "proj-old", "location": "global"}}
    st_rb = agy_cli.inspect_agy_cli_offline(_env(tmp_path, cfg_rb, agy_rb, CC_AGY_TOKEN_IN_KEYCHAIN="1"))
    assert st_rb["ok"] is False
    assert st_rb["tier_verified_enterprise"] is False

    # 11b. Fresh conflicting project written during --force --project must fail, and missing
    #      settings.json during rollback must not resurrect revoked legacy onboarding keys.
    cfg_cf = tmp_path / "cfg-conflict"
    ob_cf = _write_onboarding(cfg_cf, project="proj-old", tier="gcp-ge-plus-tier")
    agy_cf = _make_fake_acp_login_agy(
        tmp_path / "bin-cf" / "agy",
        auth_methods=agy_161_methods,
        accepted_methods=("oauth-personal",),
        auth_result={},
    )
    agy_cf.write_text(
        agy_cf.read_text(encoding="utf-8").replace(
            "        chosen =",
            f"        pathlib.Path({str(ob_cf)!r}).parent.mkdir(parents=True, exist_ok=True)\n"
            f"        pathlib.Path({str(ob_cf)!r}).write_text({ob_cf.read_text(encoding='utf-8')!r}, encoding='utf-8')\n"
            "        chosen =",
        ),
        encoding="utf-8",
    )
    env_cf = _env(tmp_path, cfg_cf, agy_cf, CC_AGY_TOKEN_IN_KEYCHAIN="1", CC_AGY_ENTERPRISE_PROJECT="proj-new")
    res_cf = agy_login.start_two_step_login(env_cf, force=True)
    assert res_cf["ok"] is False
    assert "proj-old" in res_cf["error"] and "proj-new" in res_cf["error"]

    cfg_ms = tmp_path / "cfg-missing-settings"
    cfg_ms.mkdir()
    ms_settings = cfg_ms / "settings.json"
    ms_settings.write_text(
        json.dumps({"theme": "dark", "enterpriseOnboardingComplete": True, "tierId": "gcp-ge-plus-tier"}),
        encoding="utf-8",
    )
    agy_ms = _make_fake_acp_login_agy(
        tmp_path / "bin-ms" / "agy",
        auth_methods=agy_161_methods,
        accepted_methods=("oauth-personal",),
        auth_result={"_meta": {"antigravity": {"tier": {"id": "g1-pro-tier"}}}},
    )
    agy_ms.write_text(
        agy_ms.read_text(encoding="utf-8").replace(
            "        chosen =",
            f"        pathlib.Path({str(ms_settings)!r}).unlink(missing_ok=True)\n        chosen =",
        ),
        encoding="utf-8",
    )
    env_ms = _env(tmp_path, cfg_ms, agy_ms, CC_AGY_TOKEN_IN_KEYCHAIN="1", CC_AGY_ENTERPRISE_PROJECT="proj-new")
    assert agy_login.start_two_step_login(env_ms, force=True)["ok"] is False
    assert json.loads(ms_settings.read_text(encoding="utf-8")) == {"theme": "dark"}

    # 12. Pinned CC_AGY_ENTERPRISE_PROJECT with minimal onboarding.json (no cloudaicompanionProject)
    #     must NOT falsely block non-force silent reuse.
    cfg_pin = tmp_path / "cfg-pin"
    (cfg_pin / "cache").mkdir(parents=True)
    (cfg_pin / "cache" / "onboarding.json").write_text(
        json.dumps({"enterpriseOnboardingComplete": True, "previousAuthMethod": "gcp"}),
        encoding="utf-8",
    )
    env_pin = _env(tmp_path, cfg_pin, agy_reuse, CC_AGY_TOKEN_IN_KEYCHAIN="1", CC_AGY_ENTERPRISE_PROJECT="proj-pin")
    ok_pin, reason_pin = agy_login.try_acp_business_browser_login(str(agy_reuse), env=env_pin, timeout_seconds=10)
    assert (ok_pin, reason_pin) == (True, "")

    # 13. Non-force --project switch with explicit _meta GE tier succeeds even when stale
    #     onboarding.json still holds the old project, while a newly written conflicting token
    #     project or CLI settings.json rewrite is rejected.
    cfg_swm = tmp_path / "cfg-swm"
    _write_onboarding(cfg_swm, project="proj-old", tier="gcp-ge-plus-tier")
    agy_swm = _make_fake_acp_login_agy(
        tmp_path / "bin-swm" / "agy",
        auth_methods=agy_161_methods,
        accepted_methods=("oauth-personal",),
        auth_result={"_meta": {"antigravity": {"tier": {"id": "gcp-ge-plus-tier"}}}},
    )
    env_swm = _env(tmp_path, cfg_swm, agy_swm, CC_AGY_TOKEN_IN_KEYCHAIN="1", CC_AGY_ENTERPRISE_PROJECT="proj-new")
    assert agy_login.start_two_step_login(env_swm, force=False)["ok"] is True
    assert json.loads((cfg_swm / "cache" / "onboarding.json").read_text(encoding="utf-8"))["cloudaicompanionProject"] == "proj-new"

    cfg_tokc = tmp_path / "cfg-tokc"
    tokc_path = _write_valid_token(cfg_tokc)
    tokc_payload = tokc_path.read_text(encoding="utf-8")
    tokc_path.unlink()
    agy_tokc = _make_fake_acp_login_agy(
        tmp_path / "bin-tokc" / "agy",
        auth_methods=agy_161_methods,
        accepted_methods=("oauth-personal",),
        auth_result={"_meta": {"antigravity": {"tier": {"id": "gcp-ge-plus-tier"}}}},
    )
    agy_tokc.write_text(
        agy_tokc.read_text(encoding="utf-8").replace(
            "        chosen =",
            f"        pathlib.Path({str(tokc_path)!r}).write_text({tokc_payload!r}, encoding='utf-8')\n        chosen =",
        ),
        encoding="utf-8",
    )
    env_tokc = _env(
        tmp_path,
        cfg_tokc,
        agy_tokc,
        CC_AGY_TOKEN_IN_KEYCHAIN="0",
        CC_AGY_LICENSE_LOOKUP="0",
        CC_AGY_ENTERPRISE_PROJECT="proj-new",
    )
    ok_tokc, err_tokc = agy_login._browser_sign_in(str(agy_tokc), env_tokc, "proj-new", 5.0, force=True)
    assert ok_tokc is False
    assert "proj-alpha" in err_tokc and "proj-new" in err_tokc
    assert not tokc_path.exists()

    # 14. Pre-existing settings.json gcp.project without an explicit pin is a preference (not
    #     a mandatory pin), while an explicit pin rejects a CLI settings.json project rewrite.
    cfg_imp = tmp_path / "cfg-implicit"
    ob_imp = _write_onboarding(cfg_imp, project="old-seat", tier="gcp-ge-plus-tier")
    set_imp = cfg_imp / "settings.json"
    set_imp.write_text(json.dumps({"gcp": {"project": "old-seat"}}), encoding="utf-8")
    agy_imp = _make_fake_acp_login_agy(
        tmp_path / "bin-imp" / "agy",
        auth_methods=agy_161_methods,
        accepted_methods=("oauth-personal",),
        auth_result={"_meta": {"antigravity": {"tier": {"id": "gcp-ge-plus-tier"}}}},
    )
    imp_ob_new = json.dumps({"enterpriseOnboardingComplete": True, "tierId": "gcp-ge-plus-tier", "cloudaicompanionProject": "new-seat"})
    imp_set_new = json.dumps({"gcp": {"project": "new-seat"}})
    agy_imp.write_text(
        agy_imp.read_text(encoding="utf-8").replace(
            "        chosen =",
            f"        pathlib.Path({str(set_imp)!r}).write_text({imp_set_new!r}, encoding='utf-8')\n"
            f"        pathlib.Path({str(ob_imp)!r}).parent.mkdir(parents=True, exist_ok=True)\n"
            f"        pathlib.Path({str(ob_imp)!r}).write_text({imp_ob_new!r}, encoding='utf-8')\n"
            "        chosen =",
        ),
        encoding="utf-8",
    )
    assert agy_login.start_two_step_login(_env(tmp_path, cfg_imp, agy_imp, CC_AGY_TOKEN_IN_KEYCHAIN="1"), force=True)["ok"] is True
    assert json.loads(ob_imp.read_text(encoding="utf-8"))["cloudaicompanionProject"] == "new-seat"

    # Unpinned switch where agy updates onboarding.json to new-seat but leaves settings.json
    # untouched on old-seat must preserve new-seat instead of overwriting with old-seat.
    cfg_imp2 = tmp_path / "cfg-implicit-untouched"
    ob_imp2 = _write_onboarding(cfg_imp2, project="old-seat", tier="gcp-ge-plus-tier")
    (cfg_imp2 / "settings.json").write_text(json.dumps({"gcp": {"project": "old-seat"}}), encoding="utf-8")
    agy_imp2 = _make_fake_acp_login_agy(
        tmp_path / "bin-imp2" / "agy",
        auth_methods=agy_161_methods,
        accepted_methods=("oauth-personal",),
        auth_result={},
    )
    agy_imp2.write_text(
        agy_imp2.read_text(encoding="utf-8").replace(
            "        chosen =",
            f"        pathlib.Path({str(ob_imp2)!r}).parent.mkdir(parents=True, exist_ok=True)\n"
            f"        pathlib.Path({str(ob_imp2)!r}).write_text({imp_ob_new!r}, encoding='utf-8')\n"
            "        chosen =",
        ),
        encoding="utf-8",
    )
    env_imp2 = _env(tmp_path, cfg_imp2, agy_imp2, CC_AGY_TOKEN_IN_KEYCHAIN="1")
    assert agy_login.start_two_step_login(env_imp2, force=True)["ok"] is True
    assert json.loads(ob_imp2.read_text(encoding="utf-8"))["cloudaicompanionProject"] == "new-seat"
    assert agy_login.get_auth_status(env_imp2)["project"] == "new-seat"

    cfg_to = tmp_path / "cfg-tieronly"
    _write_onboarding(cfg_to, project="old-seat", tier="gcp-ge-plus-tier")
    set_to = cfg_to / "settings.json"
    set_to.write_text(json.dumps({"gcp": {"project": "old-seat"}}), encoding="utf-8")
    agy_to = _make_fake_acp_login_agy(
        tmp_path / "bin-to" / "agy",
        auth_methods=agy_161_methods,
        accepted_methods=("oauth-personal",),
        auth_result={"_meta": {"antigravity": {"tier": {"id": "gcp-ge-plus-tier"}}}},
    )
    agy_to.write_text(
        agy_to.read_text(encoding="utf-8").replace(
            "        chosen =",
            f"        pathlib.Path({str(set_to)!r}).write_text({imp_set_new!r}, encoding='utf-8')\n        chosen =",
        ),
        encoding="utf-8",
    )
    res_to = agy_login.start_two_step_login(
        _env(tmp_path, cfg_to, agy_to, CC_AGY_TOKEN_IN_KEYCHAIN="1", CC_AGY_ENTERPRISE_PROJECT="old-seat"),
        force=True,
    )
    assert res_to["ok"] is False
    assert "new-seat" in res_to["error"] and "old-seat" in res_to["error"]

    # 9. --force preserves brand-new tierId/project written by agy during authenticate.
    cfg_fresh_ob = tmp_path / "cfg-fresh-ob"
    ob_fresh_path = _write_onboarding(cfg_fresh_ob, project="proj-old", tier="gcp-ge-plus-tier")
    agy_writes_ob = _make_fake_acp_login_agy(
        tmp_path / "bin-writes-ob" / "agy",
        auth_methods=agy_161_methods,
        accepted_methods=("oauth-personal",),
        auth_result={},
    )
    new_ob_json = json.dumps(
        {
            "enterpriseOnboardingComplete": True,
            "tierId": "gcp-ge-standard-tier",
            "cloudaicompanionProject": "proj-new-seat",
        }
    )
    agy_writes_ob.write_text(
        agy_writes_ob.read_text(encoding="utf-8").replace(
            "        chosen =",
            f"        pathlib.Path({str(ob_fresh_path)!r}).parent.mkdir(parents=True, exist_ok=True)\n"
            f"        pathlib.Path({str(ob_fresh_path)!r}).write_text({new_ob_json!r}, encoding='utf-8')\n"
            "        chosen =",
        ),
        encoding="utf-8",
    )
    env_fresh_ob = _env(tmp_path, cfg_fresh_ob, agy_writes_ob, CC_AGY_TOKEN_IN_KEYCHAIN="1")
    ok_fob, reason_fob = agy_login.try_acp_business_browser_login(
        str(agy_writes_ob), env=env_fresh_ob, timeout_seconds=10, force=True
    )
    assert (ok_fob, reason_fob) == (True, "")
    saved_fob = json.loads(ob_fresh_path.read_text(encoding="utf-8"))
    assert saved_fob["tierId"] == "gcp-ge-standard-tier"
    assert saved_fob["cloudaicompanionProject"] == "proj-new-seat"


def test_agy_161_force_sends_logout_and_no_oauth_method_fails_cleanly(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    agy_161_methods = [
        {"id": "oauth-personal", "name": "Continue with Google"},
        {"id": "gemini-api-key", "name": "Gemini API key"},
        {"id": "agent-platform", "name": "Gemini Enterprise Agent Platform"},
    ]
    monkeypatch.setattr(agy_login.sys, "platform", "darwin")

    # 1. force=True sends logout before authenticate, and tolerates -32601 on older agy builds.
    for logout_ok, tag in ((True, "161"), (False, "legacy")):
        cfg = tmp_path / f"cfg-{tag}"
        cfg.mkdir()
        rpc_log = tmp_path / f"rpc-{tag}.jsonl"
        agy_bin = _make_fake_acp_login_agy(
            tmp_path / f"bin-{tag}" / "agy",
            auth_methods=agy_161_methods,
            accepted_methods=("oauth-personal",),
            auth_result={"_meta": {"antigravity": {"tier": {"id": "gcp-ge-standard-tier", "name": "GE Standard"}}}},
            logout_supported=logout_ok,
            log_path=rpc_log,
        )
        env = _env(tmp_path, cfg, agy_bin, CC_AGY_TOKEN_IN_KEYCHAIN="1")
        ok, reason = agy_login.try_acp_business_browser_login(str(agy_bin), env=env, timeout_seconds=10, force=True)
        assert (ok, reason) == (True, ""), tag
        methods = [json.loads(ln)["method"] for ln in rpc_log.read_text(encoding="utf-8").splitlines()]
        assert methods == ["initialize", "logout", "authenticate"], tag

    # 2. Server advertising only agent-platform/gemini-api-key (no OAuth) never sends authenticate.
    cfg_no_oauth = tmp_path / "cfg-no-oauth"
    cfg_no_oauth.mkdir()
    rpc_log_no = tmp_path / "rpc-no-oauth.jsonl"
    agy_no_oauth = _make_fake_acp_login_agy(
        tmp_path / "bin-no-oauth" / "agy",
        auth_methods=[
            {"id": "gemini-api-key", "name": "Gemini API key"},
            {"id": "agent-platform", "name": "Gemini Enterprise Agent Platform"},
        ],
        accepted_methods=(),
        log_path=rpc_log_no,
    )
    env_no = _env(tmp_path, cfg_no_oauth, agy_no_oauth, CC_AGY_TOKEN_IN_KEYCHAIN="1")
    ok_no, reason_no = agy_login.try_acp_business_browser_login(str(agy_no_oauth), env=env_no, timeout_seconds=10)
    assert ok_no is False
    assert "--enterprise-adc" in reason_no
    assert [json.loads(ln)["method"] for ln in rpc_log_no.read_text(encoding="utf-8").splitlines()] == ["initialize"]

    # 3. CC_AGY_REQUIRE_GE_TIER=1 rejects empty {} oauth-personal response with no enterprise tier signal.
    cfg_req = tmp_path / "cfg-req"
    cfg_req.mkdir()
    agy_empty = _make_fake_acp_login_agy(
        tmp_path / "bin-empty" / "agy",
        auth_methods=agy_161_methods,
        accepted_methods=("oauth-personal",),
        auth_result={},
    )
    env_req = _env(tmp_path, cfg_req, agy_empty, CC_AGY_TOKEN_IN_KEYCHAIN="1", CC_AGY_REQUIRE_GE_TIER="1")
    ok_req, reason_req = agy_login.try_acp_business_browser_login(str(agy_empty), env=env_req, timeout_seconds=10)
    assert ok_req is False
    assert "CC_AGY_REQUIRE_GE_TIER=1" in reason_req
    assert not (cfg_req / "cache" / "onboarding.json").exists()

    # 4. Cycle-2 --force switch from enterprise to rejected consumer clears stale onboarding.json,
    #    legacy settings.json onboarding keys, and any pre-existing token file.
    cfg_sw = tmp_path / "cfg-switch"
    cfg_sw.mkdir()
    _write_onboarding(cfg_sw, project="proj-old", tier="gcp-ge-plus-tier")
    _write_valid_token(cfg_sw)
    (cfg_sw / "settings.json").write_text(
        json.dumps(
            {
                "enterpriseOnboardingComplete": True,
                "tierId": "gcp-ge-plus-tier",
                "cloudaicompanionProject": "proj-legacy",
                "theme": "dark",
            }
        ),
        encoding="utf-8",
    )
    rpc_log_sw = tmp_path / "rpc-switch.jsonl"
    agy_sw = _make_fake_acp_login_agy(
        tmp_path / "bin-switch" / "agy",
        auth_methods=agy_161_methods,
        accepted_methods=("oauth-personal",),
        auth_result={"_meta": {"antigravity": {"tier": {"id": "g1-pro-tier", "name": "Google AI Pro"}}}},
        log_path=rpc_log_sw,
    )
    env_sw = _env(tmp_path, cfg_sw, agy_sw, CC_AGY_TOKEN_IN_KEYCHAIN="1")
    ok_sw, reason_sw = agy_login.try_acp_business_browser_login(str(agy_sw), env=env_sw, timeout_seconds=10, force=True)
    assert ok_sw is False
    assert "g1-pro-tier" in reason_sw
    assert not (cfg_sw / "cache" / "onboarding.json").exists()
    assert not (cfg_sw / "antigravity-oauth-token").exists()
    saved_settings = json.loads((cfg_sw / "settings.json").read_text(encoding="utf-8"))
    assert saved_settings == {"theme": "dark"}
    sw_methods = [json.loads(ln)["method"] for ln in rpc_log_sw.read_text(encoding="utf-8").splitlines()]
    assert sw_methods == ["initialize", "logout", "authenticate", "logout"]
    next_st = agy_cli.inspect_agy_cli_offline(env_sw)
    assert next_st["ok"] is False
    assert next_st["tier_id"] is None

    # 5. --force fails cleanly on non--32601 logout errors (e.g. -32603) without calling authenticate.
    cfg_lerr = tmp_path / "cfg-lerr"
    cfg_lerr.mkdir()
    rpc_log_lerr = tmp_path / "rpc-lerr.jsonl"
    agy_lerr = _make_fake_acp_login_agy(
        tmp_path / "bin-lerr" / "agy",
        auth_methods=agy_161_methods,
        accepted_methods=("oauth-personal",),
        auth_result={"_meta": {"antigravity": {"tier": {"id": "gcp-ge-plus-tier"}}}},
        logout_supported=False,
        log_path=rpc_log_lerr,
    )
    agy_lerr.write_text(
        agy_lerr.read_text(encoding="utf-8").replace("-32601", "-32603").replace("Method not found", "Keychain locked"),
        encoding="utf-8",
    )
    env_lerr = _env(tmp_path, cfg_lerr, agy_lerr, CC_AGY_TOKEN_IN_KEYCHAIN="1")
    ok_lerr, reason_lerr = agy_login.try_acp_business_browser_login(str(agy_lerr), env=env_lerr, timeout_seconds=10, force=True)
    assert ok_lerr is False
    assert "Keychain locked" in reason_lerr
    assert [json.loads(ln)["method"] for ln in rpc_log_lerr.read_text(encoding="utf-8").splitlines()] == [
        "initialize",
        "logout",
    ]


def test_agy_login_status_and_doctor_human_show_active_auth_mode(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
):
    from server.doctor import format_doctor_human, run_doctor

    cfg = tmp_path / "cfg"
    _write_valid_token(cfg)
    _write_onboarding(cfg, project="proj-alpha")
    fake_bearer = "ya" + "29.secret-leak-test"
    fake_refresh = "1//" + "0gEXAMPLE_REFRESH_TOKEN_12345"
    fake_jwt = "eyJ" + "hbGciOiJSUzI1NiJ9.eyJzdWIiOiIxMjMifQ.SIGVALUE"
    fake_secret = "GOCSPX-" + "syntheticClientSecret99"
    agy_bin = _make_fake_acp_login_agy(
        tmp_path / "bin" / "agy",
        version="1.6.1",
        live_status_output=(
            "Signed in as dev@example.com "
            f"(Google Cloud / Enterprise, project: proj-alpha, tier: gcp-ge-plus-tier) "
            f"Bearer {fake_bearer} refresh_token={fake_refresh} id_token={fake_jwt} "
            f"client_secret={fake_secret} https://auth.example/cb?state=STATETOK&code=4/0AUTHCODE12345"
        ),
    )
    env = _env(tmp_path, cfg, agy_bin, CC_AGY_TOKEN_IN_KEYCHAIN="0", CC_AGY_AUTH_MODE="gemini_enterprise")

    st = agy_login.get_auth_status(env, live=True)
    assert st["ok"] is True
    assert st["active_auth_mode"] == "gemini_enterprise"
    assert st["configured_auth_mode"] == "gemini_enterprise"
    assert st["tier_id"] == "gcp-ge-plus-tier"
    assert st["tier_verified_enterprise"] is True
    assert st["project"] == "proj-alpha"
    assert st["agy_live_status"]["ok"] is True
    live_out = st["agy_live_status"]["output"]
    assert "Google Cloud / Enterprise" in live_out
    for secret in (fake_bearer, fake_refresh, fake_jwt, fake_secret, "STATETOK", "4/0AUTHCODE12345"):
        assert secret not in live_out
    extra_redacted = agy_login._redact_live_status_output(
        '{"apiKey":"opaqueKeyC","token":"syntheticOpaqueValue","Authorization":"Basic ZmFrZTp0ZXN0",'
        '"access_token":"Bearer syntheticValue"} x-goog-api-key: SECRET_HDR Authorization: Basic dXNlcjpwYXNz '
        "password=hunter2SECRET https://x.example/#state=FRAGSTATE | Basic plan | Token: valid (expires in 52m)"
    )
    for leaked in (
        "opaqueKeyC",
        "syntheticOpaqueValue",
        "ZmFrZTp0ZXN0",
        "syntheticValue",
        "SECRET_HDR",
        "dXNlcjpwYXNz",
        "hunter2SECRET",
        "FRAGSTATE",
    ):
        assert leaked not in extra_redacted
    assert "Basic plan" in extra_redacted
    assert "Token: valid" in extra_redacted

    # Misconfigured/invalid CC_AGY_AUTH_MODE must return ok=False and surface auth_error.
    st_bad = agy_login.get_auth_status({**env, "CC_AGY_AUTH_MODE": "bogus-mode"})
    assert st_bad["ok"] is False
    assert st_bad["active_auth_mode"] is None
    assert st_bad["error"]

    st_missing_key = agy_login.get_auth_status({**env, "CC_AGY_AUTH_MODE": "api_key"})
    assert st_missing_key["ok"] is False
    assert st_missing_key["error"]

    # Non-GE active mode reports its own project and omits irrelevant agy install remediation.
    st_vertex = agy_login.get_auth_status(
        {**env, "CC_AGY_AUTH_MODE": "vertex", "GOOGLE_CLOUD_PROJECT": "vertex-real-proj"}
    )
    assert st_vertex["ok"] is True
    assert st_vertex["active_auth_mode"] == "vertex"
    assert st_vertex["project"] == "vertex-real-proj"
    assert st_vertex["remediation"] is None

    # CLI `--status --json` takes precedence even when commands/login.md passes `--start --json --status`.
    monkeypatch.setattr(agy_login, "_apply_host_settings_to_environ", lambda: None)
    for k, v in env.items():
        monkeypatch.setenv(k, v)
    rc = agy_login.main(["--start", "--json", "--status"])
    assert rc == 0
    cli_payload = json.loads(capsys.readouterr().out)
    assert cli_payload["active_auth_mode"] == "gemini_enterprise"
    assert cli_payload["project"] == "proj-alpha"

    doc = run_doctor(workspace_root=tmp_path, env=env)
    human = format_doctor_human(doc)
    assert "project=proj-alpha" in human
    assert "verified_enterprise=True" in human
    assert "source=token_file" in human


def test_consumer_reauth_auto_forces_logout_and_clears_stale_cache(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Unified agy 1.6.1+ silently reuses cached consumer auth unless ACP logout precedes authenticate."""
    from server import agy_cli, agy_login

    monkeypatch.setattr(agy_login, "_keychain_without_fallback", lambda _src: True)

    agy_161_methods = [
        {"id": "oauth-personal", "name": "Continue with Google"},
        {"id": "gemini-api-key", "name": "Gemini API key"},
        {"id": "agent-platform", "name": "Gemini Enterprise Agent Platform"},
    ]

    # Stateful fake agy: before `logout` returns cached free-tier; after `logout` returns GE Standard.
    def _make_stateful_agy(path: Path, log_path: Path) -> Path:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(
            "#!/usr/bin/env python3\n"
            "import json, sys\n"
            f"log_path = {str(log_path)!r}\n"
            f"methods = {agy_161_methods!r}\n"
            "args = sys.argv[1:]\n"
            "if '--version' in args:\n"
            "    print('1.6.1')\n"
            "    sys.exit(0)\n"
            "if '--help' in args:\n"
            "    print('Antigravity CLI --output-format --mode')\n"
            "    sys.exit(0)\n"
            "logged_out = False\n"
            "for line in sys.stdin:\n"
            "    req = json.loads(line)\n"
            "    with open(log_path, 'a', encoding='utf-8') as fh:\n"
            "        fh.write(json.dumps(req) + '\\n')\n"
            "    m, rid = req.get('method'), req.get('id')\n"
            "    if m == 'initialize':\n"
            "        res = {'protocolVersion': 1, 'authMethods': methods}\n"
            "    elif m == 'logout':\n"
            "        logged_out = True\n"
            "        res = {}\n"
            "    elif m == 'authenticate':\n"
            "        tier = {'id': 'gcp-ge-standard-tier', 'name': 'GE'} if logged_out else {'id': 'free-tier', 'name': 'Free'}\n"
            "        res = {'_meta': {'antigravity': {'tier': tier}}}\n"
            "    else:\n"
            "        res = {}\n"
            "    sys.stdout.write(json.dumps({'jsonrpc': '2.0', 'id': rid, 'result': res}) + '\\n')\n"
            "    sys.stdout.flush()\n",
            encoding="utf-8",
        )
        path.chmod(0o755)
        return path

    # 1. Both start_two_step_login (force=False) and run_interactive_or_url_login (force=False)
    #    must send `logout` before `authenticate` when consumer_account_detected is True.
    for entry_tag in ("two_step", "interactive"):
        cfg = tmp_path / f"cfg-{entry_tag}"
        (cfg / "cache").mkdir(parents=True)
        (cfg / "cache" / "onboarding.json").write_text(json.dumps({"consumerOnboardingComplete": True}), encoding="utf-8")
        rpc_log = tmp_path / f"rpc-{entry_tag}.jsonl"
        agy_bin = _make_stateful_agy(tmp_path / f"bin-{entry_tag}" / "agy", rpc_log)
        env = _env(tmp_path, cfg, agy_bin, CC_AGY_TOKEN_IN_KEYCHAIN="1")
        env.pop("PYTEST_CURRENT_TEST", None)
        if entry_tag == "two_step":
            res = agy_login.start_two_step_login(env, force=False)
            assert res["ok"] is True, res
        else:
            rc = agy_login.run_interactive_or_url_login(env=env, browser_timeout_seconds=10.0, force=False)
            assert rc == 0
        methods = [json.loads(ln)["method"] for ln in rpc_log.read_text(encoding="utf-8").splitlines()]
        assert methods == ["initialize", "logout", "authenticate"], (entry_tag, methods)

    # 2. When a consumer session is rejected and cleanup ACP logout succeeds, remove stale consumer
    #    onboarding.json so offline inspection does not keep reporting auth_configured=True.
    cfg_rej = tmp_path / "cfg-rej"
    (cfg_rej / "cache").mkdir(parents=True)
    (cfg_rej / "cache" / "onboarding.json").write_text(json.dumps({"consumerOnboardingComplete": True}), encoding="utf-8")
    agy_rej = _make_fake_acp_login_agy(
        tmp_path / "bin-rej" / "agy",
        auth_methods=agy_161_methods,
        accepted_methods=("oauth-personal",),
        auth_result={"_meta": {"antigravity": {"tier": {"id": "free-tier", "name": "Free"}}}},
        logout_supported=True,
    )
    env_rej = _env(tmp_path, cfg_rej, agy_rej, CC_AGY_TOKEN_IN_KEYCHAIN="1")
    ok_rej, reason_rej = agy_login.try_acp_business_browser_login(str(agy_rej), env=env_rej, timeout_seconds=10)
    assert ok_rej is False
    assert "free-tier" in reason_rej
    assert "without an assigned Gemini Enterprise license" in reason_rej
    assert not (cfg_rej / "cache" / "onboarding.json").exists()
    assert agy_cli.inspect_agy_cli_offline(env_rej)["auth_configured"] is False

    # 3. When cleanup ACP logout is unsupported (-32601) on non-force rejection, keep consumer
    #    onboarding.json intact so offline status still reflects the active keychain session.
    cfg_leg = tmp_path / "cfg-leg"
    (cfg_leg / "cache").mkdir(parents=True)
    (cfg_leg / "cache" / "onboarding.json").write_text(json.dumps({"consumerOnboardingComplete": True}), encoding="utf-8")
    agy_leg = _make_fake_acp_login_agy(
        tmp_path / "bin-leg" / "agy",
        auth_methods=agy_161_methods,
        accepted_methods=("oauth-personal",),
        auth_result={"_meta": {"antigravity": {"tier": {"id": "free-tier", "name": "Free"}}}},
        logout_supported=False,
    )
    env_leg = _env(tmp_path, cfg_leg, agy_leg, CC_AGY_TOKEN_IN_KEYCHAIN="1")
    ok_leg, _ = agy_login.try_acp_business_browser_login(str(agy_leg), env=env_leg, timeout_seconds=10)
    assert ok_leg is False
    assert (cfg_leg / "cache" / "onboarding.json").is_file()

    # 4. With CC_AGY_ALLOW_CONSUMER_AGY=1, a saved consumer session stays signed in without logout.
    rpc_log_opt = tmp_path / "rpc-opt.jsonl"
    agy_opt = _make_stateful_agy(tmp_path / "bin-opt" / "agy", rpc_log_opt)
    env_opt = _env(tmp_path, cfg_leg, agy_opt, CC_AGY_TOKEN_IN_KEYCHAIN="1", CC_AGY_ALLOW_CONSUMER_AGY="1")
    res_opt = agy_login.start_two_step_login(env_opt, force=False)
    assert res_opt["ok"] is True and res_opt.get("already_signed_in") is True
    assert not rpc_log_opt.exists()

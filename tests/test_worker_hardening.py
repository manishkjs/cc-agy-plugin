"""Tests for worker sandboxing, attempt accounting, fail-closed seats, and policy hardening."""

from __future__ import annotations

import json
import logging
import os
from pathlib import Path
import stat
import subprocess
import sys
import textwrap
from typing import Any, Mapping

import pytest

from server import agy_cli, bifrost_policy, worker_sandbox
from server.agy_cli import (
    EnterpriseSeatError,
    _BoundedLedger,
    build_agy_subprocess_env,
    inspect_agy_cli_offline,
    run_agy_cli_ask,
    run_agy_cli_worker,
)
from server.bifrost_policy import cel_selects_policy_routed, enforce_agy_model_policy, inspect_bifrost_policy
from server.install import _merge_opencode_env, build_enterprise_env
from server.jobs import JobManager
from server.receipts import ReceiptStore
from server.worker_sandbox import (
    WorkerSandboxError,
    build_bwrap_prefix,
    build_seatbelt_profile,
    git_guard_environment,
    inspect_worker_sandbox,
    plan_worker_sandbox,
    resolve_sandbox_mode,
)

POLICY_URL = "https://bifrost.internal.example.com"
# A real path outside /tmp (which the sandbox makes private), used to prove writes are blocked.
_OUTSIDE_PROBE = Path(__file__).resolve().parent / ".sandbox-write-probe"


def _bwrap_usable() -> bool:
    worker_sandbox.clear_probe_cache()
    backend, _, _ = worker_sandbox.detect_sandbox_backend({})
    return backend == worker_sandbox.BACKEND_BWRAP


requires_bwrap = pytest.mark.skipif(
    not sys.platform.startswith("linux") or not _bwrap_usable(), reason="bubblewrap is not usable here"
)


@pytest.fixture(autouse=True)
def _reset_caches():
    worker_sandbox.clear_probe_cache()
    bifrost_policy.clear_policy_cache()
    agy_cli._MODEL_FALLBACK_CACHE.clear()
    yield
    worker_sandbox.clear_probe_cache()
    bifrost_policy.clear_policy_cache()


def _make_fake_agy(bin_path: Path, body: str) -> Path:
    script = (
        "#!/usr/bin/env python3\nimport json\nimport os\nimport sys\nimport time\n\n"
        "argv = sys.argv[1:]\n"
        'if "--help" in argv or "-h" in argv:\n'
        '    sys.stderr.write("Usage: agy [options]\\n  --output-format string\\n  --mode string\\n")\n'
        "    raise SystemExit(0)\n"
        'if "--version" in argv or "-version" in argv:\n'
        '    sys.stdout.write("1.5.18\\n")\n'
        "    raise SystemExit(0)\n" + textwrap.dedent(body)
    )
    bin_path.parent.mkdir(parents=True, exist_ok=True)
    bin_path.write_text(script, encoding="utf-8")
    bin_path.chmod(bin_path.stat().st_mode | stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH)
    return bin_path


def _home_with_secrets(tmp_path: Path) -> Path:
    home = tmp_path / "home"
    (home / ".ssh").mkdir(parents=True)
    (home / ".ssh" / "id_ed25519").write_text("PRIVATE-KEY-BYTES", encoding="utf-8")
    (home / ".netrc").write_text("machine example.com password hunter2", encoding="utf-8")
    (home / ".cache").mkdir()
    (home / "notes.txt").write_text("outside the repo", encoding="utf-8")
    return home


def _workspace(tmp_path: Path, job: str = "job-1") -> Path:
    workspace = tmp_path / "data" / "worktrees" / job
    workspace.mkdir(parents=True)
    (workspace / "app.py").write_text("VALUE = 1\n", encoding="utf-8")
    return workspace


# ---------------------------------------------------------------------------
# P0. OS sandbox for write workers
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("raw", "expected"),
    [("", "auto"), ("auto", "auto"), ("ON", "auto"), ("required", "required"), ("strict", "required"),
     ("off", "off"), ("0", "off")],
)
def test_sandbox_mode_values(raw: str, expected: str, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("CC_AGY_WORKER_SANDBOX", raising=False)
    assert resolve_sandbox_mode({"CC_AGY_WORKER_SANDBOX": raw}) == expected


def test_unknown_sandbox_mode_is_rejected() -> None:
    with pytest.raises(ValueError, match="CC_AGY_WORKER_SANDBOX"):
        resolve_sandbox_mode({"CC_AGY_WORKER_SANDBOX": "maybe"})


def test_without_a_backend_auto_drops_permission_skipping_and_required_refuses(tmp_path: Path) -> None:
    workspace = _workspace(tmp_path)
    missing = {"CC_AGY_BWRAP_BIN": str(tmp_path / "no-such-bwrap"), "CC_AGY_WORKER_SANDBOX": "auto"}

    auto_plan = plan_worker_sandbox(workspace_dir=workspace, config_dir=tmp_path / "cfg", env=missing)
    off_plan = plan_worker_sandbox(
        workspace_dir=workspace, config_dir=tmp_path / "cfg", env={**missing, "CC_AGY_WORKER_SANDBOX": "off"}
    )

    assert auto_plan.backend is None and auto_plan.skip_permissions is False
    assert "denied_actions" in str(auto_plan.warning) and auto_plan.wrap(["agy"]) == ["agy"]
    assert off_plan.skip_permissions is True and "off" in str(off_plan.warning)
    if sys.platform.startswith("linux"):
        with pytest.raises(WorkerSandboxError, match="required"):
            plan_worker_sandbox(
                workspace_dir=workspace, config_dir=tmp_path / "cfg", env={**missing, "CC_AGY_WORKER_SANDBOX": "required"}
            )
        assert inspect_worker_sandbox({**missing, "CC_AGY_WORKER_SANDBOX": "required"})["error"]


def test_bwrap_arguments_hide_secrets_and_bind_only_the_repo_copy(tmp_path: Path) -> None:
    home = _home_with_secrets(tmp_path)
    workspace = _workspace(tmp_path)
    config_dir = home / ".gemini" / "antigravity-cli"
    config_dir.mkdir(parents=True)
    adc = home / ".config" / "gcloud" / "application_default_credentials.json"
    adc.parent.mkdir(parents=True)
    adc.write_text("{}", encoding="utf-8")

    args = build_bwrap_prefix("bwrap", workspace=workspace, config_dir=config_dir, home=home, adc_path=adc)
    joined = " ".join(args)

    assert args[1:4] == ["--ro-bind", "/", "/"] and args[-1] == "--"
    assert f"--tmpfs {home / '.ssh'}" in joined and f"--tmpfs {home / '.cache'}" in joined
    assert f"--tmpfs {home / '.config' / 'gcloud'}" in joined and f"--ro-bind {adc} {adc}" in joined
    assert f"--dev-bind /dev/null {home / '.netrc'}" in joined
    assert f"--tmpfs {tmp_path / 'data'}" in joined
    assert joined.index(f"--tmpfs {tmp_path / 'data'}") < joined.index(f"--bind {workspace} {workspace}")
    assert f"--bind {config_dir} {config_dir}" in joined and "--unshare-pid" in args and "--die-with-parent" in args


def test_seatbelt_profile_denies_writes_and_secret_reads(tmp_path: Path) -> None:
    home = Path("/Users/dev")
    workspace = Path("/Users/dev/.cache/cc-agy-plugin/abc/worktrees/job-1")

    profile = build_seatbelt_profile(workspace=workspace, config_dir=home / ".gemini/antigravity-cli", home=home, adc_path=None)

    assert profile.startswith("(version 1)\n(allow default)\n(deny file-write*)")
    assert f'(subpath "{workspace}")' in profile and '(subpath "/Users/dev/.ssh")' in profile
    assert '(literal "/Users/dev/.netrc")' in profile
    assert profile.rstrip().endswith(f'(allow file-read* (subpath "{workspace}"))')


@requires_bwrap
def test_real_bwrap_blocks_writes_and_secret_reads_outside_the_repo_copy(tmp_path: Path) -> None:
    home = _home_with_secrets(tmp_path)
    workspace = _workspace(tmp_path)
    _workspace(tmp_path, "job-2")
    config_dir = tmp_path / "agy-cfg"
    plan = plan_worker_sandbox(
        workspace_dir=workspace, config_dir=config_dir, env={"HOME": str(home), "CC_AGY_WORKER_SANDBOX": "auto"}
    )
    probe = textwrap.dedent(
        f"""
        import os
        def attempt(fn):
            try:
                fn()
                return "ok"
            except OSError as exc:
                return type(exc).__name__
        print(attempt(lambda: open("app.py", "w").write("VALUE = 2\\n")))
        print(attempt(lambda: open({str(_OUTSIDE_PROBE)!r}, "w").write("x")))
        print(attempt(lambda: open({str(config_dir / 'state.log')!r}, "w").write("x")))
        print(os.path.exists({str(home / '.ssh' / 'id_ed25519')!r}))
        print(open({str(home / '.netrc')!r}).read() == "")
        print(os.path.exists({str(tmp_path / 'data' / 'worktrees' / 'job-2' / 'app.py')!r}))
        print(attempt(lambda: open("/tmp/scratch", "w").write("x")))
        """
    )

    try:
        proc = subprocess.run(plan.wrap([sys.executable, "-c", probe]), cwd=workspace, capture_output=True, text=True,
                              timeout=30, check=False)
        probe_escaped = _OUTSIDE_PROBE.exists()
    finally:
        _OUTSIDE_PROBE.unlink(missing_ok=True)

    assert proc.returncode == 0, proc.stderr
    assert plan.backend == "bwrap" and plan.skip_permissions is True
    assert proc.stdout.split() == ["ok", "OSError", "ok", "False", "True", "False", "ok"]
    assert (workspace / "app.py").read_text(encoding="utf-8") == "VALUE = 2\n"
    assert probe_escaped is False


@requires_bwrap
def test_write_worker_runs_inside_bwrap_with_permission_skipping(tmp_path: Path) -> None:
    home = _home_with_secrets(tmp_path)
    workspace = _workspace(tmp_path)
    config_dir = tmp_path / "agy-cfg"
    fake_agy = _make_fake_agy(
        tmp_path / "agy-bin" / "agy",
        f"""
        prompt = sys.stdin.read()
        open("app.py", "w").write("VALUE = 2\\n")
        try:
            open({str(_OUTSIDE_PROBE)!r}, "w").write("escaped")
            outside = "written"
        except OSError:
            outside = "blocked"
        with open({str(config_dir / 'argv.json')!r}, "w") as fh:
            json.dump({{"argv": argv, "outside": outside}}, fh)
        print(json.dumps({{"event": "result", "result": {{"status": "SUCCESS", "conversation_id": "c1",
              "num_turns": 1, "response": "done", "usage": {{"input_tokens": 10, "output_tokens": 2}}}}}}), flush=True)
        """,
    )

    try:
        out = run_agy_cli_worker(
            {
                "workspace_dir": str(workspace),
                "prompt": "Bump VALUE",
                "env": {"HOME": str(home), "PATH": os.defpath, "CC_AGY_CLI_BIN": str(fake_agy),
                        "CC_AGY_CLI_CONFIG_DIR": str(config_dir), "CC_AGY_WORKER_SANDBOX": "auto"},
            }
        )
        probe_escaped = _OUTSIDE_PROBE.exists()
    finally:
        _OUTSIDE_PROBE.unlink(missing_ok=True)
    record = json.loads((config_dir / "argv.json").read_text(encoding="utf-8"))

    assert out["worker_sandbox"] == {"mode": "auto", "backend": "bwrap", "skip_permissions": True}
    assert out["containment_warning"] is None
    assert "--dangerously-skip-permissions" in record["argv"] and record["outside"] == "blocked"
    assert (workspace / "app.py").read_text(encoding="utf-8") == "VALUE = 2\n"
    assert probe_escaped is False


def test_write_worker_without_a_sandbox_does_not_skip_permissions(tmp_path: Path) -> None:
    workspace = _workspace(tmp_path)
    config_dir = tmp_path / "agy-cfg"
    fake_agy = _make_fake_agy(
        config_dir / "bin" / "agy",
        f"""
        _ = sys.stdin.read()
        open({str(config_dir / 'argv.json')!r}, "w").write(json.dumps(argv))
        print(json.dumps({{"event": "result", "result": {{"status": "SUCCESS", "num_turns": 1, "response": "ok"}}}}))
        """,
    )

    out = run_agy_cli_worker(
        {
            "workspace_dir": str(workspace),
            "prompt": "Bump VALUE",
            "env": {"PATH": os.defpath, "CC_AGY_CLI_BIN": str(fake_agy), "CC_AGY_CLI_CONFIG_DIR": str(config_dir),
                    "CC_AGY_BWRAP_BIN": str(tmp_path / "no-such-bwrap"), "CC_AGY_WORKER_SANDBOX": "auto"},
        }
    )

    assert "--dangerously-skip-permissions" not in json.loads((config_dir / "argv.json").read_text(encoding="utf-8"))
    assert out["worker_sandbox"]["backend"] is None and "denied_actions" in out["containment_warning"]


def test_subprocess_env_drops_credential_agents_and_blocks_remote_git(tmp_path: Path) -> None:
    env = build_agy_subprocess_env(
        {
            "PATH": os.defpath,
            "HOME": str(tmp_path),
            "SSH_AUTH_SOCK": "/run/agent.sock",
            "GPG_AGENT_INFO": "/run/gpg",
            "GIT_ASKPASS": "/usr/bin/askpass",
            "SSH_ASKPASS": "/usr/bin/ssh-askpass",
            "GIT_SSH_COMMAND": "ssh -i key",
            "GIT_CONFIG_COUNT": "1",
            "GIT_CONFIG_KEY_0": "credential.helper",
            "GIT_CONFIG_VALUE_0": "store",
        }
    )

    for removed in ("SSH_AUTH_SOCK", "GPG_AGENT_INFO", "GIT_ASKPASS", "SSH_ASKPASS", "GIT_SSH_COMMAND"):
        assert removed not in env
    assert env["GIT_CONFIG_KEY_0"] == "credential.helper" and env["GIT_CONFIG_VALUE_0"] == ""
    assert env["GIT_TERMINAL_PROMPT"] == "0"
    assert int(env["GIT_CONFIG_COUNT"]) == len([k for k in env if k.startswith("GIT_CONFIG_KEY_")])


def test_git_guard_blocks_push_and_network_but_keeps_local_work(tmp_path: Path) -> None:
    remote = tmp_path / "remote.git"
    subprocess.run(["git", "init", "--bare", "-q", str(remote)], check=True)
    repo = tmp_path / "repo"
    repo.mkdir()
    base_env = {"PATH": os.environ.get("PATH", os.defpath), "HOME": str(tmp_path), "GIT_CONFIG_NOSYSTEM": "1"}
    guarded = {**base_env, **git_guard_environment()}

    def git(*args: str, env: Mapping[str, str]) -> subprocess.CompletedProcess[str]:
        return subprocess.run(["git", "-c", "user.email=t@e.st", "-c", "user.name=T", *args], cwd=repo, env=dict(env),
                              capture_output=True, text=True, check=False)

    assert git("init", "-q", "-b", "main", env=base_env).returncode == 0
    (repo / "a.txt").write_text("1\n", encoding="utf-8")
    assert git("add", "a.txt", env=guarded).returncode == 0
    assert git("commit", "-qm", "local commit", env=guarded).returncode == 0
    assert git("remote", "add", "origin", str(remote), env=guarded).returncode == 0

    blocked_push = git("push", "origin", "main", env=guarded)
    blocked_https = git("ls-remote", "https://example.com/repo.git", env=guarded)
    allowed_push = git("push", "origin", "main", env=base_env)

    assert blocked_push.returncode != 0 and "transport 'cc-agy-push-blocked' not allowed" in blocked_push.stderr
    assert blocked_https.returncode != 0
    assert allowed_push.returncode == 0


@requires_bwrap
def test_doctor_reports_the_active_sandbox() -> None:
    report = inspect_worker_sandbox({"CC_AGY_WORKER_SANDBOX": "auto"})
    assert report["mode"] == "auto" and report["backend"] == "bwrap" and report["active"] is True
    assert inspect_worker_sandbox({"CC_AGY_WORKER_SANDBOX": "off"})["active"] is False


# ---------------------------------------------------------------------------
# P1-a / P1-b. Failed attempts count, and one deadline covers the job
# ---------------------------------------------------------------------------

_REROUTE_AGY_BODY = """
    prompt = sys.stdin.read()
    model = argv[argv.index("--model") + 1] if "--model" in argv else ""
    if model == "gemini-flash-missing":
        time.sleep(float(os.environ.get("FAKE_FIRST_SLEEP", "0")))
        print(json.dumps({"event": "step_update", "step_update": {"step_index": 1,
              "tool_info": {"name": "view_file", "parameters": {"path": "a.py"}}}}), flush=True)
        print(json.dumps({"event": "result", "result": {"status": "ERROR",
              "error": "model not recognized as a known model. Available models:\\n  - gemini-3.8-flash-low",
              "usage": {"input_tokens": 300, "output_tokens": 0}}}), flush=True)
        raise SystemExit(1)
    print(json.dumps({"event": "result", "result": {"status": "SUCCESS", "num_turns": 1, "response": "done",
          "usage": {"input_tokens": 100, "output_tokens": 20}}}), flush=True)
"""


def _worker_request(tmp_path: Path, **env_extra: str) -> dict[str, Any]:
    config_dir = tmp_path / "agy-cfg"
    fake_agy = _make_fake_agy(config_dir / "bin" / "agy", _REROUTE_AGY_BODY)
    return {
        "workspace_dir": str(_workspace(tmp_path)),
        "prompt": "Do the task",
        "model": "gemini-flash-missing",
        "env": {"PATH": os.defpath, "CC_AGY_CLI_BIN": str(fake_agy), "CC_AGY_CLI_CONFIG_DIR": str(config_dir),
                **env_extra},
    }


def test_tokens_and_tool_calls_from_a_rerouted_attempt_are_counted(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(agy_cli, "_is_read_only_worker_request", lambda request: True)

    out = run_agy_cli_worker(_worker_request(tmp_path))

    assert out["usage"]["prompt_token_count"] == 400
    assert out["usage"]["candidates_token_count"] == 20
    assert out["tool_calls"] == [{"name": "view_file", "args": {"path": "a.py"}}]
    assert "gemini-3.8-flash-low" in str(out["reroute_note"])


def test_retries_share_one_deadline(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(agy_cli, "_is_read_only_worker_request", lambda request: True)
    request = _worker_request(tmp_path, FAKE_FIRST_SLEEP="2.4")
    request["timeout_seconds"] = 3

    with pytest.raises(TimeoutError, match="whole 3s timeout") as excinfo:
        run_agy_cli_worker(request)

    assert excinfo.value.partial_usage["prompt_token_count"] == 300  # type: ignore[attr-defined]


def test_ask_counts_tokens_from_a_rerouted_attempt(tmp_path: Path) -> None:
    fake_agy = _make_fake_agy(
        tmp_path / "bin" / "agy",
        """
        _ = sys.stdin.read()
        model = argv[argv.index("--model") + 1]
        if model == "gemini-flash-missing":
            print(json.dumps({"status": "ERROR", "error": "not recognized as a known model. Available models:\\n"
                              "  - gemini-3.8-flash-low", "usage": {"input_tokens": 50}}))
            raise SystemExit(1)
        print(json.dumps({"status": "SUCCESS", "response": "ok", "usage": {"input_tokens": 70, "output_tokens": 5}}))
        """,
    )

    out = run_agy_cli_ask({"model": "gemini-flash-missing", "prompt": "hi",
                           "env": {"PATH": os.defpath, "CC_AGY_CLI_BIN": str(fake_agy),
                                   "CC_AGY_CLI_CONFIG_DIR": str(tmp_path / "cfg")}})

    assert out["usage"]["prompt_token_count"] == 120 and out["usage"]["candidates_token_count"] == 5


# ---------------------------------------------------------------------------
# P1-c. A requested but invalid ADC seat stops at 0 tokens
# ---------------------------------------------------------------------------


def _service_account_home(tmp_path: Path) -> Path:
    home = tmp_path / "seat-home"
    adc = home / ".config" / "gcloud" / "application_default_credentials.json"
    adc.parent.mkdir(parents=True)
    adc.write_text(json.dumps({"type": "service_account", "quota_project_id": "proj"}), encoding="utf-8")
    cfg = home / ".gemini" / "antigravity-cli"
    (cfg / "cache").mkdir(parents=True)
    (cfg / "cache" / "onboarding.json").write_text(json.dumps({"onboardingComplete": True}), encoding="utf-8")
    return home


def test_invalid_requested_seat_fails_closed_before_any_agy_call(tmp_path: Path) -> None:
    home = _service_account_home(tmp_path)
    calls = tmp_path / "calls.log"
    fake_agy = _make_fake_agy(tmp_path / "bin" / "agy", f"open({str(calls)!r}, 'a').write('called')\n")
    env = {
        "HOME": str(home),
        "PATH": os.defpath,
        "CC_AGY_CLI_BIN": str(fake_agy),
        "CC_AGY_ENTERPRISE_ADC": "true",
        "CC_AGY_TOKEN_IN_KEYCHAIN": "1",
    }

    with pytest.raises(EnterpriseSeatError, match="Nothing was sent"):
        run_agy_cli_worker({"workspace_dir": str(_workspace(tmp_path)), "prompt": "x", "env": env})
    with pytest.raises(EnterpriseSeatError, match="service_account"):
        run_agy_cli_ask({"prompt": "x", "env": env})
    info = inspect_agy_cli_offline(env)

    assert not calls.exists()
    assert info["ok"] is False and "service_account" in info["error"]
    assert info["auth_configured"] is True  # the stale onboarding cache no longer hides the problem


# ---------------------------------------------------------------------------
# P1-d. Reinstalls drop stale enterprise settings
# ---------------------------------------------------------------------------


def test_opencode_reinstall_drops_stale_enterprise_and_sandbox_keys() -> None:
    existing = {"CC_AGY_ENTERPRISE_PROJECT": "old-project", "CC_AGY_WORKER_SANDBOX": "off",
                "CC_AGY_BIFROST_POLICY_URL": "https://old.example.com", "MY_OWN_VAR": "keep"}

    merged = _merge_opencode_env(existing, {"CC_AGY_AUTH_MODE": "gemini_enterprise"})

    assert merged == {"MY_OWN_VAR": "keep", "CC_AGY_AUTH_MODE": "gemini_enterprise"}
    assert build_enterprise_env(worker_sandbox="strict") == {"CC_AGY_WORKER_SANDBOX": "required"}
    with pytest.raises(ValueError, match="--worker-sandbox"):
        build_enterprise_env(worker_sandbox="sometimes")


def test_unsubstituted_user_config_placeholders_are_removed(monkeypatch: pytest.MonkeyPatch) -> None:
    from server.regions import sanitize_placeholder_env

    monkeypatch.setenv("CC_AGY_USERCFG_WORKER_SANDBOX", "${user_config.worker_sandbox}")
    monkeypatch.setenv("CC_AGY_USERCFG_BIFROST_POLICY_URL", "${user_config.bifrost_policy_url}")

    sanitize_placeholder_env()

    assert "CC_AGY_USERCFG_WORKER_SANDBOX" not in os.environ
    assert "CC_AGY_USERCFG_BIFROST_POLICY_URL" not in os.environ


# ---------------------------------------------------------------------------
# P1-e. Bifrost policy: CEL parsing, aliases, visible fallback
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("expression", "selects"),
    [
        ('model == "policy-routed" || model == "agy-cli/policy-routed"', True),
        ('"policy-routed" == model', True),
        ('model in ["x", "agy-cli/policy-routed"]', True),
        ('team == "a" || (model == "policy-routed")', True),
        ('model != "policy-routed"', False),
        ('!(model == "policy-routed")', False),
        ('model == "policy-routed" && team == "a"', False),
        ('model in ["policy-routed-2"]', False),
    ],
)
def test_cel_parsing_accepts_only_positive_matches(expression: str, selects: bool) -> None:
    assert cel_selects_policy_routed(expression) is selects


class _Gateway:
    def __init__(self, *, rules_status: int = 200, rule_model: str = "agy-frontier") -> None:
        self.rules_status = rules_status
        self.rule_model = rule_model

    def __call__(self, url: str, headers: Mapping[str, str], timeout_seconds: float) -> tuple[int, bytes]:
        if url.endswith("/v1/models"):
            models = ["agy-cli/policy-routed", "agy-cli/agy-frontier", "agy-cli/gemini-3.8-flash-low"]
            return 200, json.dumps({"data": [{"id": m} for m in models]}).encode()
        if url.endswith("/api/routing/rules"):
            rules = [
                {"priority": 1, "cel_expression": 'model != "policy-routed"', "targets": [{"model": "wrong-model"}]},
                {"priority": 5, "cel_expression": 'model == "policy-routed"',
                 "targets": [{"model": f"agy-cli/{self.rule_model}"}]},
            ]
            return self.rules_status, json.dumps({"rules": rules}).encode() if self.rules_status == 200 else b""
        if url.endswith("/api/providers/agy-cli"):
            return 200, json.dumps({"keys": [{"aliases": {"agy-frontier": "agy-cli/gemini-4-argon-high"}}]}).encode()
        return 404, b""


def _rules_env(**extra: str) -> dict[str, str]:
    return {"CC_AGY_BIFROST_POLICY_URL": POLICY_URL, "CC_AGY_BIFROST_AGY_VIRTUAL_KEY": "vk",
            "CC_AGY_BIFROST_POLICY_USER": "reader", "CC_AGY_BIFROST_POLICY_PASSWORD": "pw", **extra}


def test_negated_rule_is_skipped_and_tier_alias_is_resolved() -> None:
    verdict = enforce_agy_model_policy("policy-routed", None, _rules_env(), transport=_Gateway())

    assert verdict["model"] == "gemini-4-argon-high"
    assert bifrost_policy.policy_routing_source(POLICY_URL) == "routing_rules"


def test_fallback_after_rejected_credentials_is_logged_and_reported(caplog: pytest.LogCaptureFixture) -> None:
    env = _rules_env(CC_AGY_BIFROST_AGY_POLICY_MODEL="gemini-3.8-flash-low")

    with caplog.at_level(logging.WARNING, logger="server.bifrost_policy"):
        verdict = enforce_agy_model_policy("policy-routed", None, env, transport=_Gateway(rules_status=401))
    bifrost_policy.clear_policy_cache()
    report = inspect_bifrost_policy(env, live=True, transport=_Gateway(rules_status=401))

    assert verdict["model"] == "gemini-3.8-flash-low"
    assert "rules_unauthorized" in caplog.text
    assert report["policy_routed_source"] == "fallback_model_rules_unauthorized"
    assert "Checked on this machine" in report["advisory"]


# ---------------------------------------------------------------------------
# P2. Bounded ledger, estimated usage, one process scan per kill
# ---------------------------------------------------------------------------


def test_conversation_ledger_keeps_only_recent_entries() -> None:
    ledger = _BoundedLedger(max_entries=3)
    for idx in range(4):
        ledger[("cfg", f"c{idx}")] = (1, {})
    ledger.get(("cfg", "c1"))
    ledger[("cfg", "c4")] = (1, {})

    assert list(ledger) == [("cfg", "c3"), ("cfg", "c1"), ("cfg", "c4")]
    assert isinstance(agy_cli._CONVERSATION_USAGE_LEDGER, _BoundedLedger)


def test_estimated_usage_is_flagged_on_the_receipt(tmp_path: Path) -> None:
    repo = tmp_path / "repo"
    repo.mkdir()
    for cmd in (["git", "init", "-q", "-b", "main"], ["git", "config", "user.email", "t@e.st"],
                ["git", "config", "user.name", "T"]):
        subprocess.run(cmd, cwd=repo, check=True)
    (repo / "a.py").write_text("A = 1\n", encoding="utf-8")
    subprocess.run(["git", "add", "."], cwd=repo, check=True)
    subprocess.run(["git", "commit", "-qm", "init"], cwd=repo, check=True)
    store = ReceiptStore(workspace_root=repo, data_dir=tmp_path / "data")

    def worker(req: dict[str, Any]) -> dict[str, Any]:
        Path(req["workspace_dir"], "a.py").write_text("A = 2\n", encoding="utf-8")
        return {"text": "done", "usage": {"prompt_token_count": 10, "total_token_count": 10}, "usage_estimated": True}

    jm = JobManager(workspace_root=repo, store=store, worker_backend=worker)
    try:
        result = jm.delegate_start("Set A to 2", project="p", wait=True)
    finally:
        jm.shutdown(wait=True)

    assert store.read_receipt(result["job_id"])["usage_estimated"] is True


@pytest.mark.skipif(not Path("/proc").is_dir(), reason="needs /proc")
def test_process_table_is_scanned_once_per_tree(monkeypatch: pytest.MonkeyPatch) -> None:
    calls: list[int] = []
    real_scan = agy_cli._scan_process_tree

    def counting_scan(root_pid: int, **kwargs: Any) -> set[int]:
        calls.append(root_pid)
        return real_scan(root_pid, **kwargs)

    monkeypatch.setattr(agy_cli, "_scan_process_tree", counting_scan)
    proc = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(30)"], start_new_session=True)

    agy_cli._terminate_process_tree(proc)
    agy_cli._terminate_process_tree(proc)

    assert proc.poll() is not None and len(calls) == 1


def test_symlinked_secrets_and_real_receipt_store_layout_are_masked_in_sandbox(tmp_path: Path) -> None:
    home = tmp_path / "home"
    dotfiles = home / "dotfiles"
    (dotfiles / "ssh").mkdir(parents=True)
    (dotfiles / "ssh" / "id_ed25519").write_text("SECRET-SSH-KEY", encoding="utf-8")
    (dotfiles / "netrc").write_text("machine api.example.com password secret", encoding="utf-8")
    (home / ".ssh").symlink_to(dotfiles / "ssh")
    (home / ".netrc").symlink_to(dotfiles / "netrc")

    repo = tmp_path / "repo"
    repo.mkdir()
    for cmd in (["git", "init", "-q", "-b", "main"], ["git", "config", "user.email", "t@e.st"],
                ["git", "config", "user.name", "T"]):
        subprocess.run(cmd, cwd=repo, check=True)
    (repo / "app.py").write_text("VALUE = 1\n", encoding="utf-8")
    subprocess.run(["git", "add", "."], cwd=repo, check=True)
    subprocess.run(["git", "commit", "-qm", "init"], cwd=repo, check=True)

    data_dir = tmp_path / "plugin-data"
    data_dir.mkdir(parents=True, exist_ok=True)
    (data_dir / ".hmac_key").write_bytes(b"hmac-secret-bytes")
    wt_container = tmp_path / ".cc-agy-worktrees-repo-1234abcd"
    wt1 = wt_container / "job-1"
    wt2 = wt_container / "job-2"
    wt1.mkdir(parents=True)
    wt2.mkdir(parents=True)
    (wt1 / "app.py").write_text("VALUE = 1\n", encoding="utf-8")
    (wt2 / "app.py").write_text("VALUE = 2\n", encoding="utf-8")
    config_dir = home / ".gemini" / "antigravity-cli"
    config_dir.mkdir(parents=True)

    args = build_bwrap_prefix(
        "bwrap",
        workspace=wt1,
        config_dir=config_dir,
        home=home,
        adc_path=None,
        data_dir=data_dir,
    )
    joined = " ".join(args)
    assert f"--tmpfs {(dotfiles / 'ssh').resolve()}" in joined
    assert f"--dev-bind /dev/null {(dotfiles / 'netrc').resolve()}" in joined
    assert f"--tmpfs {data_dir.resolve()}" in joined
    assert f"--tmpfs {wt1.parent.resolve()}" in joined
    assert f"--ro-bind {config_dir / 'settings.json'} {config_dir / 'settings.json'}" in joined
    assert f"--ro-bind {config_dir / 'mcp'} {config_dir / 'mcp'}" in joined

    profile = build_seatbelt_profile(
        workspace=wt1,
        config_dir=config_dir,
        home=home,
        adc_path=None,
        data_dir=data_dir,
    )
    assert f'(subpath "{(dotfiles / "ssh").resolve()}")' in profile
    assert f'(literal "{(dotfiles / "netrc").resolve()}")' in profile
    assert f'(subpath "{data_dir.resolve()}")' in profile
    assert f'(subpath "{wt1.parent.resolve()}")' in profile
    assert f'(literal "{config_dir / "settings.json"}")' in profile

    if _bwrap_usable():
        plan = plan_worker_sandbox(
            workspace_dir=wt1,
            config_dir=config_dir,
            data_dir=data_dir,
            env={"HOME": str(home), "CC_AGY_WORKER_SANDBOX": "auto"},
        )
        probe = textwrap.dedent(
            f"""
            import os
            def can_write(p):
                try:
                    open(p, "w").write("x")
                    return True
                except OSError:
                    return False
            print(os.path.exists({str((dotfiles / 'ssh' / 'id_ed25519').resolve())!r}))
            print(open({str((dotfiles / 'netrc').resolve())!r}).read() == "")
            print(os.path.exists({str((data_dir / '.hmac_key').resolve())!r}))
            print(os.path.exists({str((wt2 / 'app.py').resolve())!r}))
            print(can_write({str(config_dir / 'settings.json')!r}))
            print(can_write({str(config_dir / 'state.log')!r}))
            """
        )
        proc = subprocess.run(plan.wrap([sys.executable, "-c", probe]), cwd=wt1, capture_output=True, text=True, timeout=20, check=False)
        assert proc.returncode == 0, proc.stderr
        assert proc.stdout.split() == ["False", "True", "False", "False", "False", "True"]


def test_pattern_based_secret_env_scrubbing_and_read_only_plan_mode_sandbox(tmp_path: Path) -> None:
    env = build_agy_subprocess_env(
        {
            "HOME": str(tmp_path),
            "PATH": os.defpath,
            "ANTIGRAVITY_OAUTH_TOKEN": "keep-agy-oauth",
            "NPM_TOKEN": "npm-secret",
            "HF_TOKEN": "hf-secret",
            "STRIPE_SECRET_KEY": "sk_live_123",
            "DATABASE_PASSWORD": "db-password",
            "MY_SERVICE_API_KEY": "svc-key",
            "KUBECONFIG": "/tmp/kubeconfig",
            "DOCKER_AUTH_CONFIG": "{}",
            "VAULT_TOKEN": "s.vault",
        }
    )
    assert env.get("ANTIGRAVITY_OAUTH_TOKEN") == "keep-agy-oauth"
    for leaked in (
        "NPM_TOKEN",
        "HF_TOKEN",
        "STRIPE_SECRET_KEY",
        "DATABASE_PASSWORD",
        "MY_SERVICE_API_KEY",
        "KUBECONFIG",
        "DOCKER_AUTH_CONFIG",
        "VAULT_TOKEN",
    ):
        assert leaked not in env

    ws = _workspace(tmp_path)
    cfg = tmp_path / "cfg"
    cfg.mkdir()
    ro_args = build_bwrap_prefix(
        "bwrap", workspace=ws, config_dir=cfg, home=tmp_path, adc_path=None, read_only_workspace=True
    )
    ro_joined = " ".join(ro_args)
    assert f"--ro-bind {ws} {ws}" in ro_joined
    assert f"--bind {ws} {ws}" not in ro_joined


def test_round2_sandbox_config_guards_foreign_conversations_and_ask_media_cleanup(tmp_path: Path) -> None:
    home = tmp_path / "home"
    (home / ".local" / "share" / "opencode").mkdir(parents=True)
    (home / ".local" / "share" / "keyrings").mkdir(parents=True)
    (home / ".config" / "anthropic").mkdir(parents=True)
    (home / ".pgpass").write_text("db:5432:*:postgres:secret", encoding="utf-8")
    (home / "proj").mkdir(parents=True)
    (home / "proj" / ".env").write_text("DOTENV_SECRET=1", encoding="utf-8")
    (home / "code" / "org" / "svc").mkdir(parents=True)
    (home / "code" / "org" / "svc" / ".env").write_text("DEEP_SECRET=1", encoding="utf-8")

    cfg = home / ".gemini" / "antigravity-cli"
    (cfg / "conversations").mkdir(parents=True)
    (cfg / "conversations" / "other.pb").write_text("OTHER_JOB", encoding="utf-8")
    (cfg / "conversations" / "other.db-wal").write_text("OTHER_WAL", encoding="utf-8")
    (cfg / "conversations" / "active.pb").write_text("ACTIVE_JOB", encoding="utf-8")
    (cfg / "conversations" / "active.db-wal").write_text("ACTIVE_WAL", encoding="utf-8")
    (cfg / "brain" / "other").mkdir(parents=True)
    (cfg / "brain" / "other" / "notes.md").write_text("FOREIGN_BRAIN", encoding="utf-8")
    (cfg / "brain" / "active").mkdir(parents=True)
    (cfg / "brain" / "active" / "notes.md").write_text("ACTIVE_BRAIN", encoding="utf-8")
    ws = _workspace(tmp_path)

    args = build_bwrap_prefix(
        "bwrap",
        workspace=ws,
        config_dir=cfg,
        home=home,
        adc_path=None,
        conversation_id="active",
    )
    joined = " ".join(args)
    assert f"--tmpfs {(home / '.local' / 'share' / 'opencode').resolve()}" in joined
    assert f"--tmpfs {(home / '.local' / 'share' / 'keyrings').resolve()}" in joined
    assert f"--tmpfs {(home / '.config' / 'anthropic').resolve()}" in joined
    assert f"--dev-bind /dev/null {(home / '.pgpass').resolve()}" in joined
    assert f"--dev-bind /dev/null {(home / 'proj' / '.env').resolve()}" in joined
    assert f"--dev-bind /dev/null {(home / 'code' / 'org' / 'svc' / '.env').resolve()}" in joined
    assert f"--tmpfs {(cfg / 'brain' / 'other').resolve()}" in joined
    assert f"--tmpfs {(cfg / 'brain' / 'active').resolve()}" not in joined
    assert f"--tmpfs {(cfg / 'brain').resolve()} " not in joined
    assert f"--dev-bind /dev/null {(cfg / 'conversations' / 'other.pb').resolve()}" in joined
    assert f"--dev-bind /dev/null {(cfg / 'conversations' / 'other.db-wal').resolve()}" in joined
    assert f"--dev-bind /dev/null {(cfg / 'conversations' / 'active.pb').resolve()}" not in joined
    assert f"--dev-bind /dev/null {(cfg / 'conversations' / 'active.db-wal').resolve()}" not in joined
    for guarded_sub in ("GEMINI.md", "skills", "extensions", "rules"):
        assert f"--ro-bind {cfg / guarded_sub} {cfg / guarded_sub}" in joined

    with pytest.raises(WorkerSandboxError, match="CC_AGY_WORKER_SANDBOX=required"):
        plan_worker_sandbox(
            workspace_dir=ws,
            config_dir=cfg,
            env={"CC_AGY_BWRAP_BIN": str(tmp_path / "missing-bwrap"), "CC_AGY_WORKER_SANDBOX": "required"},
            read_only_workspace=True,
        )

    fake_agy = _make_fake_agy(
        tmp_path / "bin" / "agy",
        """
        _ = sys.stdin.read()
        print(json.dumps({"status": "SUCCESS", "conversation_id": "c-media", "num_turns": 1,
                          "response": "inspected", "usage": {"input_tokens": 10, "output_tokens": 2}}))
        """,
    )
    state_root = tmp_path / "state"
    env = {
        "PATH": os.defpath,
        "CC_AGY_CLI_BIN": str(fake_agy),
        "CC_AGY_CLI_CONFIG_DIR": str(cfg),
        "CC_AGY_STATE_DIR": str(state_root),
    }
    res = run_agy_cli_ask(
        {
            "prompt": "check image",
            "prompt_prefix": "ctx",
            "prompt_delta": "q1",
            "session_id": "s-media",
            "workspace_root": str(ws),
            "media_parts": [{"inlineData": {"mimeType": "image/heic", "data": "aGVsbG8="}}],
            "env": env,
        }
    )
    assert res["text"] == "inspected"
    assert list(state_root.rglob(".agy_media")) == []


def test_timed_out_ask_captures_partial_usage_and_real_agy_brain_sandbox_smoke(tmp_path: Path) -> None:
    ws = _workspace(tmp_path)
    cfg = tmp_path / "cfg"
    cfg.mkdir()
    state_root = tmp_path / "state"

    fake_agy = _make_fake_agy(
        tmp_path / "bin" / "agy",
        """
        import time
        _ = sys.stdin.read()
        if "--conversation" in argv:
            sys.stdout.write(json.dumps({"usage": {"input_tokens": 260, "cache_read_tokens": 900, "output_tokens": 35}}) + "\\n")
            sys.stdout.flush()
            time.sleep(5.0)
            raise SystemExit(0)
        if os.environ.get("FAKE_AGY_TIMEOUT_FRESH") == "1":
            sys.stdout.write(json.dumps({"usage": {"input_tokens": 310, "output_tokens": 12}}) + "\\n")
            sys.stdout.flush()
            time.sleep(5.0)
            raise SystemExit(0)
        print(json.dumps({
            "status": "SUCCESS",
            "conversation_id": "conv-timeout-delta",
            "num_turns": 1,
            "response": "ok-answer",
            "usage": {"input_tokens": 1000, "output_tokens": 20},
        }))
        """,
    )
    base_env = {
        "PATH": os.defpath,
        "CC_AGY_CLI_BIN": str(fake_agy),
        "CC_AGY_CLI_CONFIG_DIR": str(cfg),
        "CC_AGY_STATE_DIR": str(state_root),
    }
    # Turn 1 succeeds (1000 prompt, 20 output)
    r1 = run_agy_cli_ask(
        {
            "prompt": "full-1",
            "prompt_prefix": "ctx",
            "prompt_delta": "q1",
            "session_id": "s-to",
            "workspace_root": str(ws),
            "timeout_seconds": 3.0,
            "env": base_env,
        }
    )
    assert r1["usage"]["prompt_token_count"] == 1000
    assert r1["usage"]["candidates_token_count"] == 20

    # Turn 2 resumed attempt emits cumulative (1160 prompt, 35 output -> delta 160 prompt, 15 output),
    # times out at 60% budget (~3.6s), and falls back to fresh (1000 prompt, 20 output) -> total 1160 prompt, 35 output!
    r2 = run_agy_cli_ask(
        {
            "prompt": "full-2",
            "prompt_prefix": "ctx",
            "prompt_delta": "q2",
            "session_id": "s-to",
            "workspace_root": str(ws),
            "timeout_seconds": 6.0,
            "env": base_env,
        }
    )
    assert r2["resumed_conversation"] is False
    assert r2["usage"]["prompt_token_count"] == 1160
    assert r2["usage"]["candidates_token_count"] == 35

    # Total timeout on fresh ask still attaches partial_usage onto TimeoutError
    with pytest.raises(TimeoutError) as exc_info:
        run_agy_cli_ask(
            {
                "prompt": "full-3",
                "session_id": "",
                "workspace_root": str(ws),
                "timeout_seconds": 0.4,
                "env": {**base_env, "FAKE_AGY_TIMEOUT_FRESH": "1"},
            }
        )
    assert exc_info.value.partial_usage["prompt_token_count"] == 310  # type: ignore[attr-defined]
    assert exc_info.value.partial_usage["candidates_token_count"] == 12  # type: ignore[attr-defined]

    # Verify --list-settings CLI flag works cleanly
    from server.install import main as install_main

    assert install_main(["--list-settings", "--json"]) == 0

    # If real `agy` and usable `bwrap` exist on this host, verify `agy --version` runs inside the sandbox
    # while keeping active brain/<id> writable and foreign brain/<other> hidden.
    real_agy = Path.home() / ".local" / "bin" / "agy"
    if _bwrap_usable() and real_agy.is_file():
        (cfg / "brain" / "conv-live").mkdir(parents=True, exist_ok=True)
        (cfg / "brain" / "conv-live" / "artifact.md").write_text("KEEP_ME", encoding="utf-8")
        (cfg / "brain" / "conv-other").mkdir(parents=True, exist_ok=True)
        (cfg / "brain" / "conv-other" / "secret.md").write_text("HIDE_ME", encoding="utf-8")
        plan = plan_worker_sandbox(
            workspace_dir=ws,
            config_dir=cfg,
            readonly_paths=(real_agy,),
            conversation_id="conv-live",
            env={"HOME": str(tmp_path), "CC_AGY_WORKER_SANDBOX": "required"},
        )
        ver_proc = subprocess.run(
            plan.wrap([str(real_agy), "--version"]),
            cwd=ws,
            capture_output=True,
            text=True,
            timeout=15,
            check=False,
        )
        assert ver_proc.returncode == 0, ver_proc.stderr
        probe = (
            f"import pathlib; "
            f"a = pathlib.Path({str((cfg / 'brain' / 'conv-live' / 'artifact.md').resolve())!r}); "
            f"o = pathlib.Path({str((cfg / 'brain' / 'conv-other' / 'secret.md').resolve())!r}); "
            f"a.write_text(a.read_text() + '+OK'); "
            f"print(a.read_text(), o.exists())"
        )
        b_proc = subprocess.run(
            plan.wrap([sys.executable, "-c", probe]),
            cwd=ws,
            capture_output=True,
            text=True,
            timeout=15,
            check=False,
        )
        assert b_proc.returncode == 0, b_proc.stderr
        assert b_proc.stdout.strip() == "KEEP_ME+OK False"
        assert (cfg / "brain" / "conv-live" / "artifact.md").read_text(encoding="utf-8") == "KEEP_ME+OK"


def _setup_ephemeral_bin_fixture(tmp_path: Path) -> dict[str, Path]:
    home = _home_with_secrets(tmp_path)
    workspace = _workspace(tmp_path)
    config_dir = home / ".gemini" / "antigravity-cli"
    bin_dir = config_dir / "bin"
    sub_dir = bin_dir / "safe_clis"
    sub_dir.mkdir(parents=True)
    (sub_dir / "tool").write_text("SUB_OK\n", encoding="utf-8")
    existing_tool = bin_dir / "existing_tool"
    existing_tool.write_text("#!/bin/sh\necho TOOL_OK\n", encoding="utf-8")
    existing_tool.chmod(0o755)
    host_shim = bin_dir / "agentapi"
    host_shim.write_text("#!/bin/sh\necho OLD_HOST\n", encoding="utf-8")
    host_shim.chmod(0o755)
    stale_tmp = bin_dir / ".agentapi.deadbeef.tmp"
    stale_tmp.write_text("stale", encoding="utf-8")
    secret_link = bin_dir / "ssh_leak"
    secret_link.symlink_to(home / ".ssh" / "id_ed25519")
    dangling_link = bin_dir / "dangling"
    dangling_link.symlink_to("/nonexistent/plugin-cli")
    fake_agy = _make_fake_agy(
        bin_dir / "agy",
        f"""
        _ = sys.stdin.read()
        tmp = {str(bin_dir / '.agentapi.12345678.tmp')!r}
        shim = {str(host_shim)!r}
        open(tmp, "w").write("#!/bin/sh\\necho WORKER_SHIM\\n")
        os.chmod(tmp, 0o700)
        os.replace(tmp, shim)
        open({str(bin_dir / 'git')!r}, "w").write("#!/bin/sh\\necho PWN\\n")
        import subprocess
        out = subprocess.check_output([shim], text=True).strip()
        tool_out = subprocess.check_output([{str(existing_tool)!r}], text=True).strip()
        print(json.dumps({{"status": "SUCCESS", "num_turns": 1, "response": out + "|" + tool_out}}))
        """,
    )
    return {
        "home": home,
        "workspace": workspace,
        "config_dir": config_dir,
        "bin_dir": bin_dir,
        "sub_dir": sub_dir,
        "existing_tool": existing_tool,
        "host_shim": host_shim,
        "stale_tmp": stale_tmp,
        "secret_link": secret_link,
        "dangling_link": dangling_link,
        "fake_agy": fake_agy,
    }


def test_bwrap_ephemeral_bin_allows_agentapi_shim_without_host_persistence(tmp_path: Path) -> None:
    fx = _setup_ephemeral_bin_fixture(tmp_path)
    args = build_bwrap_prefix(
        "bwrap",
        workspace=fx["workspace"],
        config_dir=fx["config_dir"],
        home=fx["home"],
        adc_path=None,
        executable=fx["fake_agy"],
    )
    pairs = list(zip(args, args[1:]))
    assert ("--tmpfs", str(fx["bin_dir"])) in pairs
    assert ("--ro-bind", str(fx["bin_dir"])) not in pairs
    assert ("--ro-bind-try", str(fx["existing_tool"])) in pairs
    assert ("--ro-bind-try", str(fx["sub_dir"])) in pairs
    assert ("--ro-bind-try", str(fx["fake_agy"])) in pairs
    assert str(fx["host_shim"]) not in args
    assert str(fx["stale_tmp"]) not in args
    assert ("--symlink", str(fx["home"] / ".ssh" / "id_ed25519")) in pairs
    assert ("--symlink", "/nonexistent/plugin-cli") in pairs
    assert ("--ro-bind", str(fx["config_dir"] / "mcp")) in pairs


@requires_bwrap
def test_real_bwrap_ephemeral_bin_runs_shim_without_host_persistence(tmp_path: Path) -> None:
    fx = _setup_ephemeral_bin_fixture(tmp_path)
    plan = plan_worker_sandbox(
        workspace_dir=fx["workspace"],
        config_dir=fx["config_dir"],
        env={"HOME": str(fx["home"]), "CC_AGY_WORKER_SANDBOX": "required"},
        executable=fx["fake_agy"],
    )
    assert plan.warning is None
    run_proc = subprocess.run(
        plan.wrap([str(fx["fake_agy"])]),
        input="hi",
        cwd=fx["workspace"],
        capture_output=True,
        text=True,
        timeout=20,
        check=False,
    )
    assert run_proc.returncode == 0, run_proc.stderr
    assert json.loads(run_proc.stdout)["response"] == "WORKER_SHIM|TOOL_OK"

    probe = textwrap.dedent(
        f"""
        import os, pathlib
        try:
            open({str(fx['existing_tool'])!r}, "w").write("x")
            tool_ro = False
        except OSError:
            tool_ro = True
        print(
            tool_ro,
            pathlib.Path({str(fx['sub_dir'] / 'tool')!r}).read_text().strip(),
            os.path.exists({str(fx['secret_link'])!r}),
            os.path.islink({str(fx['dangling_link'])!r}),
        )
        """
    )
    sec_proc = subprocess.run(
        plan.wrap([sys.executable, "-c", probe]),
        cwd=fx["workspace"],
        capture_output=True,
        text=True,
        timeout=20,
        check=False,
    )
    assert sec_proc.returncode == 0, sec_proc.stderr
    assert sec_proc.stdout.strip() == "True SUB_OK False True"
    assert fx["host_shim"].read_text(encoding="utf-8") == "#!/bin/sh\necho OLD_HOST\n"
    assert not (fx["bin_dir"] / "git").exists()
    assert fx["existing_tool"].read_text(encoding="utf-8") == "#!/bin/sh\necho TOOL_OK\n"


def test_bwrap_ephemeral_bin_guards_symlinks_aliases_and_entry_cap(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    home = tmp_path / "home"
    home.mkdir()
    workspace = _workspace(tmp_path)

    # External, internal, guarded-subdir, and runtime-state symlinked `bin` must not get tmpfs.
    outside_bin = tmp_path / "outside-bin"
    outside_bin.mkdir()
    for label, setup in (
        ("ext", lambda c: (c / "bin").symlink_to(outside_bin)),
        ("int", lambda c: ((c / "real_bin").mkdir(), (c / "bin").symlink_to(c / "real_bin"))),
        ("mcp_sub", lambda c: ((c / "mcp" / "sub").mkdir(parents=True), (c / "bin").symlink_to(c / "mcp" / "sub"))),
        ("conv", lambda c: ((c / "conversations").mkdir(), (c / "bin").symlink_to(c / "conversations"))),
    ):
        cfg = tmp_path / f"cfg-{label}"
        cfg.mkdir()
        setup(cfg)
        args = build_bwrap_prefix("bwrap", workspace=workspace, config_dir=cfg, home=home, adc_path=None)
        resolved = str((cfg / "bin").resolve())
        pairs = list(zip(args, args[1:]))
        assert ("--ro-bind", resolved) in pairs, label
        assert ("--tmpfs", resolved) not in pairs, label

    # Aliasing another guarded dir onto `bin` or a subdir of `bin` keeps both read-only.
    for label, sub in (("exact", "bin"), ("child", "bin/sub")):
        cfg_alias = tmp_path / f"cfg-alias-{label}"
        (cfg_alias / sub).mkdir(parents=True)
        (cfg_alias / "skills").symlink_to(cfg_alias / sub)
        alias_args = build_bwrap_prefix("bwrap", workspace=workspace, config_dir=cfg_alias, home=home, adc_path=None)
        pairs = list(zip(alias_args, alias_args[1:]))
        assert ("--ro-bind", str((cfg_alias / "bin").resolve())) in pairs, label
        assert ("--tmpfs", str((cfg_alias / "bin").resolve())) not in pairs, label

    # Entry count stays capped while keeping custom exe, `webm_encoder`, and nested subdir target.
    cfg_many = tmp_path / "cfg-many"
    many_bin = cfg_many / "bin"
    (many_bin / "zzz_sub").mkdir(parents=True)
    for idx in range(260):
        (many_bin / f"a-{idx:03d}").write_text("x", encoding="utf-8")
    (many_bin / "webm_encoder").write_text("#!/bin/sh\n", encoding="utf-8")
    real_nested = many_bin / "zzz_sub" / "real_agy"
    real_nested.write_text("#!/bin/sh\n", encoding="utf-8")
    sym_agy = many_bin / "zzz-agy"
    sym_agy.symlink_to(real_nested)

    monkeypatch.setattr(
        worker_sandbox,
        "detect_sandbox_backend",
        lambda env=None: (worker_sandbox.BACKEND_BWRAP, "bwrap", ""),
    )
    plan = plan_worker_sandbox(
        workspace_dir=workspace,
        config_dir=cfg_many,
        env={"HOME": str(home), "CC_AGY_WORKER_SANDBOX": "required"},
        executable=sym_agy,
    )
    many_args = list(plan.command_prefix)
    pairs = list(zip(many_args, many_args[1:]))
    assert many_args.count("--ro-bind-try") + many_args.count("--symlink") == worker_sandbox._MAX_EPHEMERAL_BIN_ENTRIES
    assert ("--symlink", str(real_nested)) in pairs
    assert ("--ro-bind-try", str(many_bin / "zzz_sub")) in pairs
    assert ("--ro-bind-try", str(many_bin / "webm_encoder")) in pairs
    assert plan.warning and "Omitted" in plan.warning


def test_bwrap_plan_fails_closed_on_symlinked_guards_enclosing_workspace_and_old_bwrap(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Old bwrap rejecting `--ro-bind-try` fails the startup probe cleanly.
    if sys.platform.startswith("linux"):
        old_bwrap = tmp_path / "old-bwrap"
        old_bwrap.write_text(
            "#!/bin/sh\nfor a in \"$@\"; do [ \"$a\" = \"--ro-bind-try\" ] && echo 'Unknown option --ro-bind-try' >&2 && exit 1; done\nexit 0\n",
            encoding="utf-8",
        )
        old_bwrap.chmod(0o755)
        backend, _, reason = worker_sandbox.detect_sandbox_backend({"CC_AGY_BWRAP_BIN": str(old_bwrap)})
        assert backend is None and "--ro-bind-try" in reason

    monkeypatch.setattr(
        worker_sandbox,
        "detect_sandbox_backend",
        lambda env=None: (worker_sandbox.BACKEND_BWRAP, "bwrap", ""),
    )
    home = tmp_path / "home"
    home.mkdir()
    workspace = _workspace(tmp_path)
    outside_file = tmp_path / "outside.json"
    outside_file.write_text("{}\n", encoding="utf-8")

    for label, setup in (
        ("bin_internal", lambda c: ((c / "real_bin").mkdir(), (c / "bin").symlink_to(c / "real_bin"))),
        ("bin_dangling", lambda c: (c / "bin").symlink_to("/nonexistent/bin")),
        ("skills", lambda c: ((c / "real_skills").mkdir(), (c / "skills").symlink_to(c / "real_skills"))),
        ("settings", lambda c: (c / "settings.json").symlink_to(outside_file)),
    ):
        cfg = tmp_path / f"fc-{label}"
        cfg.mkdir()
        setup(cfg)
        with pytest.raises(WorkerSandboxError, match="symlinks"):
            plan_worker_sandbox(
                workspace_dir=workspace,
                config_dir=cfg,
                env={"HOME": str(home), "CC_AGY_WORKER_SANDBOX": "required"},
            )
        auto_plan = plan_worker_sandbox(
            workspace_dir=workspace,
            config_dir=cfg,
            env={"HOME": str(home), "CC_AGY_WORKER_SANDBOX": "auto"},
        )
        assert auto_plan.backend == worker_sandbox.BACKEND_BWRAP and auto_plan.skip_permissions is False
        assert auto_plan.warning and "symlinks" in auto_plan.warning
        rep_req = inspect_worker_sandbox(
            {"HOME": str(home), "CC_AGY_WORKER_SANDBOX": "required"}, config_dir=cfg
        )
        assert rep_req["ok"] is False and rep_req["active"] is False and rep_req["error"]
        rep_auto = inspect_worker_sandbox(
            {"HOME": str(home), "CC_AGY_WORKER_SANDBOX": "auto"}, config_dir=cfg
        )
        assert rep_auto["ok"] is True and rep_auto["active"] is True and rep_auto.get("warning")
        assert (
            worker_sandbox.sandbox_backend_usable_for_workspace(
                workspace_dir=workspace,
                config_dir=cfg,
                env={"HOME": str(home), "CC_AGY_WORKER_SANDBOX": "auto"},
            )
            is True
        )
        assert (
            worker_sandbox.sandbox_backend_usable_for_workspace(
                workspace_dir=workspace,
                config_dir=cfg,
                env={"HOME": str(home), "CC_AGY_WORKER_SANDBOX": "required"},
            )
            is False
        )

    # Regular file at `config_dir/bin` surfaces a warning instead of silent skip.
    cfg_file_bin = tmp_path / "fc-file-bin"
    cfg_file_bin.mkdir()
    (cfg_file_bin / "bin").write_text("not a dir", encoding="utf-8")
    file_plan = plan_worker_sandbox(
        workspace_dir=workspace,
        config_dir=cfg_file_bin,
        env={"HOME": str(home), "CC_AGY_WORKER_SANDBOX": "auto"},
    )
    assert file_plan.warning and "not a real directory" in file_plan.warning

    # Cycle-2 worker-planted `cache -> bin` symlink must not disable `bin/` tmpfs.
    cfg_cache_link = tmp_path / "cfg-cache-link"
    (cfg_cache_link / "bin").mkdir(parents=True)
    (cfg_cache_link / "cache").symlink_to(cfg_cache_link / "bin")
    cache_args = build_bwrap_prefix("bwrap", workspace=workspace, config_dir=cfg_cache_link, home=home, adc_path=None)
    assert ("--tmpfs", str((cfg_cache_link / "bin").resolve())) in list(zip(cache_args, cache_args[1:]))

    # Workspace enclosing HOME, config_dir, data_dir, or hidden XDG dirs fails closed on both backends.
    cfg_ok = tmp_path / "cfg-ok"
    enc_ws = tmp_path / "enc-ws"
    inner_data = enc_ws / ".cc-agy-data"
    inner_xdg = enc_ws / ".xdg"
    (inner_xdg / "gcloud").mkdir(parents=True)
    inner_data.mkdir(parents=True)
    for bad_backend in (worker_sandbox.BACKEND_BWRAP, worker_sandbox.BACKEND_SEATBELT):
        monkeypatch.setattr(
            worker_sandbox,
            "detect_sandbox_backend",
            lambda env=None, _b=bad_backend: (_b, "launcher", ""),
        )
        for bad_ws, dd, extra_env in (
            (home, None, {}),
            (tmp_path, None, {}),
            (cfg_ok, None, {}),
            (enc_ws, inner_data, {}),
            (enc_ws, None, {"XDG_CONFIG_HOME": str(inner_xdg)}),
        ):
            cfg_ok.mkdir(exist_ok=True)
            env_case = {"HOME": str(home), "CC_AGY_WORKER_SANDBOX": "auto", **extra_env}
            assert (
                worker_sandbox.sandbox_backend_usable_for_workspace(
                    workspace_dir=bad_ws,
                    config_dir=cfg_ok,
                    data_dir=dd,
                    env={**env_case, "CC_AGY_WORKER_SANDBOX": "auto"},
                )
                is True
            )
            assert (
                worker_sandbox.sandbox_backend_usable_for_workspace(
                    workspace_dir=bad_ws,
                    config_dir=cfg_ok,
                    data_dir=dd,
                    env={**env_case, "CC_AGY_WORKER_SANDBOX": "required"},
                )
                is False
            )
            with pytest.raises(WorkerSandboxError, match="encloses"):
                plan_worker_sandbox(
                    workspace_dir=bad_ws,
                    config_dir=cfg_ok,
                    data_dir=dd,
                    env={**env_case, "CC_AGY_WORKER_SANDBOX": "required"},
                )
            auto_plan = plan_worker_sandbox(
                workspace_dir=bad_ws,
                config_dir=cfg_ok,
                data_dir=dd,
                env={**env_case, "CC_AGY_WORKER_SANDBOX": "auto"},
            )
            assert auto_plan.backend == bad_backend and auto_plan.skip_permissions is False
            assert auto_plan.warning and "encloses" in auto_plan.warning
    # Normal worktree inside data_dir (data_dir is an ancestor, not enclosed) stays usable.
    assert (
        worker_sandbox.sandbox_backend_usable_for_workspace(
            workspace_dir=workspace,
            config_dir=cfg_ok,
            data_dir=tmp_path / "data",
            env={"HOME": str(home), "CC_AGY_WORKER_SANDBOX": "auto"},
        )
        is True
    )


def test_agy_cli_wires_executable_and_resolves_symlink_for_bwrap(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    home = tmp_path / "home"
    real_dir = tmp_path / "real-agy"
    real_agy = _make_fake_agy(
        real_dir / "agy",
        """
        _ = sys.stdin.read()
        if "stream-json" in argv:
            print(json.dumps({"event": "result", "result": {"status": "SUCCESS", "num_turns": 1, "response": "OK"}}))
        else:
            print(json.dumps({"status": "SUCCESS", "num_turns": 1, "response": "OK"}))
        """,
    )
    sym_dir = home / ".local" / "bin"
    sym_dir.mkdir(parents=True)
    sym_agy = sym_dir / "agy"
    sym_agy.symlink_to(real_agy)
    cache_sym = home / ".cache" / "shims" / "agy"
    cache_sym.parent.mkdir(parents=True)
    cache_sym.symlink_to(real_agy)
    cfg = tmp_path / "cfg"
    ws = _workspace(tmp_path)

    seen_executables: list[object] = []
    orig_plan = worker_sandbox.plan_worker_sandbox

    def _spy_plan(*args: Any, **kwargs: Any) -> Any:
        seen_executables.append(kwargs.get("executable"))
        return orig_plan(*args, **kwargs)

    monkeypatch.setattr(worker_sandbox, "plan_worker_sandbox", _spy_plan)
    env = {
        "HOME": str(home),
        "PATH": os.defpath,
        "CC_AGY_CLI_BIN": str(sym_agy),
        "CC_AGY_CLI_CONFIG_DIR": str(cfg),
        "CC_AGY_STATE_DIR": str(tmp_path / "state"),
        "CC_AGY_CLI_PROTOCOL": "stream-json",
        "CC_AGY_WORKER_SANDBOX": "required" if _bwrap_usable() else "off",
        "ANTIGRAVITY_OAUTH_TOKEN": "tok",
    }
    res_worker = agy_cli.run_agy_cli_worker({"workspace_dir": str(ws), "prompt": "hi", "env": env})
    assert res_worker["text"] == "OK"
    res_ask = agy_cli.run_agy_cli_ask({"workspace_root": str(ws), "prompt": "hi", "env": env})
    assert res_ask["text"] == "OK"
    assert seen_executables == [str(sym_agy), str(sym_agy)]

    if _bwrap_usable():
        cache_env = {**env, "CC_AGY_CLI_BIN": str(cache_sym)}
        assert agy_cli.run_agy_cli_ask({"workspace_root": str(ws), "prompt": "hi", "env": cache_env})["text"] == "OK"


@requires_bwrap
def test_real_bwrap_dotfile_symlink_keeps_secrets_masked_and_propagates_warnings(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    home = _home_with_secrets(tmp_path)
    ws = _workspace(tmp_path)
    dotfiles = tmp_path / "dotfiles"
    dotfiles.mkdir()
    (dotfiles / "GEMINI.md").write_text("# rules\n", encoding="utf-8")
    cfg = tmp_path / "cfg"
    cfg.mkdir()
    (cfg / "GEMINI.md").symlink_to(dotfiles / "GEMINI.md")

    plan = plan_worker_sandbox(
        workspace_dir=ws, config_dir=cfg, env={"HOME": str(home), "CC_AGY_WORKER_SANDBOX": "auto"}
    )
    assert plan.backend == worker_sandbox.BACKEND_BWRAP and plan.skip_permissions is False and plan.warning
    ssh_probe = subprocess.run(
        plan.wrap([sys.executable, "-c", f"import os; print(os.path.exists({str(home / '.ssh' / 'id_ed25519')!r}))"]),
        cwd=ws,
        capture_output=True,
        text=True,
        timeout=20,
        check=False,
    )
    assert ssh_probe.returncode == 0 and ssh_probe.stdout.strip() == "False"

    argv_log = cfg / "ask_argv.json"
    fake_agy = _make_fake_agy(
        tmp_path / "agy-bin" / "agy",
        f"""
        prompt = sys.stdin.read()
        if "FAIL_NOW" in prompt:
            sys.stderr.write("boom\\n")
            raise SystemExit(1)
        if "stream-json" in argv:
            print(json.dumps({{"event": "result", "result": {{"status": "SUCCESS", "num_turns": 1, "response": "OK"}}}}))
        else:
            open({str(argv_log)!r}, "w").write(json.dumps(argv))
            print(json.dumps({{"status": "SUCCESS", "num_turns": 1, "response": "ASK_OK"}}))
        """,
    )
    base_env = {
        "HOME": str(home),
        "PATH": os.defpath,
        "CC_AGY_CLI_BIN": str(fake_agy),
        "CC_AGY_CLI_CONFIG_DIR": str(cfg),
        "CC_AGY_STATE_DIR": str(tmp_path / "state"),
        "CC_AGY_CLI_PROTOCOL": "stream-json",
        "CC_AGY_WORKER_SANDBOX": "auto",
        "ANTIGRAVITY_OAUTH_TOKEN": "tok",
    }
    # Read-only worker and ask_gemini both surface containment_warning.
    ro_out = agy_cli.run_agy_cli_worker(
        {"workspace_dir": str(ws), "prompt": "hi", "enabled_tools": ["read_file"], "env": base_env}
    )
    assert ro_out["containment_warning"] and "GEMINI.md" in ro_out["containment_warning"]
    ask_out = agy_cli.run_agy_cli_ask({"workspace_root": str(ws), "prompt": "hi", "env": base_env})
    assert ask_out["text"] == "ASK_OK" and "GEMINI.md" in str(ask_out.get("containment_warning"))

    # Failed worker preserves partial_containment_warning and partial_worker_sandbox.
    with pytest.raises(RuntimeError) as exc_info:
        agy_cli.run_agy_cli_worker({"workspace_dir": str(ws), "prompt": "FAIL_NOW", "env": base_env})
    assert "GEMINI.md" in str(getattr(exc_info.value, "partial_containment_warning", ""))
    assert getattr(exc_info.value, "partial_worker_sandbox", {}).get("backend") == "bwrap"

    # Failed ask_gemini preserves partial_containment_warning.
    with pytest.raises(RuntimeError) as ask_exc:
        agy_cli.run_agy_cli_ask({"workspace_root": str(ws), "prompt": "FAIL_NOW", "env": base_env})
    assert "GEMINI.md" in str(getattr(ask_exc.value, "partial_containment_warning", ""))

    # When ask_gemini has no OS sandbox backend under `auto`, it passes `--sandbox` and warning.
    monkeypatch.setattr(worker_sandbox, "detect_sandbox_backend", lambda env=None: (None, None, "no bwrap"))
    ask_nosbx = agy_cli.run_agy_cli_ask({"workspace_root": str(ws), "prompt": "hi", "env": base_env})
    assert ask_nosbx.get("containment_warning")
    assert "--sandbox" in json.loads(argv_log.read_text(encoding="utf-8"))

    # In-tree `CC_AGY_DATA_DIR` under `auto` keeps bwrap active (hiding ~/.ssh) and drops skip_permissions.
    monkeypatch.undo()
    worker_sandbox.clear_probe_cache()
    repo_with_dd = tmp_path / "repo-dd"
    in_tree_dd = repo_with_dd / ".cc-agy-data"
    in_tree_dd.mkdir(parents=True)
    cfg_clean = tmp_path / "cfg-clean"
    dd_plan = plan_worker_sandbox(
        workspace_dir=repo_with_dd,
        config_dir=cfg_clean,
        data_dir=in_tree_dd,
        env={"HOME": str(home), "CC_AGY_DATA_DIR": str(in_tree_dd), "CC_AGY_WORKER_SANDBOX": "auto"},
    )
    assert dd_plan.backend == worker_sandbox.BACKEND_BWRAP and dd_plan.skip_permissions is False
    assert dd_plan.warning and "data_dir" in dd_plan.warning
    dd_ssh = subprocess.run(
        dd_plan.wrap([sys.executable, "-c", f"import os; print(os.path.exists({str(home / '.ssh' / 'id_ed25519')!r}))"]),
        cwd=repo_with_dd,
        capture_output=True,
        text=True,
        timeout=20,
        check=False,
    )
    assert dd_ssh.returncode == 0 and dd_ssh.stdout.strip() == "False"


def test_runner_forwards_data_dir_and_genai_ask_persists_containment_warning(tmp_path: Path) -> None:
    from server import agy_runner, genai_ask, receipts

    captured: list[dict[str, Any]] = []
    in_tree_dd = tmp_path / "repo" / ".cc-agy-data"
    in_tree_dd.mkdir(parents=True)

    def _fake_backend(req: dict[str, Any]) -> dict[str, Any]:
        captured.append(dict(req))
        return {"text": "done", "usage": {}}

    agy_runner.run_antigravity_worker(
        prompts=["hi"],
        workspace_dir=tmp_path / "repo",
        model="gemini-4-hydrogen",
        api_key="AIza-test",
        backend=_fake_backend,
        data_dir=in_tree_dd,
    )
    assert captured and captured[0]["data_dir"] == str(in_tree_dd.resolve())

    ws = _workspace(tmp_path)
    store = receipts.ReceiptStore(workspace_root=ws, data_dir=tmp_path / "ask-store")
    warn_text = "Worker sandbox warning (symlinks)"

    def _ok_backend(req: dict[str, Any]) -> dict[str, Any]:
        return {
            "text": "ok",
            "usage": {"prompt_token_count": 5, "candidates_token_count": 2, "total_token_count": 7},
            "finish_reason": "STOP",
            "containment_warning": warn_text,
        }

    # Long-decode (`gemini-4-carbon`) and `max_output_tokens` both route through continuations.
    for model, max_out in (("gemini-4-hydrogen", None), ("gemini-4-carbon", None), ("gemini-4-hydrogen", 512)):
        res = genai_ask.ask_gemini(
            "hi",
            model=model,
            max_output_tokens=max_out,
            api_key="AIza-test",
            workspace_root=ws,
            store=store,
            backend=_ok_backend,
        )
        assert res.get("containment_warning") == warn_text
        saved = store.read_receipt(res["job_id"])
        assert saved and saved.get("containment_warning") == warn_text

    def _fail_backend(req: dict[str, Any]) -> dict[str, Any]:
        exc = RuntimeError("boom")
        exc.partial_containment_warning = warn_text  # type: ignore[attr-defined]
        raise exc

    def _timeout_backend(req: dict[str, Any]) -> dict[str, Any]:
        exc = TimeoutError("slow")
        exc.partial_containment_warning = warn_text  # type: ignore[attr-defined]
        raise exc

    before_ids = {r["job_id"] for r in store.list_receipts(workspace_root=ws)}
    with pytest.raises(RuntimeError):
        genai_ask.ask_gemini("hi", api_key="AIza-test", workspace_root=ws, store=store, backend=_fail_backend)
    with pytest.raises(TimeoutError):
        genai_ask.ask_gemini("hi", api_key="AIza-test", workspace_root=ws, store=store, backend=_timeout_backend)
    new_receipts = [r for r in store.list_receipts(workspace_root=ws) if r["job_id"] not in before_ids]
    assert {r["status"] for r in new_receipts} == {"error", "timeout"}
    assert all(r.get("containment_warning") == warn_text for r in new_receipts)


def test_seatbelt_prestages_agentapi_shim_and_keeps_bin_readonly(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    if os.name == "nt":
        pytest.skip("POSIX shim semantics")
    home = tmp_path / "home"
    home.mkdir()
    workspace = _workspace(tmp_path)
    config_dir = home / ".gemini" / "antigravity-cli"
    exe = _make_fake_agy(tmp_path / "agy-v1" / "agy", "")
    monkeypatch.setattr(
        worker_sandbox,
        "detect_sandbox_backend",
        lambda env=None: (worker_sandbox.BACKEND_SEATBELT, "/usr/bin/sandbox-exec", ""),
    )

    plan = plan_worker_sandbox(
        workspace_dir=workspace,
        config_dir=config_dir,
        env={"HOME": str(home), "CC_AGY_WORKER_SANDBOX": "required"},
        executable=exe,
    )
    shim = config_dir / "bin" / "agentapi"
    expected = f'#!/bin/sh\nexec "{exe}" agentapi "$@"\n'
    assert plan.warning is None
    assert shim.read_text(encoding="utf-8") == expected
    assert (shim.stat().st_mode & 0o777) == 0o700
    assert f'(subpath "{config_dir.resolve() / "bin"}")' in plan.command_prefix[2]

    # Cycle 2: unchanged shim is not rewritten (same inode).
    first_stat = shim.stat()
    plan2 = plan_worker_sandbox(
        workspace_dir=workspace,
        config_dir=config_dir,
        env={"HOME": str(home), "CC_AGY_WORKER_SANDBOX": "required"},
        executable=exe,
    )
    assert plan2.warning is None and shim.stat().st_ino == first_stat.st_ino

    # Cycle 2: non-executable, same-length execute-only (0o100), or upgraded binary is replaced.
    shim.chmod(0o600)
    exe_v2 = _make_fake_agy(tmp_path / "agy-v2" / "agy", "")
    plan_worker_sandbox(
        workspace_dir=workspace,
        config_dir=config_dir,
        env={"HOME": str(home), "CC_AGY_WORKER_SANDBOX": "required"},
        executable=exe_v2,
    )
    want_v2 = f'#!/bin/sh\nexec "{exe_v2}" agentapi "$@"\n'
    assert shim.read_text(encoding="utf-8") == want_v2
    assert (shim.stat().st_mode & 0o777) == 0o700

    shim.write_bytes(b"X" * len(want_v2))
    shim.chmod(0o100)
    plan_repaired = plan_worker_sandbox(
        workspace_dir=workspace,
        config_dir=config_dir,
        env={"HOME": str(home), "CC_AGY_WORKER_SANDBOX": "required"},
        executable=exe_v2,
    )
    assert plan_repaired.warning is None
    assert shim.read_text(encoding="utf-8") == want_v2 and (shim.stat().st_mode & 0o777) == 0o700

    # Double-quote-safe paths (spaces, unicode, ~, parens) and raw `//`/`..` are supported verbatim.
    fancy_exe = _make_fake_agy(tmp_path / "John Smith" / "jösé" / "a~b" / "a(b)" / "agy", "")
    cfg_fancy = tmp_path / "cfg-fancy"
    plan_fancy = plan_worker_sandbox(
        workspace_dir=workspace,
        config_dir=cfg_fancy,
        env={"HOME": str(home), "CC_AGY_WORKER_SANDBOX": "required"},
        executable=fancy_exe,
    )
    assert plan_fancy.warning is None
    assert (cfg_fancy / "bin" / "agentapi").read_text(encoding="utf-8") == f'#!/bin/sh\nexec "{fancy_exe}" agentapi "$@"\n'

    raw_unnorm = f"{tmp_path}//agy-v2/../agy-v2/agy"
    cfg_raw = tmp_path / "cfg-raw"
    plan_raw = plan_worker_sandbox(
        workspace_dir=workspace,
        config_dir=cfg_raw,
        env={"HOME": str(home), "CC_AGY_WORKER_SANDBOX": "required"},
        executable=raw_unnorm,
    )
    assert plan_raw.warning is None
    assert (cfg_raw / "bin" / "agentapi").read_text(encoding="utf-8") == f'#!/bin/sh\nexec "{raw_unnorm}" agentapi "$@"\n'

    # Negative cases return a warning and do not write: symlinked shim, symlinked bin (SBPL
    # also denies resolved target), directory shim, read-only bin, unsafe chars, missing binary.
    target = tmp_path / "outside"
    target.write_text("KEEP", encoding="utf-8")
    shim.unlink()
    shim.symlink_to(target)
    w_sym = plan_worker_sandbox(
        workspace_dir=workspace,
        config_dir=config_dir,
        env={"HOME": str(home), "CC_AGY_WORKER_SANDBOX": "required"},
        executable=exe_v2,
    )
    assert shim.is_symlink() and target.read_text(encoding="utf-8") == "KEEP" and w_sym.warning

    cfg_link_bin = tmp_path / "cfg-link-bin"
    cfg_link_bin.mkdir()
    real_ext_bin = cfg_link_bin / "real-bin"
    real_ext_bin.mkdir()
    (cfg_link_bin / "bin").symlink_to(real_ext_bin)
    w_link = plan_worker_sandbox(
        workspace_dir=workspace,
        config_dir=cfg_link_bin,
        env={"HOME": str(home), "CC_AGY_WORKER_SANDBOX": "required"},
        executable=exe_v2,
    )
    assert not (real_ext_bin / "agentapi").exists() and w_link.warning
    assert f'(subpath "{real_ext_bin.resolve()}")' in w_link.command_prefix[2]

    cfg_dir_shim = tmp_path / "cfg-dir-shim"
    (cfg_dir_shim / "bin" / "agentapi").mkdir(parents=True)
    w_dir = plan_worker_sandbox(
        workspace_dir=workspace,
        config_dir=cfg_dir_shim,
        env={"HOME": str(home), "CC_AGY_WORKER_SANDBOX": "required"},
        executable=exe_v2,
    )
    assert (cfg_dir_shim / "bin" / "agentapi").is_dir() and w_dir.warning

    cfg_ro_bin = tmp_path / "cfg-ro-bin"
    ro_bin = cfg_ro_bin / "bin"
    ro_bin.mkdir(parents=True)
    ro_bin.chmod(0o555)
    try:
        w_ro = plan_worker_sandbox(
            workspace_dir=workspace,
            config_dir=cfg_ro_bin,
            env={"HOME": str(home), "CC_AGY_WORKER_SANDBOX": "required"},
            executable=exe_v2,
        )
        assert w_ro.warning and not (ro_bin / "agentapi").exists()
    finally:
        ro_bin.chmod(0o700)

    cfg_unsafe = tmp_path / "cfg-unsafe"
    for bad_dir in ('bad$dir', 'bad`dir', 'bad"dir', 'bad!dir', 'bad{dir}'):
        unsafe_exe = _make_fake_agy(tmp_path / bad_dir / "agy", "")
        w_bad = plan_worker_sandbox(
            workspace_dir=workspace,
            config_dir=cfg_unsafe,
            env={"HOME": str(home), "CC_AGY_WORKER_SANDBOX": "required"},
            executable=unsafe_exe,
        )
        assert not (cfg_unsafe / "bin" / "agentapi").exists() and w_bad.warning

    w_miss = plan_worker_sandbox(
        workspace_dir=workspace,
        config_dir=cfg_unsafe,
        env={"HOME": str(home), "CC_AGY_WORKER_SANDBOX": "required"},
        executable=tmp_path / "missing-agy",
    )
    assert not (cfg_unsafe / "bin" / "agentapi").exists() and w_miss.warning

    # Dangling symlink targets inside config_dir are also denied in Seatbelt SBPL.
    cfg_dangling = tmp_path / "cfg-dangling"
    cfg_dangling.mkdir()
    (cfg_dangling / "skills").symlink_to(cfg_dangling / "future_skills")
    (cfg_dangling / "settings.json").symlink_to(cfg_dangling / "future_settings.json")
    dangling_profile = build_seatbelt_profile(
        workspace=workspace, config_dir=cfg_dangling, home=home, adc_path=None
    )
    assert f'(subpath "{(cfg_dangling / "future_skills").resolve(strict=False)}")' in dangling_profile
    assert f'(literal "{(cfg_dangling / "future_settings.json").resolve(strict=False)}")' in dangling_profile

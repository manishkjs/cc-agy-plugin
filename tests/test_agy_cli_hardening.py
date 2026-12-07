"""Unit and subprocess tests for agy CLI timeout flush, finished_reason, --settings, and version floor."""

from __future__ import annotations

import json
import os
from pathlib import Path
import stat
import sys
import textwrap
import time

import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from server import agy_cli
from server.doctor import run_doctor


def _write_executable(path: Path, body: str) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(textwrap.dedent(body).lstrip(), encoding="utf-8")
    path.chmod(path.stat().st_mode | stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH)
    return path


def _make_auth_env(tmp_path: Path, agy_bin: Path, **extra: str) -> dict[str, str]:
    cfg_dir = tmp_path / "agy-cfg"
    cfg_dir.mkdir(parents=True, exist_ok=True)
    (cfg_dir / "antigravity-oauth-token").write_text(
        json.dumps({"access_token": "tok-test", "refresh_token": "ref-test"}),
        encoding="utf-8",
    )
    cache_dir = cfg_dir / "cache"
    cache_dir.mkdir(parents=True, exist_ok=True)
    (cache_dir / "onboarding.json").write_text(
        json.dumps({"enterpriseOnboardingComplete": True, "tierId": "gcp-ge-plus-tier"}),
        encoding="utf-8",
    )
    return {
        "HOME": str(tmp_path),
        "PATH": "/usr/bin:/bin",
        "CC_AGY_CLI_BIN": str(agy_bin),
        "CC_AGY_CLI_CONFIG_DIR": str(cfg_dir),
        "CC_AGY_CLI_PROTOCOL": "stream-json",
        "CC_AGY_WORKER_SANDBOX": "off",
        **extra,
    }


@pytest.fixture(autouse=True)
def _clear_agy_probe_caches():
    with agy_cli._BINARY_PROBE_LOCK:
        agy_cli._BINARY_PROBE_CACHE.clear()
        agy_cli._BINARY_CAPS_CACHE.clear()
        agy_cli._VERSION_PROBE_CACHE.clear()
    with agy_cli._MODEL_FALLBACK_LOCK:
        agy_cli._MODEL_FALLBACK_CACHE.clear()
    yield
    with agy_cli._BINARY_PROBE_LOCK:
        agy_cli._BINARY_PROBE_CACHE.clear()
        agy_cli._BINARY_CAPS_CACHE.clear()
        agy_cli._VERSION_PROBE_CACHE.clear()


class TestTimeoutAndFinishedReasonHelpers:
    @pytest.mark.parametrize(
        ("timeout_s", "expected_arg", "min_watchdog", "max_watchdog"),
        [
            (0.01, "50ms", 0.09, 0.11),
            (0.25, "250ms", 0.29, 0.31),
            (2.5, "2.5s", 3.49, 3.51),
            (60.0, "60s", 64.99, 65.01),
            (600.0, "600s", 604.99, 605.01),
        ],
    )
    def test_print_timeout_precedes_parent_watchdog(
        self,
        timeout_s: float,
        expected_arg: str,
        min_watchdog: float,
        max_watchdog: float,
    ):
        arg, watchdog = agy_cli._compute_print_timeout_and_watchdog(timeout_s)
        assert arg == expected_arg
        assert min_watchdog <= watchdog <= max_watchdog

    @pytest.mark.parametrize(
        ("payload", "outer", "want_reason", "want_malformed"),
        [
            (None, None, "", False),
            ({"status": "SUCCESS"}, None, "", False),
            ({"status": "SUCCESS", "finished_reason": ""}, None, "", False),
            ({"status": "SUCCESS", "finished_reason": None}, None, "", False),
            ({"status": "SUCCESS", "finished_reason": "print_timeout"}, None, "print_timeout", False),
            ({"status": "SUCCESS"}, {"event": "result", "finished_reason": "INTERRUPTED"}, "interrupted", False),
            ({"status": "SUCCESS", "finished_reason": 42}, None, "", True),
        ],
    )
    def test_extract_finished_reason(self, payload, outer, want_reason: str, want_malformed: bool):
        reason, malformed = agy_cli._extract_finished_reason(payload, outer)
        assert reason == want_reason
        assert bool(malformed) is want_malformed


class TestTimeoutFlushAndFinishedReasonSubprocess:
    def test_worker_grace_window_captures_flushed_print_timeout_usage(self, tmp_path: Path):
        args_log = tmp_path / "args.json"
        fake_agy = _write_executable(
            tmp_path / "agy",
            f"""
            #!{sys.executable}
            import json, sys, time
            argv = sys.argv[1:]
            if "--help" in argv:
                print("  --output-format  format\\n  --settings  settings")
                sys.exit(0)
            if "--version" in argv:
                print("1.5.18")
                sys.exit(0)
            with open({str(args_log)!r}, "w", encoding="utf-8") as fh:
                json.dump(argv, fh)
            sys.stdin.read()
            # Sleep slightly past the 0.3s print-timeout, inside the 0.05s grace buffer.
            time.sleep(0.31)
            print(json.dumps({{
                "event": "result",
                "result": {{
                    "status": "SUCCESS",
                    "finished_reason": "print_timeout",
                    "conversation_id": "conv-flushed-123",
                    "response": "partial work",
                    "usage": {{"input_tokens": 120, "output_tokens": 45, "total_tokens": 165}},
                }},
            }}), flush=True)
            sys.exit(3)
            """,
        )
        ws = tmp_path / "repo"
        ws.mkdir()
        env = _make_auth_env(tmp_path, fake_agy)

        with pytest.raises(TimeoutError, match=r"finished_reason: print_timeout") as exc_info:
            agy_cli.run_agy_cli_worker(
                {
                    "prompt": "work on task",
                    "workspace_dir": str(ws),
                    "timeout_seconds": 0.3,
                    "env": env,
                }
            )

        recorded_argv = json.loads(args_log.read_text(encoding="utf-8"))
        idx = recorded_argv.index("--print-timeout")
        assert recorded_argv[idx + 1] == "300ms"
        assert getattr(exc_info.value, "partial_agy_conversation_id", None) == "conv-flushed-123"
        partial_usage = getattr(exc_info.value, "partial_usage", {})
        assert partial_usage["prompt_token_count"] == 120
        assert partial_usage["candidates_token_count"] == 45

    def test_worker_rejects_interrupted_finished_reason_even_with_success_status(self, tmp_path: Path):
        fake_agy = _write_executable(
            tmp_path / "agy",
            f"""
            #!{sys.executable}
            import json, sys
            argv = sys.argv[1:]
            if "--help" in argv:
                print("  --output-format  format")
                sys.exit(0)
            if "--version" in argv:
                print("1.5.18")
                sys.exit(0)
            sys.stdin.read()
            print(json.dumps({{
                "event": "result",
                "finished_reason": "interrupted",
                "result": {{
                    "status": "SUCCESS",
                    "conversation_id": "conv-int-1",
                    "response": "half done",
                    "usage": {{"input_tokens": 50, "output_tokens": 10, "total_tokens": 60}},
                }},
            }}), flush=True)
            sys.exit(0)
            """,
        )
        ws = tmp_path / "repo"
        ws.mkdir()
        env = _make_auth_env(tmp_path, fake_agy)

        with pytest.raises(RuntimeError, match=r"finished_reason: interrupted") as exc_info:
            agy_cli.run_agy_cli_worker(
                {
                    "prompt": "do task",
                    "workspace_dir": str(ws),
                    "timeout_seconds": 5.0,
                    "env": env,
                }
            )
        assert getattr(exc_info.value, "partial_agy_conversation_id", None) == "conv-int-1"
        assert getattr(exc_info.value, "partial_usage", {})["prompt_token_count"] == 50

    def test_ask_print_timeout_and_interrupted_finished_reason(self, tmp_path: Path):
        args_log = tmp_path / "ask_args.json"
        mode_file = tmp_path / "mode.txt"
        fake_agy = _write_executable(
            tmp_path / "agy",
            f"""
            #!{sys.executable}
            import json, sys
            argv = sys.argv[1:]
            if "--help" in argv:
                print("  --output-format  format\\n  --settings  settings")
                sys.exit(0)
            if "--version" in argv:
                print("1.5.18")
                sys.exit(0)
            with open({str(args_log)!r}, "w", encoding="utf-8") as fh:
                json.dump(argv, fh)
            sys.stdin.read()
            mode = open({str(mode_file)!r}, encoding="utf-8").read().strip()
            print(json.dumps({{
                "status": "SUCCESS",
                "finished_reason": mode,
                "conversation_id": "conv-ask-1",
                "response": "partial answer",
                "usage": {{"input_tokens": 88, "output_tokens": 12, "total_tokens": 100}},
            }}), flush=True)
            sys.exit(0)
            """,
        )
        env = _make_auth_env(tmp_path, fake_agy)

        mode_file.write_text("print_timeout", encoding="utf-8")
        with pytest.raises(TimeoutError, match=r"finished_reason: print_timeout") as exc_to:
            agy_cli.run_agy_cli_ask({"prompt": "review diff", "timeout_seconds": 4.0, "env": env})
        assert getattr(exc_to.value, "partial_usage", {})["prompt_token_count"] == 88
        recorded_argv = json.loads(args_log.read_text(encoding="utf-8"))
        assert recorded_argv[recorded_argv.index("--print-timeout") + 1] == "4s"

        mode_file.write_text("interrupted", encoding="utf-8")
        with pytest.raises(RuntimeError, match=r"finished_reason: interrupted") as exc_int:
            agy_cli.run_agy_cli_ask({"prompt": "review diff", "timeout_seconds": 4.0, "env": env})
        assert getattr(exc_int.value, "partial_usage", {})["prompt_token_count"] == 88

    def test_watchdog_still_terminates_wedged_agy(self, tmp_path: Path):
        fake_agy = _write_executable(
            tmp_path / "agy",
            f"""
            #!{sys.executable}
            import sys, time
            if "--help" in sys.argv[1:]:
                print("  --output-format  format")
                sys.exit(0)
            if "--version" in sys.argv[1:]:
                print("1.5.18")
                sys.exit(0)
            time.sleep(30)
            """,
        )
        env = _make_auth_env(tmp_path, fake_agy)
        t0 = time.monotonic()
        with pytest.raises(TimeoutError, match=r"timed out"):
            agy_cli.run_agy_cli_ask({"prompt": "hang", "timeout_seconds": 0.25, "env": env})
        assert (time.monotonic() - t0) < 3.0


class TestEphemeralSettingsFlag:
    def test_ask_no_media_denies_all_six_tools_while_media_allows_read_file(self, tmp_path: Path):
        args_log = tmp_path / "ask_settings_args.json"
        fake_agy = _write_executable(
            tmp_path / "agy",
            f"""
            #!{sys.executable}
            import json, sys
            argv = sys.argv[1:]
            if "--help" in argv:
                print("  --output-format  format\\n  --settings  session settings")
                sys.exit(0)
            if "--version" in argv:
                print("1.5.18")
                sys.exit(0)
            with open({str(args_log)!r}, "w", encoding="utf-8") as fh:
                json.dump(argv, fh)
            sys.stdin.read()
            print(json.dumps({{"status": "SUCCESS", "response": "ok", "usage": {{"input_tokens": 5, "output_tokens": 2}}}}))
            sys.exit(0)
            """,
        )
        env = _make_auth_env(tmp_path, fake_agy)

        res_plain = agy_cli.run_agy_cli_ask({"prompt": "just text", "timeout_seconds": 5.0, "env": env})
        assert res_plain["text"] == "ok"
        assert res_plain["settings_enforced"] is True
        argv_plain = json.loads(args_log.read_text(encoding="utf-8"))
        assert "--settings" in argv_plain
        settings_plain = json.loads(argv_plain[argv_plain.index("--settings") + 1])
        assert settings_plain["toolPermission"] == "strict"
        assert settings_plain["permissions"]["allow"] == []
        assert set(settings_plain["permissions"]["deny"]) == {
            "read_file(*)",
            "write_file(*)",
            "command(*)",
            "unsandboxed(*)",
            "mcp(*)",
            "read_url(*)",
            "execute_url(*)",
            "download_url(*)",
        }

        import base64

        res_media = agy_cli.run_agy_cli_ask(
            {
                "prompt": "describe image",
                "media_parts": [
                    {
                        "inline_data": {
                            "mime_type": "image/png",
                            "data": base64.b64encode(b"\x89PNG\r\n\x1a\n").decode("ascii"),
                        }
                    }
                ],
                "timeout_seconds": 5.0,
                "env": env,
            }
        )
        assert res_media["text"] == "ok"
        argv_media = json.loads(args_log.read_text(encoding="utf-8"))
        settings_media = json.loads(argv_media[argv_media.index("--settings") + 1])
        assert settings_media["toolPermission"] == "request-review"
        assert "read_file(*)" not in settings_media["permissions"]["deny"]
        assert set(settings_media["permissions"]["deny"]) == {
            "write_file(*)",
            "command(*)",
            "unsandboxed(*)",
            "mcp(*)",
            "read_url(*)",
            "execute_url(*)",
            "download_url(*)",
        }

    def test_worker_passes_settings_only_for_read_only_plan_mode(self, tmp_path: Path):
        args_log = tmp_path / "worker_settings_args.json"
        fake_agy = _write_executable(
            tmp_path / "agy",
            f"""
            #!{sys.executable}
            import json, sys
            argv = sys.argv[1:]
            if "--help" in argv:
                print("  --output-format  format\\n  --settings  session settings")
                sys.exit(0)
            if "--version" in argv:
                print("1.5.18")
                sys.exit(0)
            with open({str(args_log)!r}, "w", encoding="utf-8") as fh:
                json.dump(argv, fh)
            sys.stdin.read()
            print(json.dumps({{"event": "result", "result": {{"status": "SUCCESS", "response": "done", "usage": {{"input_tokens": 5, "output_tokens": 2}}}}}}))
            sys.exit(0)
            """,
        )
        ws = tmp_path / "repo"
        ws.mkdir()
        env = _make_auth_env(tmp_path, fake_agy)

        agy_cli.run_agy_cli_worker(
            {
                "prompt": "read only audit",
                "workspace_dir": str(ws),
                "enabled_tools": ["read_file", "grep_search"],
                "timeout_seconds": 5.0,
                "env": env,
            }
        )
        argv_ro = json.loads(args_log.read_text(encoding="utf-8"))
        assert argv_ro[argv_ro.index("--mode") + 1] == "plan"
        assert "--settings" in argv_ro
        settings_ro = json.loads(argv_ro[argv_ro.index("--settings") + 1])
        assert settings_ro["toolPermission"] == "request-review"
        assert "read_file(*)" not in settings_ro["permissions"]["deny"]
        assert "write_file(*)" in settings_ro["permissions"]["deny"]

        agy_cli.run_agy_cli_worker(
            {
                "prompt": "edit files",
                "workspace_dir": str(ws),
                "timeout_seconds": 5.0,
                "env": env,
            }
        )
        argv_rw = json.loads(args_log.read_text(encoding="utf-8"))
        assert argv_rw[argv_rw.index("--mode") + 1] == "auto"
        assert "--settings" not in argv_rw

    def test_older_agy_without_settings_flag_omits_settings(self, tmp_path: Path):
        args_log = tmp_path / "legacy_args.json"
        fake_agy = _write_executable(
            tmp_path / "agy",
            f"""
            #!{sys.executable}
            import json, sys
            argv = sys.argv[1:]
            if "--help" in argv:
                print("  --output-format  format")
                sys.exit(0)
            if "--version" in argv:
                print("1.1.12")
                sys.exit(0)
            with open({str(args_log)!r}, "w", encoding="utf-8") as fh:
                json.dump(argv, fh)
            sys.stdin.read()
            print(json.dumps({{"status": "SUCCESS", "response": "ok"}}))
            sys.exit(0)
            """,
        )
        env = _make_auth_env(tmp_path, fake_agy)
        res = agy_cli.run_agy_cli_ask({"prompt": "hi", "timeout_seconds": 5.0, "env": env})
        assert res["text"] == "ok"
        assert res["settings_enforced"] is False
        argv = json.loads(args_log.read_text(encoding="utf-8"))
        assert "--settings" not in argv

    def test_default_read_only_worker_routes_to_stream_json_with_settings_while_write_uses_acp(
        self, tmp_path: Path
    ):
        args_log = tmp_path / "default_proto_args.jsonl"
        fake_agy = _write_executable(
            tmp_path / "agy",
            f"""
            #!{sys.executable}
            import json, sys
            argv = sys.argv[1:]
            if "--help" in argv:
                print("Usage of agy:\\n  --output-format  format\\n  --settings  session settings\\nAvailable subcommands:\\n  acp  Start ACP")
                sys.exit(0)
            if "--version" in argv:
                print("1.5.18")
                sys.exit(0)
            with open({str(args_log)!r}, "a", encoding="utf-8") as fh:
                fh.write(json.dumps(argv) + "\\n")
            if argv and argv[0] == "acp":
                for raw in sys.stdin:
                    msg = json.loads(raw)
                    mid = msg.get("id")
                    method = msg.get("method")
                    if method == "initialize":
                        print(json.dumps({{"jsonrpc": "2.0", "id": mid, "result": {{"protocolVersion": 1, "agentInfo": {{"name": "agy", "version": "1.5.18"}}}}}}), flush=True)
                    elif method == "session/new":
                        print(json.dumps({{"jsonrpc": "2.0", "id": mid, "result": {{"sessionId": "sess-rw-1", "models": {{"currentModelId": "gemini-3.8-flash", "availableModels": []}}, "modes": {{"currentModeId": "auto", "availableModes": [{{"id": "auto"}}, {{"id": "plan"}}]}}}}}}), flush=True)
                    elif method in ("session/set_mode", "session/set_model"):
                        print(json.dumps({{"jsonrpc": "2.0", "id": mid, "result": {{}}}}), flush=True)
                    elif method == "session/prompt":
                        print(json.dumps({{"jsonrpc": "2.0", "method": "session/update", "params": {{"sessionId": "sess-rw-1", "update": {{"sessionUpdate": "agent_message_chunk", "content": {{"type": "text", "text": "acp write ok"}}}}}}}}), flush=True)
                        print(json.dumps({{"jsonrpc": "2.0", "id": mid, "result": {{"stopReason": "end_turn"}}}}), flush=True)
                sys.exit(0)
            sys.stdin.read()
            print(json.dumps({{"event": "result", "result": {{"status": "SUCCESS", "response": "ro ok", "usage": {{"input_tokens": 5, "output_tokens": 2}}}}}}), flush=True)
            sys.exit(0)
            """,
        )
        ws = tmp_path / "repo"
        ws.mkdir()
        # Omit CC_AGY_CLI_PROTOCOL so default protocol selection executes.
        env = _make_auth_env(tmp_path, fake_agy)
        env.pop("CC_AGY_CLI_PROTOCOL", None)

        res_ro = agy_cli.run_agy_cli_worker(
            {
                "prompt": "read only audit",
                "workspace_dir": str(ws),
                "enabled_tools": ["read_file", "grep_search"],
                "timeout_seconds": 5.0,
                "env": env,
            }
        )
        assert res_ro["text"] == "ro ok"
        assert res_ro["settings_enforced"] is True

        res_rw = agy_cli.run_agy_cli_worker(
            {
                "prompt": "write code",
                "workspace_dir": str(ws),
                "timeout_seconds": 5.0,
                "env": env,
            }
        )
        assert res_rw["text"] == "acp write ok"
        assert res_rw["settings_enforced"] is False

        invocations = [json.loads(line) for line in args_log.read_text(encoding="utf-8").splitlines()]
        assert "--settings" in invocations[0]
        assert invocations[0][invocations[0].index("--mode") + 1] == "plan"
        ro_settings = json.loads(invocations[0][invocations[0].index("--settings") + 1])
        assert ro_settings["toolPermission"] == "request-review"
        assert "unsandboxed(*)" in ro_settings["permissions"]["deny"]
        assert "download_url(*)" in ro_settings["permissions"]["deny"]
        assert any(call and call[0] == "acp" for call in invocations[1:])

    def test_finished_reason_error_preserves_stderr_and_real_error_exit3_timeout_shape(self, tmp_path: Path):
        mode_file = tmp_path / "mode.txt"
        fake_agy = _write_executable(
            tmp_path / "agy",
            f"""
            #!{sys.executable}
            import json, sys
            argv = sys.argv[1:]
            if "--help" in argv:
                print("  --output-format  format\\n  --settings  session settings")
                sys.exit(0)
            if "--version" in argv:
                print("1.5.18")
                sys.exit(0)
            sys.stdin.read()
            mode = open({str(mode_file)!r}, encoding="utf-8").read().strip()
            if mode == "err_stderr_json":
                sys.stderr.write('AGY_ERROR: {{"status":"RESOURCE_EXHAUSTED","message":"quota hit"}}\\n')
                sys.stderr.flush()
                print(json.dumps({{"status": "ERROR", "finished_reason": "error", "usage": {{"input_tokens": 11, "output_tokens": 2}}}}), flush=True)
                sys.exit(1)
            if mode == "err_stderr_stream":
                sys.stderr.write('AGY_ERROR: {{"status":"RESOURCE_EXHAUSTED","message":"quota hit"}}\\n')
                sys.stderr.flush()
                print(json.dumps({{"event": "result", "result": {{"status": "ERROR", "finished_reason": "error", "usage": {{"input_tokens": 11, "output_tokens": 2}}}}}}), flush=True)
                sys.exit(1)
            if mode == "real_timeout_json":
                print(json.dumps({{"status": "ERROR", "finished_reason": "print_timeout", "conversation_id": "conv-real-to", "error": "print timed out", "usage": {{"input_tokens": 90, "output_tokens": 10}}}}), flush=True)
                sys.exit(3)
            """,
        )
        ws = tmp_path / "repo"
        ws.mkdir()
        env = _make_auth_env(tmp_path, fake_agy)

        mode_file.write_text("err_stderr_json", encoding="utf-8")
        with pytest.raises(RuntimeError, match=r"finished_reason: error.*RESOURCE_EXHAUSTED"):
            agy_cli.run_agy_cli_ask({"prompt": "hi", "timeout_seconds": 5.0, "env": env})

        mode_file.write_text("err_stderr_stream", encoding="utf-8")
        with pytest.raises(RuntimeError, match=r"finished_reason: error.*RESOURCE_EXHAUSTED"):
            agy_cli.run_agy_cli_worker({"prompt": "hi", "workspace_dir": str(ws), "timeout_seconds": 5.0, "env": env})

        mode_file.write_text("real_timeout_json", encoding="utf-8")
        with pytest.raises(TimeoutError, match=r"finished_reason: print_timeout") as exc_to:
            agy_cli.run_agy_cli_ask({"prompt": "hi", "timeout_seconds": 5.0, "env": env})
        assert getattr(exc_to.value, "partial_agy_conversation_id", None) == "conv-real-to"
        assert getattr(exc_to.value, "partial_usage", {})["prompt_token_count"] == 90

    def test_structured_writer_settings_respects_read_budget(self, tmp_path: Path):
        args_log = tmp_path / "writer_args.json"
        fake_agy = _write_executable(
            tmp_path / "agy",
            f"""
            #!{sys.executable}
            import json, sys
            argv = sys.argv[1:]
            if "--help" in argv:
                print("  --output-format  format\\n  --settings  session settings")
                sys.exit(0)
            if "--version" in argv:
                print("1.5.18")
                sys.exit(0)
            with open({str(args_log)!r}, "w", encoding="utf-8") as fh:
                json.dump(argv, fh)
            sys.stdin.read()
            print(json.dumps({{"status": "SUCCESS", "response": "{{\\"ok\\": true}}", "usage": {{"input_tokens": 8, "output_tokens": 4}}}}))
            sys.exit(0)
            """,
        )
        ws = tmp_path / "repo"
        ws.mkdir()
        env = _make_auth_env(tmp_path, fake_agy)
        schema = {"type": "object", "properties": {"ok": {"type": "boolean"}}}

        agy_cli.run_agy_cli_structured_writer(
            prompt="generate",
            system_instruction="sys",
            model="gemini-3.8-flash",
            thinking_level="LOW",
            json_schema=schema,
            read_budget=0,
            workspace_dir=ws,
            env=env,
        )
        argv_zero = json.loads(args_log.read_text(encoding="utf-8"))
        settings_zero = json.loads(argv_zero[argv_zero.index("--settings") + 1])
        assert settings_zero["toolPermission"] == "strict"
        assert "read_file(*)" in settings_zero["permissions"]["deny"]

        agy_cli.run_agy_cli_structured_writer(
            prompt="read then generate",
            system_instruction="sys",
            model="gemini-3.8-flash",
            thinking_level="LOW",
            json_schema=schema,
            read_budget=2,
            workspace_dir=ws,
            env=env,
        )
        argv_rb = json.loads(args_log.read_text(encoding="utf-8"))
        settings_rb = json.loads(argv_rb[argv_rb.index("--settings") + 1])
        assert settings_rb["toolPermission"] == "request-review"
        assert "read_file(*)" not in settings_rb["permissions"]["deny"]
        assert "write_file(*)" in settings_rb["permissions"]["deny"]


class TestMinimumVersionFloor:
    @pytest.mark.parametrize(
        ("version", "below"),
        [
            ("1.0.9", True),
            ("1.1.11", True),
            ("v1.1.11", True),
            ("0.99.99", True),
            ("1.1.12", False),
            ("1.1.12-ext", False),
            ("1.5.18", False),
            ("2.0.0", False),
            (None, False),
            ("", False),
            ("dev-build", False),
        ],
    )
    def test_version_floor_comparison(self, version: str | None, below: bool):
        assert agy_cli.is_agy_version_below_floor(version) is below

    def test_probe_version_ignores_json_payloads(self, tmp_path: Path):
        fake_agy = _write_executable(
            tmp_path / "agy",
            f"""
            #!{sys.executable}
            import json, sys
            if "--help" in sys.argv[1:]:
                print("  --output-format  format")
                sys.exit(0)
            print(json.dumps({{"status": "SUCCESS", "v": "0.1.0"}}))
            sys.exit(0)
            """,
        )
        assert agy_cli.probe_agy_cli_version(fake_agy, env={"HOME": str(tmp_path), "PATH": "/usr/bin:/bin"}) is None

    def test_outdated_agy_blocked_in_offline_inspect_runtime_ensure_and_doctor(self, tmp_path: Path):
        fake_agy = _write_executable(
            tmp_path / "agy",
            f"""
            #!{sys.executable}
            import sys
            if "--help" in sys.argv[1:]:
                print("  --output-format  format")
                sys.exit(0)
            if "--version" in sys.argv[1:]:
                print("1.1.11")
                sys.exit(0)
            sys.exit(0)
            """,
        )
        env = _make_auth_env(tmp_path, fake_agy, CC_AGY_AUTH_MODE="gemini_enterprise")

        # 1. Runtime call blocks via `agy --version` even without a manifest file.
        with pytest.raises(RuntimeError, match=r"1\.1\.11.*1\.1\.12.*agy update"):
            agy_cli.run_agy_cli_ask({"prompt": "hi", "timeout_seconds": 3.0, "env": env})

        # 2. ensure_agy_cli_installed refuses explicit CC_AGY_CLI_BIN below floor.
        boot = agy_cli.ensure_agy_cli_installed(REPO_ROOT, env=env)
        assert boot["ok"] is False
        assert "1.1.11" in str(boot.get("error"))
        assert "1.1.12" in str(boot.get("error"))

        # 3. inspect_agy_cli_offline blocks when manifest reports outdated version.
        (tmp_path / "agy.manifest.json").write_text(json.dumps({"version": "1.1.11"}), encoding="utf-8")
        offline = agy_cli.inspect_agy_cli_offline(env)
        assert offline["ok"] is False
        assert offline["version_unsupported"] is True
        assert offline["min_supported_version"] == "1.1.12"
        assert "1.1.11" in str(offline["error"])
        assert "agy update" in str(offline["remediation"])

        # 4. doctor surfaces outdated binary as an issue and does NOT mask it as pending_login.
        (tmp_path / "agy-cfg" / "antigravity-oauth-token").unlink()
        (tmp_path / "agy-cfg" / "cache" / "onboarding.json").unlink()
        doc = run_doctor(workspace_root=str(tmp_path), env=env, allow_pending_login=True)
        assert doc["healthy"] is False
        assert doc["auth"]["agy_cli"]["version_unsupported"] is True
        assert not doc["auth"]["agy_cli"].get("pending_login")
        assert any("1.1.11" in issue and "1.1.12" in issue for issue in doc["issues"])

    def test_cold_supports_settings_flag_and_stale_manifest_after_agy_update(self, tmp_path: Path):
        # 1. Cold supports_agy_settings_flag probes via is_external_agy_binary directly.
        fake_agy = _write_executable(
            tmp_path / "agy",
            f"""
            #!{sys.executable}
            import json, sys
            argv = sys.argv[1:]
            if "--help" in argv:
                print("  --output-format  format\\n  --settings  session settings")
                sys.exit(0)
            if "--version" in argv:
                print("1.5.18")
                sys.exit(0)
            sys.stdin.read()
            print(json.dumps({{"status": "SUCCESS", "response": "updated"}}))
            sys.exit(0)
            """,
        )
        env = _make_auth_env(tmp_path, fake_agy, CC_AGY_AUTH_MODE="gemini_enterprise")
        assert agy_cli.supports_agy_settings_flag(fake_agy, env=env) is True

        # 2. Stale agy.manifest.json left behind after `agy update` does NOT keep blocking.
        manifest = tmp_path / "agy.manifest.json"
        manifest.write_text(json.dumps({"version": "1.1.11"}), encoding="utf-8")
        # Even if the manifest has a newer mtime than an archive-extracted binary,
        # live `agy --version` (1.5.18) overrides the stale manifest in runtime and doctor.
        assert agy_cli.probe_agy_cli_version(fake_agy, env=env) == "1.5.18"
        res = agy_cli.run_agy_cli_ask({"prompt": "hi", "timeout_seconds": 5.0, "env": env})
        assert res["text"] == "updated"
        doc = run_doctor(workspace_root=str(tmp_path), env=env, allow_pending_login=True)
        assert doc["auth"]["agy_cli"]["version"] == "1.5.18"
        assert doc["auth"]["agy_cli"]["version_unsupported"] is False
        assert not any("1.1.11" in issue for issue in doc["issues"])

        # 3. Unrelated binary does NOT inherit managed_agy_bin_dir/agy.manifest.json.
        managed_dir = tmp_path / "managed_bin"
        managed_dir.mkdir()
        (managed_dir / "agy.manifest.json").write_text(json.dumps({"version": "1.5.18"}), encoding="utf-8")
        other_agy = _write_executable(
            tmp_path / "other" / "agy",
            f"""
            #!{sys.executable}
            import sys
            if "--help" in sys.argv[1:]:
                print("  --output-format  format")
                sys.exit(0)
            if "--version" in sys.argv[1:]:
                print("1.0.9")
                sys.exit(0)
            sys.exit(0)
            """,
        )
        other_env = _make_auth_env(
            tmp_path,
            other_agy,
            CC_AGY_CLI_INSTALL_DIR=str(managed_dir),
            CC_AGY_AUTH_MODE="gemini_enterprise",
        )
        assert agy_cli._read_installed_agy_version_offline(other_agy, env=other_env) is None
        assert agy_cli.probe_agy_cli_version(other_agy, env=other_env) == "1.0.9"
        assert doc["auth"]["agy_cli"]["settings_supported"] is True

        # 4. Banner-style "Antigravity CLI 1.0.9" version output is parsed and blocked.
        banner_agy = _write_executable(
            tmp_path / "banner" / "agy",
            f"""
            #!{sys.executable}
            import sys
            if "--help" in sys.argv[1:]:
                print("  --output-format  format")
                sys.exit(0)
            if "--version" in sys.argv[1:]:
                print("Antigravity CLI 1.0.9")
                sys.exit(0)
            sys.exit(0)
            """,
        )
        assert agy_cli.probe_agy_cli_version(banner_agy, env=env) == "1.0.9"
        banner_env = _make_auth_env(tmp_path, banner_agy, CC_AGY_AUTH_MODE="gemini_enterprise")
        with pytest.raises(RuntimeError, match=r"1\.0\.9.*1\.1\.12"):
            agy_cli.run_agy_cli_ask({"prompt": "hi", "timeout_seconds": 3.0, "env": banner_env})

        # 5. Pinning CC_AGY_CLI_VERSION below floor fails fast in ensure_agy_cli_installed.
        pin_res = agy_cli.ensure_agy_cli_installed(
            REPO_ROOT,
            env={
                "HOME": str(tmp_path),
                "PATH": "/usr/bin:/bin",
                "CC_AGY_CLI_VERSION": "1.1.10",
                "CC_AGY_CLI_MANIFEST_URL": "file:///nonexistent/should-not-be-read.json",
            },
        )
        assert pin_res["ok"] is False
        assert pin_res["bootstrapped"] is False
        assert "1.1.10" in str(pin_res.get("error"))
        assert "1.1.12" in str(pin_res.get("error"))


"""Regression tests for the 2026-12 hardening, stdio, sandbox, and hygiene fixes."""

from __future__ import annotations

import asyncio
from collections.abc import Iterator
from concurrent.futures import Future
from contextlib import contextmanager
import gc
import importlib
import importlib.util
import io
import json
import os
from pathlib import Path
import subprocess
import sys
import threading
import time
from typing import Any

import pytest

from server.agy_cli import (
    _is_terminal_ndjson_line,
    _start_pipe_chunk_drainer,
    select_fallback_agy_model,
)
from server.batch_plan import BatchPlan
from server.batch_runner import _PLAN_LOCKS, FileBatchRunner
from server.jobs import JobManager
from server.mcp_stdio import (
    _MAX_CONTENT_LENGTH_BYTES,
    MCPServer,
    _is_valid_req_id,
    _parse_content_length_headers,
    _write_response,
    serve_stdio,
)
from server.receipts import ReceiptStore, scrub_receipt_for_export
from server.regions import GLOBAL_ONLY_MODELS, LONG_DECODE_MODELS, MODEL_PRICING_PER_1M_USD
from server import worker_sandbox


def _frame(payload: dict[str, Any] | list[Any], *, content_type_first: bool = False) -> bytes:
    body = json.dumps(payload, separators=(",", ":")).encode("utf-8")
    cl = f"Content-Length: {len(body)}\r\n".encode("ascii")
    ct = b"Content-Type: application/vscode-jsonrpc; charset=utf-8\r\n"
    headers = (ct + cl) if content_type_first else cl
    return headers + b"\r\n" + body


def _parse_framed(raw: bytes) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    idx = 0
    while idx < len(raw):
        sep = raw.find(b"\r\n\r\n", idx)
        assert sep != -1, f"Missing header separator in {raw[idx:]!r}"
        header_lines = raw[idx:sep].split(b"\r\n")
        length, err, _ = _parse_content_length_headers(header_lines)
        assert err is None and length is not None
        start = sep + 4
        out.append(json.loads(raw[start : start + length].decode("utf-8")))
        idx = start + length
    return out


class _DummyServer:
    """Minimal MCPServer double for testing `serve_stdio` transport semantics."""

    def __init__(self, handler: Any) -> None:
        self._handler = handler
        self.notify: Any = None
        self.job_manager = None

    def handle_Message(self, msg: Any) -> Any:
        return self._handler(msg, self)

    def resolve_client_response(self, msg: dict[str, Any]) -> None:
        del msg

    def cancel_pending_client_requests(self) -> None:
        return None


def test_scrub_receipt_preserves_dict_keys_and_scrubs_values(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    fake_home = tmp_path / "home"
    fake_ws = fake_home / "repo"
    fake_ws.mkdir(parents=True)
    monkeypatch.setattr("server.runtime_env.user_home", lambda: fake_home)

    receipt = {
        "status": "ok",
        "vertex_project": "status",
        "job_id": "abc",
        "cost": {"total_cost_cents": 1.0},
        "nested": {
            "status": f"deployed to status at {fake_ws / 'app.py'} and {fake_home / 'notes.txt'}",
            "items": ["status", str(fake_ws), str(fake_home), 42, True, None],
        },
    }
    scrubbed = scrub_receipt_for_export(receipt, workspace_root=str(fake_ws))
    assert "status" in scrubbed
    assert "<paying-project>" not in scrubbed
    assert scrubbed["status"] == "ok"
    assert scrubbed["vertex_project"] == "<paying-project>"
    assert "status" in scrubbed["nested"]
    assert scrubbed["nested"]["status"] == (
        f"deployed to <paying-project> at /workspace{os.sep}app.py and /home/user{os.sep}notes.txt"
    )
    assert scrubbed["nested"]["items"] == ["<paying-project>", "/workspace", "/home/user", 42, True, None]

    # Longest-first ordering: project_id matching a username inside workspace/home must not break path scrubbing.
    alice_home = tmp_path / "users" / "alice"
    alice_ws = alice_home / "myproj"
    alice_ws.mkdir(parents=True)
    monkeypatch.setattr("server.runtime_env.user_home", lambda: alice_home)
    overlap = scrub_receipt_for_export(
        {
            "status": "ok",
            "vertex_project": "alice",
            "path": str(alice_ws / "secret.py"),
            "files": {str(alice_ws / "a.py"): 1, str(alice_home / "b.py"): 2},
        },
        workspace_root=str(alice_ws),
    )
    assert overlap["path"] == f"/workspace{os.sep}secret.py"
    assert overlap["files"] == {f"/workspace{os.sep}a.py": 1, f"/home/user{os.sep}b.py": 2}
    # Root workspace "/" must never rewrite every separator.
    root_scrub = scrub_receipt_for_export({"path": "/a/b"}, workspace_root="/")
    assert root_scrub["path"] == "/a/b"


def test_serve_stdio_content_type_before_content_length_and_early_notify() -> None:
    def handler(msg: dict[str, Any], srv: _DummyServer) -> dict[str, Any]:
        srv.notify({"jsonrpc": "2.0", "method": "notifications/ping", "params": {}})
        return {"jsonrpc": "2.0", "id": msg["id"], "result": {"ok": True}}

    raw_in = _frame({"jsonrpc": "2.0", "id": 1, "method": "ping"}, content_type_first=True)
    out = io.BytesIO()
    serve_stdio(server=_DummyServer(handler), in_stream=io.BytesIO(raw_in), out_stream=out)
    responses = _parse_framed(out.getvalue())
    assert [r.get("method") or r.get("id") for r in responses] == ["notifications/ping", 1]


def test_serve_stdio_rejects_oversized_content_length_without_reading() -> None:
    too_big = _MAX_CONTENT_LENGTH_BYTES + 1
    raw_in = f"Content-Length: {too_big}\r\n\r\n".encode("ascii")
    out = io.BytesIO()
    serve_stdio(server=_DummyServer(lambda m, s: None), in_stream=io.BytesIO(raw_in), out_stream=out)
    responses = _parse_framed(out.getvalue())
    assert len(responses) == 1
    assert responses[0]["error"]["code"] == -32700
    assert "exceeds maximum" in responses[0]["error"]["message"]


def test_serve_stdio_truncated_eof_breaks_without_spurious_error() -> None:
    raw_in = b"Content-Length: 50\r\n\r\n{\"jsonrpc\":\"2.0\""
    out = io.BytesIO()
    serve_stdio(server=_DummyServer(lambda m, s: None), in_stream=io.BytesIO(raw_in), out_stream=out)
    assert out.getvalue() == b""


def test_serve_stdio_error_shape_for_tool_vs_non_tool_and_invalid_ids() -> None:
    assert _is_valid_req_id(1)
    assert _is_valid_req_id("req-1")
    assert not _is_valid_req_id(True)
    assert not _is_valid_req_id(False)
    assert not _is_valid_req_id([])
    assert not _is_valid_req_id({})

    def handler(msg: dict[str, Any], _srv: _DummyServer) -> dict[str, Any]:
        if msg.get("method") == "initialize":
            raise asyncio.CancelledError("boom-init")
        if msg.get("method") == "tools/call":
            if msg.get("id") == 2:
                raise RuntimeError("boom-tool")
            return {"jsonrpc": "2.0", "id": msg.get("id"), "result": {"content": []}}
        return {"jsonrpc": "2.0", "id": msg.get("id"), "result": {}}

    lines = [
        {"jsonrpc": "2.0", "id": 1, "method": "initialize"},
        {"jsonrpc": "2.0", "id": 2, "method": "tools/call", "params": {"name": "doctor"}},
        {"jsonrpc": "2.0", "id": [], "method": "tools/call", "params": {"name": "doctor"}},
        {"jsonrpc": "2.0", "id": True, "method": "tools/call", "params": {"name": "doctor"}},
        {"jsonrpc": "2.0", "method": "notifications/cancelled", "params": {"requestId": {}}},
        {"jsonrpc": "2.0", "method": "notifications/cancelled", "params": {"requestId": True}},
        {"jsonrpc": "2.0", "id": 3, "method": "ping"},
    ]
    raw_in = b"".join(json.dumps(m).encode("utf-8") + b"\n" for m in lines)
    out = io.BytesIO()
    serve_stdio(server=_DummyServer(handler), in_stream=io.BytesIO(raw_in), out_stream=out)
    by_id = {
        resp["id"]: resp
        for line in out.getvalue().splitlines()
        if line.strip() and isinstance((resp := json.loads(line)), dict) and _is_valid_req_id(resp.get("id"))
    }
    assert by_id[1]["error"]["code"] == -32603
    assert by_id[2]["result"]["isError"] is True
    assert by_id[3]["result"] == {}


def test_mcp_server_handle_message_ignores_unhashable_cancel_id(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    store = ReceiptStore(tmp_path / "data", workspace_root=tmp_path)
    srv = MCPServer(job_manager=JobManager(workspace_root=tmp_path, store=store), store=store)
    try:
        assert srv.handle_message({"jsonrpc": "2.0", "method": "notifications/cancelled", "params": {"requestId": []}}) is None
        assert srv.handle_message({"jsonrpc": "2.0", "method": "notifications/cancelled", "params": {"requestId": False}}) is None
        # Real MCPServer rejects invalid IDs (-32600) and never lets id=True clobber id=1 cancel guard.
        stop_1 = threading.Event()
        with srv._cancel_lock:
            srv._active_stops[1] = stop_1
        for bad_id in ([], {}, True, False, 1.5):
            bad_resp = srv.handle_message(
                {"jsonrpc": "2.0", "id": bad_id, "method": "tools/call", "params": {"name": "delegate_result", "arguments": {}}}
            )
            assert bad_resp is not None and bad_resp["id"] is None and bad_resp["error"]["code"] == -32600
        with srv._cancel_lock:
            assert srv._active_stops.get(1) is stop_1
        monkeypatch.setattr("server.mcp_stdio.get_tool_definitions", lambda: (_ for _ in ()).throw(RuntimeError("boom")))
        err_resp = srv.handle_message({"jsonrpc": "2.0", "id": 9, "method": "tools/list"})
        assert err_resp is not None and err_resp["error"]["code"] == -32603
    finally:
        srv.job_manager.shutdown(wait=False)


def test_write_response_swallows_broken_pipe() -> None:
    class _BrokenWriter:
        def write(self, _data: bytes) -> int:
            raise BrokenPipeError("pipe closed")

        def flush(self) -> None:
            return None

    _write_response(_BrokenWriter(), {"jsonrpc": "2.0", "id": 1, "result": {}}, False)  # type: ignore[arg-type]


def test_job_manager_has_running_workers(tmp_path: Path) -> None:
    jm = JobManager(workspace_root=tmp_path, store=ReceiptStore(tmp_path / "data", workspace_root=tmp_path))
    try:
        assert jm.has_running_workers() is False
        fut: Future[None] = Future()
        with jm._lock:
            jm._futures["j1"] = fut
        assert jm.has_running_workers() is True
        fut.set_result(None)
        assert jm.has_running_workers() is False
    finally:
        jm.shutdown(wait=False)


@contextmanager
def _load_main_isolated(monkeypatch: pytest.MonkeyPatch) -> Iterator[Any]:
    """Import `server/main.py` without mutating caller `sys.path`, `CC_AGY_IN_MCP_SERVER`, or host install state."""
    orig_path = list(sys.path)
    orig_in_mcp = os.environ.get("CC_AGY_IN_MCP_SERVER")
    orig_reexec = os.environ.get("_CC_AGY_REEXEC")
    orig_mod = sys.modules.pop("server.main", None)
    monkeypatch.setattr("server.runtime_env.write_plugin_root_pointer", lambda _p: None)
    monkeypatch.setenv("_CC_AGY_REEXEC", "1")
    main_path = Path(__file__).resolve().parent.parent / "server" / "main.py"
    spec = importlib.util.spec_from_file_location("_cc_agy_test_main", main_path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    try:
        spec.loader.exec_module(mod)
        # Restore sys.path/env immediately so `_bare_python_agy_sdk_stub` stays visible to later imports.
        sys.path[:] = orig_path
        importlib.invalidate_caches()
        yield mod
    finally:
        sys.path[:] = orig_path
        importlib.invalidate_caches()
        sys.modules.pop("_cc_agy_test_main", None)
        if orig_mod is not None:
            sys.modules["server.main"] = orig_mod
        if orig_in_mcp is None:
            os.environ.pop("CC_AGY_IN_MCP_SERVER", None)
        else:
            os.environ["CC_AGY_IN_MCP_SERVER"] = orig_in_mcp
        if orig_reexec is None:
            os.environ.pop("_CC_AGY_REEXEC", None)
        else:
            os.environ["_CC_AGY_REEXEC"] = orig_reexec


def test_main_reexec_windows_uses_subprocess_call(monkeypatch: pytest.MonkeyPatch) -> None:
    with _load_main_isolated(monkeypatch) as main_mod:
        monkeypatch.setenv("_CC_AGY_REEXEC", "0")
        monkeypatch.setattr(sys, "platform", "win32")
        monkeypatch.setattr(sys, "argv", ["server/main.py", "--flag"])
        seen: list[list[str]] = []
        monkeypatch.setattr(subprocess, "call", lambda cmd: (seen.append(list(cmd)), 7)[1])
        monkeypatch.setattr(os, "execv", lambda *_a, **_k: (_ for _ in ()).throw(AssertionError("os.execv called")))
        with pytest.raises(SystemExit) as exc_info:
            main_mod._reexec_python("C:/Python/python.exe")
        assert exc_info.value.code == 7
        assert seen == [["C:/Python/python.exe", "server/main.py", "--flag"]]
        assert os.environ.get("_CC_AGY_REEXEC") == "1"


def test_main_bootstrap_cleans_marker_on_popen_error_and_child_exception(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    with _load_main_isolated(monkeypatch) as main_mod:
        real_popen = subprocess.Popen
        venv_dir = tmp_path / "sdk-venv"
        marker = tmp_path / "venv-bootstrap.started"
        monkeypatch.setattr("server.runtime_env.managed_venv_dir", lambda _env=None: venv_dir)

        def _boom_popen(*_a: Any, **_k: Any) -> Any:
            raise OSError("spawn failed")

        monkeypatch.setattr(subprocess, "Popen", _boom_popen)
        main_mod._start_background_sdk_bootstrap()
        assert not marker.exists()

        captured_cmd: list[str] = []

        def _capture_popen(cmd: list[str], **_k: Any) -> Any:
            captured_cmd.extend(cmd)
            return object()

        monkeypatch.setattr(subprocess, "Popen", _capture_popen)
        main_mod._start_background_sdk_bootstrap()
        assert marker.exists()
        monkeypatch.setattr(subprocess, "Popen", real_popen)
        code_str = captured_cmd[2]
        # Execute the child bootstrap snippet with a fake root whose ensure_sdk_venv raises.
        fake_root = tmp_path / "fake_root"
        (fake_root / "server").mkdir(parents=True)
        (fake_root / "server" / "__init__.py").write_text("", encoding="utf-8")
        (fake_root / "server" / "runtime_env.py").write_text(
            "def ensure_sdk_venv(*a, **k):\n    raise RuntimeError('boom')\n",
            encoding="utf-8",
        )
        proc = subprocess.run([sys.executable, "-c", code_str, str(fake_root), str(marker)], capture_output=True)
        assert proc.returncode != 0
        assert not marker.exists()


def test_main_sigterm_unwinds_to_finally_cleanup(monkeypatch: pytest.MonkeyPatch) -> None:
    import signal

    with _load_main_isolated(monkeypatch) as main_mod:
        calls: list[str] = []

        class _FakeJM:
            def mark_running_interrupted(self) -> None:
                calls.append("interrupt")

            def shutdown(self, wait: bool = False) -> None:
                calls.append(f"shutdown:{wait}")

        class _FakeMCP:
            def __init__(self) -> None:
                self.job_manager = _FakeJM()

        handlers: dict[int, Any] = {}
        monkeypatch.setattr(main_mod, "MCPServer", _FakeMCP)
        monkeypatch.setattr(main_mod.signal, "signal", lambda sig, fn: handlers.setdefault(sig, fn))
        monkeypatch.setattr(main_mod.atexit, "register", lambda _fn: None)

        def _fake_serve(_srv: Any) -> None:
            handlers[signal.SIGTERM](signal.SIGTERM, None)

        monkeypatch.setattr(main_mod, "serve_stdio", _fake_serve)
        with pytest.raises(SystemExit) as exc_info:
            main_mod.main()
        assert exc_info.value.code == 128 + signal.SIGTERM
        assert calls == ["interrupt", "shutdown:False"]


def test_pipe_chunk_drainer_bounds_memory_and_drains_eof() -> None:
    payload = (b"H" * 1000) + (b"M" * 200_000) + (b"T" * 1000)
    stream = io.BytesIO(payload)
    chunks: list[bytes] = []
    t = _start_pipe_chunk_drainer(stream, chunks, max_bytes=1024, keep_tail=True)
    t.join(timeout=5.0)
    assert not t.is_alive()
    assert stream.tell() == len(payload)
    joined = b"".join(chunks)
    assert joined.startswith(b"H" * 512)
    assert joined.endswith(b"T" * 512)
    assert b"truncated 200976 bytes" in joined

    stream2 = io.BytesIO(payload)
    chunks2: list[bytes] = []
    truncated = threading.Event()
    t2 = _start_pipe_chunk_drainer(stream2, chunks2, max_bytes=1024, keep_tail=False, truncated=truncated)
    t2.join(timeout=5.0)
    assert truncated.is_set()
    assert stream2.tell() == len(payload)
    assert len(b"".join(chunks2)) <= 1024

    assert _is_terminal_ndjson_line(b'{"type":"result","result":{"text":"ok"}}\n')
    assert _is_terminal_ndjson_line(b'{"type":"RESULT","text":"ok"}\n')
    assert not _is_terminal_ndjson_line(b'{"type":"step_update","step_update":{"text_delta":"hi","result":"ok"}}\n')
    assert not _is_terminal_ndjson_line(
        b'{"type":"step_update","step_update":{"tool_info":{"name":"write_file","parameters":{"schema":{"type":"result"}}}}}\n'
    )

    # Compacting an oversized step_update keeps usage & tool_info.name for live budget accounting.
    from server.agy_cli import _compact_oversized_stream_line

    big_step = json.dumps(
        {
            "type": "step_update",
            "step_update": {
                "step_index": 3,
                "usage": {"input_tokens": 100, "output_tokens": 50},
                "tool_info": {"name": "write_file", "parameters": {"content": "x" * 1000}},
            },
        }
    ).encode("utf-8")
    compacted = _compact_oversized_stream_line(big_step)
    assert compacted is not None
    c_obj = json.loads(compacted)
    assert c_obj["step_update"] == {
        "step_index": 3,
        "usage": {"input_tokens": 100, "output_tokens": 50},
        "tool_info": {"name": "write_file"},
    }


def test_plan_locks_evicted_when_unreferenced(tmp_path: Path) -> None:
    fp = f"test-fp-{time.time_ns()}"
    runner = FileBatchRunner.__new__(FileBatchRunner)
    runner.store = ReceiptStore(tmp_path / "data", workspace_root=tmp_path)
    plan = BatchPlan.__new__(BatchPlan)
    object.__setattr__(plan, "raw_fingerprint", fp)
    lk1, _ = runner._plan_lock(plan)
    lk2, _ = runner._plan_lock(plan)
    assert lk1 is lk2
    assert fp in _PLAN_LOCKS
    del lk1, lk2
    gc.collect()
    assert fp not in _PLAN_LOCKS


@pytest.mark.skipif(sys.platform == "win32", reason="bwrap and unprivileged symlinks are POSIX-only")
def test_bwrap_resolves_symlink_exec_and_skips_multicall(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    ws = tmp_path / "ws"
    cfg = tmp_path / "cfg"
    home = tmp_path / "home"
    bindir = tmp_path / "bin"
    for d in (ws, cfg, home, bindir):
        d.mkdir(parents=True)
    real_ssh = bindir / "openssh-real"
    real_ssh.write_bytes(b"bin")
    link_ssh = bindir / "ssh"
    link_ssh.symlink_to(real_ssh)
    busybox = bindir / "busybox"
    busybox.write_bytes(b"bb")
    link_scp = bindir / "scp"
    link_scp.symlink_to(busybox)

    monkeypatch.setattr(worker_sandbox, "_MASKED_EXEC_PATHS", (str(link_ssh), str(real_ssh), str(link_scp)))
    args = worker_sandbox.build_bwrap_prefix(
        "bwrap", workspace=ws, config_dir=cfg, home=home, adc_path=None, env={"HOME": str(home)}
    )
    dev_binds = [args[i + 2] for i in range(len(args) - 2) if args[i] == "--dev-bind" and args[i + 1] == "/dev/null"]
    assert dev_binds.count(str(real_ssh.resolve())) == 1
    assert str(busybox.resolve()) not in dev_binds


def test_select_fallback_supports_neon_and_legacy_aliases_removed() -> None:
    from server.gateway import DEFAULT_PRICES_PER_MTOK
    from server.regions import DEFAULT_ESCALATION_MODEL

    assert DEFAULT_ESCALATION_MODEL == "gemini-4-neon"
    carbon_rate = MODEL_PRICING_PER_1M_USD["gemini-4-carbon"]
    assert (carbon_rate["input"], carbon_rate["cached_input"], carbon_rate["output"]) == (4.0, 0.2, 20.0)
    assert DEFAULT_PRICES_PER_MTOK["gemini-4-carbon"] == (4.0, 0.2, 20.0)
    catalog = ["gemini-4-hydrogen-medium", "gemini-4-neon-high", "gemini-4-neon-medium", "gemini-4-carbon-high"]
    assert select_fallback_agy_model("gemini-4-neon", "medium", catalog) == "gemini-4-neon-medium"
    for removed in ("carbon-g", "carbon-g-zero", "bon-experiment-arm-226"):
        assert removed not in GLOBAL_ONLY_MODELS
        assert removed not in LONG_DECODE_MODELS
        assert removed not in MODEL_PRICING_PER_1M_USD


def test_lint_ast_flags_new_silent_except_exception_pass(tmp_path: Path) -> None:
    import scripts.lint_ast as lint_ast

    bad = tmp_path / "new_mod.py"
    bad.write_text("def f():\n    try:\n        return 1\n    except Exception:\n        pass\n", encoding="utf-8")
    errs = lint_ast.lint_file(bad, "server/new_mod.py")
    assert any("unannotated `except Exception: pass`" in e for e in errs)

    good = tmp_path / "ok_mod.py"
    good.write_text(
        "def f():\n    try:\n        return 1\n    except Exception:  # allow-silent-except: best-effort\n        pass\n",
        encoding="utf-8",
    )
    assert lint_ast.lint_file(good, "server/ok_mod.py") == []


def test_serve_stdio_batch_cancel_keeps_siblings_and_batch_error_replies() -> None:
    gate = threading.Event()
    started = threading.Barrier(5, timeout=5.0)
    batch_seen: list[int] = []

    def handler(msg: Any, _srv: _DummyServer) -> Any:
        if isinstance(msg, dict) and msg.get("id") in (10, 11):
            batch_seen.append(msg["id"])
            return {"jsonrpc": "2.0", "id": msg["id"], "result": {"ok": True}}
        if isinstance(msg, dict) and msg.get("method") == "tools/call":
            started.wait()
            gate.wait(timeout=5.0)
            return {"jsonrpc": "2.0", "id": msg["id"], "result": {"ok": True}}
        return None

    r_fd, w_fd = os.pipe()
    in_f = os.fdopen(r_fd, "rb")
    out = io.BytesIO()
    srv_thread = threading.Thread(target=serve_stdio, args=(_DummyServer(handler), in_f, out), daemon=True)
    srv_thread.start()
    try:
        for i in range(4):
            os.write(w_fd, (json.dumps({"jsonrpc": "2.0", "id": i, "method": "tools/call", "params": {"name": "doctor"}}) + "\n").encode())
        started.wait()
        batch = [
            {"jsonrpc": "2.0", "id": 10, "method": "tools/call", "params": {"name": "doctor"}},
            {"jsonrpc": "2.0", "id": 11, "method": "tools/call", "params": {"name": "doctor"}},
        ]
        os.write(w_fd, (json.dumps(batch) + "\n").encode())
        os.write(w_fd, (json.dumps({"jsonrpc": "2.0", "method": "notifications/cancelled", "params": {"requestId": 10}}) + "\n").encode())
        time.sleep(0.05)
        gate.set()
    finally:
        os.close(w_fd)
    srv_thread.join(timeout=5.0)
    assert batch_seen == [11]
    got_ids: set[int] = set()
    for line in out.getvalue().splitlines():
        parsed = json.loads(line)
        items = parsed if isinstance(parsed, list) else [parsed]
        for item in items:
            if isinstance(item, dict) and isinstance(item.get("id"), int):
                got_ids.add(item["id"])
    assert 11 in got_ids and 10 not in got_ids

    # Batch-level exception returns -32603 per item rather than dropping the response.
    def boom_handler(_msg: Any, _srv: _DummyServer) -> Any:
        raise asyncio.CancelledError("batch boom")

    out_err = io.BytesIO()
    serve_stdio(
        server=_DummyServer(boom_handler),
        in_stream=io.BytesIO((json.dumps(batch) + "\n").encode()),
        out_stream=out_err,
    )
    err_items = json.loads(out_err.getvalue().decode("utf-8").strip())
    assert [(it["id"], it["error"]["code"]) for it in err_items] == [(10, -32603), (11, -32603)]

    # Mid-batch cancellation skips a not-yet-started sibling once item 10 is already running.
    item10_started = threading.Event()
    item10_release = threading.Event()
    inflight_seen: list[int] = []

    def inflight_handler(msg: Any, _srv: _DummyServer) -> Any:
        if isinstance(msg, dict) and msg.get("method") == "tools/call":
            inflight_seen.append(msg["id"])
            if msg["id"] == 10:
                item10_started.set()
                item10_release.wait(timeout=5.0)
            return {"jsonrpc": "2.0", "id": msg["id"], "result": {"ok": True}}
        return None

    r2, w2 = os.pipe()
    in_f2 = os.fdopen(r2, "rb")
    out2 = io.BytesIO()
    t2 = threading.Thread(target=serve_stdio, args=(_DummyServer(inflight_handler), in_f2, out2), daemon=True)
    t2.start()
    try:
        os.write(w2, (json.dumps(batch) + "\n").encode())
        assert item10_started.wait(timeout=5.0)
        os.write(w2, (json.dumps({"jsonrpc": "2.0", "method": "notifications/cancelled", "params": {"requestId": 11}}) + "\n").encode())
        time.sleep(0.05)
        item10_release.set()
    finally:
        os.close(w2)
    t2.join(timeout=5.0)
    assert inflight_seen == [10]


def test_serve_stdio_strict_headers_desync_and_ndjson_cap(monkeypatch: pytest.MonkeyPatch) -> None:
    import server.mcp_stdio as mcp_mod

    for bad in (b"+10", b"1_0", b"-1", b"9" * 5000):
        _, err, fatal = _parse_content_length_headers([b"Content-Length: " + bad])
        assert err is not None and fatal is True
    # Any invalid/malformed/conflicting framed header is fatal and must not execute the trailing body as NDJSON.
    for raw in (
        b'Content-Length: 10\r\nContent-Length: 20\r\n\r\n{"jsonrpc":"2.0","id":77,"method":"ping"}\n',
        b'Content-Length: +40\r\n\r\n{"jsonrpc":"2.0","id":77,"method":"ping"}\n',
        b'Content-Length: 40\r\nGARBAGE\r\n\r\n{"jsonrpc":"2.0","id":77,"method":"ping"}\n',
        b"Content-Length: " + b"9" * 5000 + b"\r\n\r\n",
        b"Content-Type: " + b"x" * 70_000 + b"\r\n\r\n",
    ):
        seen: list[Any] = []
        out = io.BytesIO()
        serve_stdio(server=_DummyServer(lambda m, _s: seen.append(m)), in_stream=io.BytesIO(raw), out_stream=out)
        assert seen == []
        assert _parse_framed(out.getvalue())[0]["error"]["code"] == -32700

    # Oversized NDJSON line is rejected with -32700.
    monkeypatch.setattr(mcp_mod, "_MAX_CONTENT_LENGTH_BYTES", 64)
    out2 = io.BytesIO()
    serve_stdio(server=_DummyServer(lambda m, _s: seen.append(m)), in_stream=io.BytesIO(b"{" + b"a" * 200 + b"\n"), out_stream=out2)
    assert seen == []
    assert json.loads(out2.getvalue().decode("utf-8"))["error"]["code"] == -32700


def test_pipe_drainer_publishes_tail_before_eof() -> None:
    r_fd, w_fd = os.pipe()
    reader = os.fdopen(r_fd, "rb")
    chunks: list[bytes] = []
    t = _start_pipe_chunk_drainer(reader, chunks, max_bytes=1024, keep_tail=True)
    try:
        os.write(w_fd, b"HEAD_START" + b"M" * 4000 + b"FATAL_LATEST_ERROR\n")
        deadline = time.monotonic() + 2.0
        while time.monotonic() < deadline and b"FATAL_LATEST_ERROR" not in b"".join(chunks):
            time.sleep(0.01)
        snap = b"".join(chunks)
        assert b"HEAD_START" in snap
        assert b"FATAL_LATEST_ERROR" in snap
        # Exact 8192-byte burst must also publish immediately while the pipe remains open.
        burst = b"B" * (8192 - len(b"TAIL_8K_EXACT")) + b"TAIL_8K_EXACT"
        os.write(w_fd, burst)
        deadline = time.monotonic() + 2.0
        while time.monotonic() < deadline and b"TAIL_8K_EXACT" not in b"".join(chunks):
            time.sleep(0.01)
        assert b"TAIL_8K_EXACT" in b"".join(chunks)
    finally:
        os.close(w_fd)
        t.join(timeout=2.0)
        reader.close()


def test_main_double_sigterm_and_bootstrap_import_error(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import signal

    with _load_main_isolated(monkeypatch) as main_mod:
        real_popen = subprocess.Popen
        calls: list[str] = []
        handlers: dict[int, Any] = {}

        class _FakeJM:
            def mark_running_interrupted(self) -> None:
                calls.append("interrupt")
                # Fire a second SIGTERM while cleanup is already running.
                fn = handlers.get(signal.SIGTERM)
                if callable(fn):
                    fn(signal.SIGTERM, None)

            def shutdown(self, wait: bool = False) -> None:
                calls.append(f"shutdown:{wait}")

        class _FakeMCP:
            def __init__(self) -> None:
                self.job_manager = _FakeJM()

        monkeypatch.setattr(main_mod, "MCPServer", _FakeMCP)
        monkeypatch.setattr(main_mod.signal, "signal", lambda sig, fn: handlers.__setitem__(sig, fn))
        monkeypatch.setattr(main_mod.atexit, "register", lambda _fn: None)
        monkeypatch.setattr(main_mod, "serve_stdio", lambda _s: handlers[signal.SIGTERM](signal.SIGTERM, None))
        with pytest.raises(SystemExit) as exc_info:
            main_mod.main()
        assert exc_info.value.code == 128 + signal.SIGTERM
        assert calls == ["interrupt", "shutdown:False"]
        assert handlers[signal.SIGTERM] == signal.SIG_DFL

        # Bootstrap child unlinks marker even when importing server.runtime_env fails.
        venv_dir = tmp_path / "sdk-venv"
        marker = tmp_path / "venv-bootstrap.started"
        monkeypatch.setattr("server.runtime_env.managed_venv_dir", lambda _env=None: venv_dir)
        captured: list[str] = []
        monkeypatch.setattr(subprocess, "Popen", lambda cmd, **_k: (captured.extend(cmd), object())[1])
        main_mod._start_background_sdk_bootstrap()
        assert marker.exists()
        monkeypatch.setattr(subprocess, "Popen", real_popen)
        broken_root = tmp_path / "broken_root"
        (broken_root / "server").mkdir(parents=True)
        (broken_root / "server" / "__init__.py").write_text("", encoding="utf-8")
        (broken_root / "server" / "runtime_env.py").write_text("raise ImportError('broken')\n", encoding="utf-8")
        proc = subprocess.run([sys.executable, "-c", captured[2], str(broken_root), str(marker)], capture_output=True)
        assert proc.returncode != 0
        assert not marker.exists()


def test_stream_json_oversized_result_fails_closed(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import server.agy_cli as cli_mod

    monkeypatch.setattr(cli_mod, "_STDOUT_JSON_MAX_CAPTURE_BYTES", 128)
    script = (
        "import sys\n"
        "sys.stdout.write('{\"type\":\"step_update\",\"step_update\":{\"text_delta\":\"partial\"}}\\n')\n"
        "sys.stdout.write('{\"type\":\"result\",\"status\":\"ERROR\",\"text\":\"' + 'x'*500 + '\"}\\n')\n"
        "sys.stdout.flush()\n"
    )
    fake_agy = tmp_path / "fake_agy.py"
    fake_agy.write_text(script, encoding="utf-8")
    real_popen = subprocess.Popen

    def _spawn(_cmd: Any, **kwargs: Any) -> Any:
        return real_popen([sys.executable, str(fake_agy)], **kwargs)

    monkeypatch.setattr(cli_mod.subprocess, "Popen", _spawn)
    res = cli_mod._run_stream_json_turn(
        agy_bin=str(fake_agy),
        prompt_text="hi",
        cwd=str(tmp_path),
        model="gemini-4-hydrogen",
        effort="low",
        mode="plan",
        skip_permissions=False,
        conversation_id=None,
        register_cancel=None,
        timeout_seconds=10.0,
    )
    assert res["ok"] is False
    assert "exceeded" in str(res["error"]).lower()


def test_warm_acp_session_marks_dead_on_oversized_stdout(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from server import agy_acp, agy_cli

    monkeypatch.setattr(agy_cli, "_STDOUT_JSON_MAX_CAPTURE_BYTES", 128)
    script = "import sys, time\nsys.stdout.write('x' * 400 + '\\n')\nsys.stdout.flush()\ntime.sleep(5)\n"
    fake = tmp_path / "fake_acp.py"
    fake.write_text(script, encoding="utf-8")
    real_popen = subprocess.Popen
    monkeypatch.setattr(agy_acp.subprocess, "Popen", lambda _c, **kw: real_popen([sys.executable, str(fake)], **kw))
    sess = agy_acp._spawn_acp_session_process(
        job_id="j-oversize",
        agy_bin=str(fake),
        cwd=str(tmp_path),
        env={},
        sandbox_prefix=(),
        use_agy_sandbox=False,
        skip_permissions=False,
        read_only=True,
        host_workspace_root=None,
    )
    try:
        assert sess.line_q.get(timeout=5.0) is None
        assert sess.stdout_oversized.is_set()
        assert sess.stdout_closed.is_set()
        assert sess.is_alive() is False
        # AcpSessionPool.get() must terminate a stdout-closed live child outside its lock.
        pool = agy_acp.AcpSessionPool()
        pool.put(sess)
        assert pool.get("j-oversize") is None
        assert sess.proc.poll() is not None
        assert sess.closed is True
    finally:
        agy_acp._terminate_warm_session(sess)

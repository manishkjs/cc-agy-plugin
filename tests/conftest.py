"""Shared pytest fixtures for cc-agy-plugin."""

from __future__ import annotations

import importlib.util
import os
from pathlib import Path
import sys

import pytest


def _has_module(name: str) -> bool:
    """Return True when `name` is importable, handling missing parent packages safely."""
    try:
        return importlib.util.find_spec(name) is not None
    except ModuleNotFoundError:
        return False


@pytest.fixture(scope="session")
def _bare_python_agy_sdk_stub(tmp_path_factory: pytest.TempPathFactory) -> Path | None:
    """Provide a lightweight `google.antigravity` namespace stub when running pytest on a bare interpreter."""
    if _has_module("google.antigravity"):
        return None
    stub_root = tmp_path_factory.mktemp("agy_sdk_stub")
    pkg = stub_root / "google" / "antigravity"
    pkg.mkdir(parents=True, exist_ok=True)
    (pkg / "__init__.py").write_text("from . import hooks, types\n", encoding="utf-8")
    (pkg / "types.py").write_text(
        "import asyncio\n\n"
        "class AntigravityCancelledError(asyncio.CancelledError):\n"
        "    pass\n\n"
        "class AntigravityConnectionError(Exception):\n"
        "    pass\n\n"
        "class AntigravityExecutionError(Exception):\n"
        "    pass\n\n"
        "class ToolCall:\n"
        "    def __init__(self, name='', id='', args=None):\n"
        "        self.name = name\n"
        "        self.id = id\n"
        "        self.args = args or {}\n\n"
        "class ToolResult:\n"
        "    def __init__(self, name='', id='', error=None, output=None):\n"
        "        self.name = name\n"
        "        self.id = id\n"
        "        self.error = error\n"
        "        self.output = output\n\n"
        "class HookResult:\n"
        "    def __init__(self, allow=True, reason=''):\n"
        "        self.allow = allow\n"
        "        self.reason = reason\n",
        encoding="utf-8",
    )
    (pkg / "hooks.py").write_text(
        "class _Hook:\n"
        "    def __init__(self, fn):\n"
        "        self._fn = fn\n"
        "    async def run(self, context=None, data=None):\n"
        "        return await self._fn(data)\n\n"
        "def pre_tool_call_decide(fn):\n"
        "    return _Hook(fn)\n\n"
        "def post_tool_call(fn):\n"
        "    return _Hook(fn)\n",
        encoding="utf-8",
    )
    if not _has_module("google.genai"):
        genai_pkg = stub_root / "google" / "genai"
        genai_pkg.mkdir(parents=True, exist_ok=True)
        (genai_pkg / "__init__.py").write_text("", encoding="utf-8")
    sys.path.insert(0, str(stub_root))
    importlib.invalidate_caches()
    return stub_root


@pytest.fixture(scope="session")
def _python_shim_dir(tmp_path_factory: pytest.TempPathFactory) -> Path | None:
    """A PATH directory holding only `python`/`python3` links to the interpreter running pytest.

    Subprocesses that call bare `python3` must get this interpreter. Prepending its whole
    directory (often `/usr/bin`) would also put every other tool there, such as an unrelated
    `/usr/bin/codex` or a `node` built without TypeScript, ahead of the user's own PATH.
    """
    if not sys.executable or os.name == "nt":
        return None
    shim = tmp_path_factory.mktemp("python_shim")
    exe = Path(sys.executable)
    names = {"python", "python3", f"python{sys.version_info.major}.{sys.version_info.minor}"}
    try:
        for name in names:
            (shim / name).symlink_to(exe)
    except OSError:
        return None
    return shim


@pytest.fixture(autouse=True)
def _isolated_agy_state(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    _bare_python_agy_sdk_stub: Path | None,
    _python_shim_dir: Path | None,
) -> None:
    """Keep `agy` caches out of the real home directory and pin test-only defaults.

    Tests that cover the model catalog turn it back on with `CC_AGY_MODEL_CATALOG=1` in
    the env mapping they pass to the code under test.
    """
    from server import agy_state

    if _bare_python_agy_sdk_stub is not None:
        stub_s = str(_bare_python_agy_sdk_stub)
        cur_pypath = os.environ.get("PYTHONPATH", "")
        if not cur_pypath.startswith(f"{stub_s}{os.pathsep}") and cur_pypath != stub_s:
            monkeypatch.setenv("PYTHONPATH", f"{stub_s}{os.pathsep}{cur_pypath}" if cur_pypath else stub_s)

    if sys.executable:
        cur_path = os.environ.get("PATH", "")
        if _python_shim_dir is not None:
            first = str(_python_shim_dir)
        else:  # Windows: the interpreter's own folder holds only Python itself.
            first = str(Path(sys.executable).resolve().parent)
        if first and not cur_path.startswith(f"{first}{os.pathsep}"):
            monkeypatch.setenv("PATH", f"{first}{os.pathsep}{cur_path}")
    if (os.environ.get("GEMINI_API_KEY") or "").strip() == "dummy-key":
        monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    gw_base = (os.environ.get("GOOGLE_GEMINI_BASE_URL") or "").strip()
    if "127.0.0.1" in gw_base or "localhost" in gw_base:
        monkeypatch.delenv("GOOGLE_GEMINI_BASE_URL", raising=False)
    monkeypatch.delenv("ANTHROPIC_VERTEX_PROJECT", raising=False)

    monkeypatch.setenv("CC_AGY_STATE_DIR", str(tmp_path / "agy-state"))
    monkeypatch.setenv("CC_AGY_MODEL_CATALOG", "0")
    # Existing worker tests check process and file behavior without a sandbox; the sandbox
    # tests in test_worker_hardening.py opt back in with CC_AGY_WORKER_SANDBOX=auto.
    monkeypatch.setenv("CC_AGY_WORKER_SANDBOX", "off")
    agy_state.clear_memory_caches()
    yield
    agy_state.clear_memory_caches()

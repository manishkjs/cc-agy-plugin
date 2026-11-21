"""Unit tests for parallel tool batching prompt sections and streak reminder hook."""

from __future__ import annotations

import asyncio
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from server.agy_runner import (
    PARALLEL_BATCHING_INSTRUCTION,
    PARALLEL_BATCHING_REMINDER,
    ParallelBatchTracker,
    _build_parallel_batch_reminder_hooks,
    _is_parallel_batch_reminder_enabled,
    _run_sdk_worker,
    build_worker_system_prompt,
)
from server.regions import estimate_tokens


def _make_step(
    step_type: str,
    *,
    source: str = "MODEL",
    step_index: int | None = None,
    step_id: str | None = None,
    is_complete_response: bool = False,
    usage_metadata: Any = None,
) -> SimpleNamespace:
    return SimpleNamespace(
        id=step_id,
        step_index=step_index,
        type=step_type,
        source=source,
        is_complete_response=is_complete_response,
        usage_metadata=usage_metadata,
    )


def test_parallel_batching_instruction_content_and_prompt_stability() -> None:
    text = PARALLEL_BATCHING_INSTRUCTION
    assert "re-sends the full conversation" in text
    assert "in parallel" in text
    for tool_name in ("search_dir", "find_file", "list_dir", "view_file", "ctx_get", "ctx_search", "edit_file", "create_file", "run_command"):
        assert tool_name in text
    assert "&&" in text and ";" in text

    for profile in ("full", "command-output", "read-only"):
        first = build_worker_system_prompt("/tmp/ws", profile=profile, has_report_to_lead=True)
        second = build_worker_system_prompt("/tmp/ws", profile=profile, has_report_to_lead=True)
        assert first == second
        assert estimate_tokens(first) < 350


def test_parallel_batch_tracker_ignores_subagent_depth_and_handles_real_sdk_steps() -> None:
    tracker = ParallelBatchTracker(min_streak=2, cooldown_turns=2)
    # Subagent steps (depth=1) must not pollute root trajectory streak
    assert tracker.observe_step(SimpleNamespace(type="THINKING", source="MODEL", step_index=0, depth=1)) is False
    assert tracker.observe_step(SimpleNamespace(type="TOOL_CALL", source="MODEL", step_index=1, depth=1)) is False
    assert tracker.observe_step(SimpleNamespace(type="THINKING", source="MODEL", step_index=2, depth=1)) is False
    assert tracker.observe_step(SimpleNamespace(type="TOOL_CALL", source="MODEL", step_index=3, depth=1)) is False
    assert tracker.turn_started is False
    assert tracker.single_call_streak == 0

    from google.antigravity.connections.local.event_processor import LocalConnectionStep

    s0 = LocalConnectionStep.from_dict({"step_index": 0, "depth": 0, "source": "SOURCE_MODEL", "state": "STATE_DONE", "thinking": "plan 1"})
    s1 = LocalConnectionStep.from_dict({"step_index": 1, "depth": 0, "source": "SOURCE_MODEL", "state": "STATE_DONE", "view_file": {"path": "a.py"}})
    s2 = LocalConnectionStep.from_dict({"step_index": 2, "depth": 0, "source": "SOURCE_MODEL", "state": "STATE_DONE", "thinking": "plan 2"})
    s3 = LocalConnectionStep.from_dict({"step_index": 3, "depth": 0, "source": "SOURCE_MODEL", "state": "STATE_DONE", "view_file": {"path": "b.py"}})
    s4 = LocalConnectionStep.from_dict({"step_index": 4, "depth": 0, "source": "SOURCE_MODEL", "state": "STATE_DONE", "thinking": "plan 3"})
    s5 = LocalConnectionStep.from_dict({"step_index": 5, "depth": 0, "source": "SOURCE_MODEL", "state": "STATE_DONE", "view_file": {"path": "c.py"}})
    results = [tracker.observe_step(st) for st in (s0, s1, s2, s3, s4, s5)]
    assert results == [False, False, False, False, False, True]


def test_parallel_batch_tracker_triggers_after_two_single_call_turns_and_respects_cooldown() -> None:
    tracker = ParallelBatchTracker(min_streak=2, cooldown_turns=2)

    # Turn 1: 1 tool call
    assert tracker.observe_step(_make_step("THINKING", step_index=0)) is False
    assert tracker.observe_step(_make_step("TOOL_CALL", step_index=1)) is False
    # Duplicate model step update with step_index=0 must be ignored
    assert tracker.observe_step(_make_step("THINKING", step_index=0)) is False

    # Turn 2: closes Turn 1 (streak=1), issues 1 tool call
    assert tracker.observe_step(_make_step("THINKING", step_index=2)) is False
    assert tracker.single_call_streak == 1
    assert tracker.observe_step(_make_step("TOOL_CALL", step_index=3)) is False

    # Turn 3: closes Turn 2 (streak=2 -> armed), fires on Turn 3's tool call
    assert tracker.observe_step(_make_step("THINKING", step_index=4)) is False
    assert tracker.pending_reminder is True
    assert tracker.observe_step(_make_step("TOOL_CALL", step_index=5)) is True
    assert tracker.reminders_sent == 1
    assert tracker.pending_reminder is False
    assert tracker.turns_since_reminder == 0

    # Turn 4 (closes Turn 3, turns_since_reminder=1, streak=1) -> must NOT fire yet
    assert tracker.observe_step(_make_step("THINKING", step_index=6)) is False
    assert tracker.pending_reminder is False
    assert tracker.observe_step(_make_step("TOOL_CALL", step_index=7)) is False

    # Turn 5 (closes Turn 4, turns_since_reminder=2, streak=2) -> arms again, fires on tool
    assert tracker.observe_step(_make_step("THINKING", step_index=8)) is False
    assert tracker.pending_reminder is True
    assert tracker.observe_step(_make_step("TOOL_CALL", step_index=9)) is True
    assert tracker.reminders_sent == 2


def test_parallel_batch_tracker_resets_on_batched_turn() -> None:
    tracker = ParallelBatchTracker(min_streak=2, cooldown_turns=2)

    # Turn 1: 1 tool call
    assert tracker.observe_step(_make_step("THINKING", step_index=0)) is False
    assert tracker.observe_step(_make_step("TOOL_CALL", step_index=1)) is False

    # Turn 2: 2 parallel tool calls -> resets streak on Turn 3
    assert tracker.observe_step(_make_step("THINKING", step_index=2)) is False
    assert tracker.observe_step(_make_step("TOOL_CALL", step_index=3)) is False
    assert tracker.observe_step(_make_step("TOOL_CALL", step_index=4)) is False

    # Turn 3: closes Turn 2 (2 tools -> streak resets to 0)
    assert tracker.observe_step(_make_step("THINKING", step_index=5)) is False
    assert tracker.single_call_streak == 0
    assert tracker.pending_reminder is False
    assert tracker.observe_step(_make_step("TOOL_CALL", step_index=6)) is False
    assert tracker.reminders_sent == 0


def test_parallel_batch_tracker_does_not_wake_idle_final_response() -> None:
    tracker = ParallelBatchTracker(min_streak=2, cooldown_turns=2)

    # Two consecutive single-tool-call turns
    assert tracker.observe_step(_make_step("THINKING", step_index=0)) is False
    assert tracker.observe_step(_make_step("TOOL_CALL", step_index=1)) is False
    assert tracker.observe_step(_make_step("THINKING", step_index=2)) is False
    assert tracker.observe_step(_make_step("TOOL_CALL", step_index=3)) is False

    # Turn 3 is the final text-only answer to the user
    assert tracker.observe_step(
        _make_step("TEXT_RESPONSE", step_index=4, is_complete_response=True)
    ) is False
    assert tracker.pending_reminder is False
    assert tracker.reminders_sent == 0


@pytest.mark.parametrize(
    ("raw_val", "expected"),
    [
        (None, True),
        ("", True),
        ("1", True),
        ("true", True),
        ("0", False),
        ("false", False),
        ("no", False),
        ("off", False),
    ],
)
def test_parallel_batch_reminder_env_kill_switch(raw_val: str | None, expected: bool) -> None:
    env = {} if raw_val is None else {"CC_AGY_PARALLEL_BATCH_REMINDER": raw_val}
    assert _is_parallel_batch_reminder_enabled(env) is expected


def test_parallel_batch_reminder_hook_sends_trigger_notification(monkeypatch: pytest.MonkeyPatch) -> None:
    sent: list[str] = []

    class _FakePostStepHook:
        pass

    class _FakeConn:
        async def send_trigger_notification(self, content: str) -> None:
            sent.append(content)

    fake_agent = SimpleNamespace(conversation=SimpleNamespace(connection=_FakeConn()))
    import sys
    import types as py_types

    fake_hooks_mod = py_types.ModuleType("google.antigravity.hooks.hooks")
    fake_hooks_mod._PostStepHook = _FakePostStepHook  # type: ignore[attr-defined]
    fake_hooks_pkg = py_types.ModuleType("google.antigravity.hooks")
    fake_hooks_pkg.hooks = fake_hooks_mod  # type: ignore[attr-defined]
    fake_ag = py_types.ModuleType("google.antigravity")
    fake_ag.hooks = fake_hooks_pkg  # type: ignore[attr-defined]
    import google

    monkeypatch.setattr(google, "antigravity", fake_ag, raising=False)
    monkeypatch.setitem(sys.modules, "google.antigravity", fake_ag)
    monkeypatch.setitem(sys.modules, "google.antigravity.hooks", fake_hooks_pkg)
    monkeypatch.setitem(sys.modules, "google.antigravity.hooks.hooks", fake_hooks_mod)

    hooks = _build_parallel_batch_reminder_hooks([fake_agent])
    assert len(hooks) == 1
    hook = hooks[0]
    assert isinstance(hook, _FakePostStepHook)

    async def _drive() -> None:
        for step in (
            _make_step("THINKING", step_index=0),
            _make_step("TOOL_CALL", step_index=1),
            _make_step("THINKING", step_index=2),
            _make_step("TOOL_CALL", step_index=3),
            _make_step("THINKING", step_index=4),
            _make_step("TOOL_CALL", step_index=5),
        ):
            await hook.run(None, step)

    asyncio.run(_drive())
    assert sent == [PARALLEL_BATCHING_REMINDER]


@pytest.mark.parametrize("force_custom", [False, True])
def test_run_worker_wires_parallel_batching_prompt_and_composes_hooks(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    force_custom: bool,
) -> None:
    import sys
    import types as py_types

    captured_cfg: dict[str, Any] = {}

    class _FakePostStepHook:
        pass

    def _pass_through_decorator(fn: Any) -> Any:
        return fn

    fake_types = py_types.ModuleType("google.antigravity.types")
    fake_types.ModelConfig = lambda **kw: kw  # type: ignore[attr-defined]
    fake_types.GeminiAPIEndpoint = lambda **kw: kw  # type: ignore[attr-defined]
    fake_types.VertexEndpoint = lambda **kw: kw  # type: ignore[attr-defined]
    fake_types.ModelType = SimpleNamespace(TEXT="TEXT")  # type: ignore[attr-defined]
    fake_types.ModelTarget = lambda **kw: kw  # type: ignore[attr-defined]
    fake_types.BuiltinTools = SimpleNamespace()  # type: ignore[attr-defined]
    fake_types.CapabilitiesConfig = lambda **kw: kw  # type: ignore[attr-defined]
    fake_types.BudgetConfig = lambda **kw: kw  # type: ignore[attr-defined]
    fake_types.CompactionConfig = lambda **kw: kw  # type: ignore[attr-defined]
    fake_types.ToolOutputTruncationConfig = lambda **kw: kw  # type: ignore[attr-defined]
    fake_types.ThinkingLevel = SimpleNamespace(LOW="LOW", MEDIUM="MEDIUM", HIGH="HIGH")  # type: ignore[attr-defined]
    fake_types.SystemInstructionSection = lambda **kw: kw  # type: ignore[attr-defined]
    fake_types.TemplatedSystemInstructions = lambda **kw: {"kind": "templated", **kw}  # type: ignore[attr-defined]
    fake_types.CustomSystemInstructions = lambda **kw: {"kind": "custom", **kw}  # type: ignore[attr-defined]
    fake_types.HookResult = lambda **kw: kw  # type: ignore[attr-defined]

    fake_policy = py_types.ModuleType("google.antigravity.policy")
    fake_policy.allow_all = lambda: "allow_all"  # type: ignore[attr-defined]

    fake_hooks_mod = py_types.ModuleType("google.antigravity.hooks.hooks")
    fake_hooks_mod._PostStepHook = _FakePostStepHook  # type: ignore[attr-defined]
    fake_hooks_pkg = py_types.ModuleType("google.antigravity.hooks")
    fake_hooks_pkg.hooks = fake_hooks_mod  # type: ignore[attr-defined]
    fake_hooks_pkg.pre_tool_call_decide = _pass_through_decorator  # type: ignore[attr-defined]
    fake_hooks_pkg.post_tool_call = _pass_through_decorator  # type: ignore[attr-defined]

    class _FakeResp:
        async def resolve(self) -> None:
            return None

        async def text(self) -> str:
            return "ok"

    class _FakeAgent:
        def __init__(self, cfg: Any) -> None:
            self.cfg = cfg

        async def __aenter__(self) -> "_FakeAgent":
            return self

        async def __aexit__(self, *args: Any) -> None:
            return None

        async def chat(self, prompt: str) -> _FakeResp:
            del prompt
            return _FakeResp()

    fake_ag = py_types.ModuleType("google.antigravity")
    fake_ag.types = fake_types  # type: ignore[attr-defined]
    fake_ag.policy = fake_policy  # type: ignore[attr-defined]
    fake_ag.hooks = fake_hooks_pkg  # type: ignore[attr-defined]

    def _capture_cfg(**kw: Any) -> dict[str, Any]:
        captured_cfg.clear()
        captured_cfg.update(kw)
        return kw

    fake_ag.LocalAgentConfig = _capture_cfg  # type: ignore[attr-defined]
    fake_ag.Agent = _FakeAgent  # type: ignore[attr-defined]

    import google

    monkeypatch.setattr(google, "antigravity", fake_ag, raising=False)
    monkeypatch.setitem(sys.modules, "google.antigravity", fake_ag)
    monkeypatch.setitem(sys.modules, "google.antigravity.types", fake_types)
    monkeypatch.setitem(sys.modules, "google.antigravity.policy", fake_policy)
    monkeypatch.setitem(sys.modules, "google.antigravity.hooks", fake_hooks_pkg)
    monkeypatch.setitem(sys.modules, "google.antigravity.hooks.hooks", fake_hooks_mod)
    monkeypatch.setenv("CC_AGY_CUSTOM_SYSTEM_PROMPT", "1" if force_custom else "0")
    monkeypatch.delenv("CC_AGY_PARALLEL_BATCH_REMINDER", raising=False)
    monkeypatch.setenv("CC_AGY_ALLOW_EXTERNAL_SDK", "1")

    res = asyncio.run(
        _run_sdk_worker(
            {
                "workspace_dir": str(tmp_path),
                "prompts": ["check repo"],
                "model": "gemini-4-hydrogen",
                "api_key": "fake-key",
                "use_gemini_endpoint": True,
                "_prewalk_stop_on_first_edit": True,
            }
        )
    )
    assert res["text"] == "ok"

    sys_instr = captured_cfg["system_instructions"]
    if force_custom:
        assert sys_instr["kind"] == "custom"
        assert "<parallel_batching>" in sys_instr["text"]
        assert PARALLEL_BATCHING_INSTRUCTION in sys_instr["text"]
    else:
        assert sys_instr["kind"] == "templated"
        titles = [sec["title"] for sec in sys_instr["sections"]]
        assert titles == ["straitjacket_worker_rules", "parallel_batching"]
        assert sys_instr["sections"][1]["content"] == PARALLEL_BATCHING_INSTRUCTION

    # Both prewalk hooks (2) AND the parallel batching reminder hook (1) must be composed.
    hooks = captured_cfg["hooks"]
    assert len(hooks) == 3
    assert any(isinstance(h, _FakePostStepHook) for h in hooks)

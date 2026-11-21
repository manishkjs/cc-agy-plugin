"""Unit tests for mixed-tier escalation, pre-apply QA, thinking precedence, and neon rate card."""

from __future__ import annotations

import json
import subprocess
from pathlib import Path
from typing import Any

import pytest

from server.agy_runner import resolve_thinking_level
from server.jobs import JobManager
from server.regions import normalize_wire_model_name


def _init_git_repo(repo: Path) -> None:
    repo.mkdir(parents=True, exist_ok=True)
    subprocess.run(["git", "init", "-q"], cwd=repo, check=True)
    subprocess.run(["git", "config", "user.email", "test@example.com"], cwd=repo, check=True)
    subprocess.run(["git", "config", "user.name", "Test"], cwd=repo, check=True)
    (repo / "app.py").write_text("x = 1\n", encoding="utf-8")
    subprocess.run(["git", "add", "."], cwd=repo, check=True)
    subprocess.run(["git", "commit", "-q", "-m", "init"], cwd=repo, check=True)


def test_resolve_escalation_target_model_allows_explicit_mixed_tier_models(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    repo = tmp_path / "repo"
    _init_git_repo(repo)
    jm = JobManager(repo, worker_backend=lambda _req: {"text": "ok"})

    # Explicit target works from any lower-tier current model
    monkeypatch.setenv("CC_AGY_ESCALATE_MODEL_ON_FAILURE", "gemini-4-neon-high")
    assert jm._resolve_escalation_target_model("gemini-4-neon-low") == "gemini-4-neon-high"
    assert jm._resolve_escalation_target_model("gemini-4-carbon-low") == "gemini-4-neon-high"
    assert jm._resolve_escalation_target_model("gemini-4-neon-high") is None

    # Never downgrade or self-escalate across case variants
    monkeypatch.setenv("CC_AGY_ESCALATE_MODEL_ON_FAILURE", "gemini-4-carbon-zero")
    assert jm._resolve_escalation_target_model("gemini-4-carbon") is None
    assert jm._resolve_escalation_target_model("gemini-4-carbon-high") is None
    assert jm._resolve_escalation_target_model("gemini-4-neon-high") is None
    assert jm._resolve_escalation_target_model("GEMINI-4-CARBON-ZERO") is None
    assert jm._resolve_escalation_target_model("gemini-3.8-flash") == "gemini-4-carbon-zero"

    # Cross-family non-fast escalation must not drop thinking tier (e.g. carbon-high -> neon-zero)
    monkeypatch.setenv("CC_AGY_ESCALATE_MODEL_ON_FAILURE", "gemini-4-neon-zero")
    assert jm._resolve_escalation_target_model("gemini-4-carbon-high") is None
    assert jm._resolve_escalation_target_model("gemini-3.8-flash") == "gemini-4-neon-zero"

    # Explicit off disables escalation
    monkeypatch.setenv("CC_AGY_ESCALATE_MODEL_ON_FAILURE", "0")
    assert jm._resolve_escalation_target_model("gemini-4-neon-low") is None
    assert jm._resolve_escalation_target_model("gemini-3.8-flash") is None

    # Boolean/implicit default still applies only to fast workhorse models
    monkeypatch.setenv("CC_AGY_ESCALATE_MODEL_ON_FAILURE", "true")
    assert jm._resolve_escalation_target_model("gemini-4-neon-low") is None
    assert jm._resolve_escalation_target_model("gemini-3.8-flash") is not None


def test_autonomous_solo_enables_bounded_lead_session_without_forced_thinking(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    repo = tmp_path / "repo"
    _init_git_repo(repo)
    jm = JobManager(repo, worker_backend=lambda _req: {"text": "ok"})

    monkeypatch.delenv("CC_AGY_AUTO_CONTINUE_DIRTY_WORKTREE", raising=False)
    monkeypatch.delenv("CC_AGY_FORCE_WORKER_THINKING_LEVEL", raising=False)
    monkeypatch.setenv("CC_AGY_AUTONOMOUS_SOLO", "1")
    assert jm._is_bounded_lead_session() is True


def test_turn1_escalation_prompt_uses_actual_prior_model_name(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    repo = tmp_path / "repo"
    _init_git_repo(repo)

    def _fake_worker(req: dict[str, Any]) -> dict[str, Any]:
        wt = Path(req["workspace_dir"])
        (wt / "app.py").write_text("x = 2\n", encoding="utf-8")
        return {"text": "missed edge case", "usage": {}}

    jm = JobManager(repo, worker_backend=_fake_worker)
    monkeypatch.setenv("GEMINI_API_KEY", "test-fake-key")
    monkeypatch.setenv("CC_AGY_AUTONOMOUS_SOLO", "1")
    monkeypatch.setenv("CC_AGY_ESCALATE_MODEL_ON_FAILURE", "gemini-4-neon-high")
    monkeypatch.setenv("CC_AGY_BALANCED_QA_REVIEW", "0")

    captured_followup: list[str] = []

    def _fake_continue(**kwargs: Any) -> dict[str, Any]:
        captured_followup.append(str(kwargs.get("follow_up_prompt") or ""))
        return {"job_id": kwargs["job_id"], "status": "ok", "escalated_from_model": "gemini-4-neon-low"}

    monkeypatch.setattr(jm, "delegate_continue", _fake_continue)
    res = jm.delegate_start(
        prompt="Update app.py so x = 2",
        model="gemini-4-neon-low",
        acceptance=["false"],
        wait=True,
        timeout_seconds=120.0,
    )
    assert res["escalated_from_model"] == "gemini-4-neon-low"
    assert len(captured_followup) == 1
    assert "gemini-4-neon-low" in captured_followup[0]
    assert "gemini-4-neon-high" in captured_followup[0]
    assert "Gemini Flash" not in captured_followup[0]


def test_pre_apply_qa_runs_for_mixed_tier_explicit_escalation_target(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    repo = tmp_path / "repo"
    _init_git_repo(repo)
    jm = JobManager(repo, worker_backend=lambda _req: {"text": "ok"})
    job_id = "job-qa-neon"
    jm.store.diff_path(job_id).parent.mkdir(parents=True, exist_ok=True)
    jm.store.diff_path(job_id).write_text("diff --git a/app.py b/app.py\n+x = 2\n", encoding="utf-8")

    monkeypatch.setenv("CC_AGY_BALANCED_QA_REVIEW", "1")
    monkeypatch.setenv("CC_AGY_ESCALATE_MODEL_ON_FAILURE", "gemini-4-neon-high")
    monkeypatch.setenv("CC_AGY_AUTONOMOUS_SOLO", "1")

    seen_models: list[str] = []

    def _fake_ask_gemini(**kwargs: Any) -> dict[str, Any]:
        seen_models.append(str(kwargs.get("model") or ""))
        return {"text": "VERDICT: PASS\nAll requirements satisfied.", "usage": {}}

    import server.genai_ask as genai_ask_mod

    monkeypatch.setattr(genai_ask_mod, "ask_gemini", _fake_ask_gemini)

    receipt = {
        "job_id": job_id,
        "model": "gemini-4-neon-low",
        "status": "ok",
        "acceptance_passed": True,
        "files_changed": ["app.py"],
        "applied": False,
        "worktree_dir": str(repo),
        "raw_user_prompt": "Update x to 2",
    }
    jm.store.write_receipt(job_id, receipt)
    jm._maybe_run_balanced_pre_apply_qa(
        job_id,
        receipt,
        auto_apply=False,
        in_place=False,
        is_cancelled_now=False,
    )
    assert seen_models == ["gemini-4-neon-high"]


def test_resolve_thinking_level_explicit_suffix_beats_escalation_env(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("CC_AGY_FORCE_WORKER_THINKING_LEVEL", raising=False)
    monkeypatch.delenv("CC_AGY_DELEGATE_THINKING_LEVEL", raising=False)
    monkeypatch.setenv("CC_AGY_ESCALATION_THINKING_LEVEL", "HIGH")

    # Explicit tier suffixes take precedence over CC_AGY_ESCALATION_THINKING_LEVEL (unforced)
    assert resolve_thinking_level(None, model="gemini-4-neon-low", read_only=False) == "LOW"
    assert resolve_thinking_level(None, model="gemini-4-neon-medium", read_only=False) == "MEDIUM"
    assert resolve_thinking_level(None, model="gemini-4-neon-high", read_only=False) == "HIGH"
    assert resolve_thinking_level(None, model="gemini-4-neon-xhigh", read_only=False) == "EXTRA_HIGH"
    assert resolve_thinking_level(None, model="gemini-4-carbon-zero", read_only=False) == "ZERO"

    # When ESC=HIGH is set alongside FORCE=LOW, explicit suffix still beats ESC (and beats FORCE)
    monkeypatch.setenv("CC_AGY_FORCE_WORKER_THINKING_LEVEL", "LOW")
    assert resolve_thinking_level(None, model="gemini-4-neon", read_only=False) == "HIGH"
    assert resolve_thinking_level(None, model="gemini-4-carbon", read_only=False) == "HIGH"
    assert resolve_thinking_level(None, model="gemini-4-carbon-high", read_only=False) == "HIGH"
    assert resolve_thinking_level(None, model="gemini-4-carbon-low", read_only=False) == "LOW"
    assert resolve_thinking_level(None, model="gemini-4-carbon-zero", read_only=False) == "ZERO"

    # When ESC is unset, FORCE=LOW overrides -high (while -zero stays ZERO)
    monkeypatch.delenv("CC_AGY_ESCALATION_THINKING_LEVEL", raising=False)
    assert resolve_thinking_level(None, model="gemini-4-carbon-high", read_only=False) == "LOW"
    assert resolve_thinking_level(None, model="gemini-4-carbon-zero", read_only=False) == "ZERO"


def test_neon_wire_normalization_and_rate_card_entries() -> None:
    for alias in (
        "neon",
        "gemini-4-neon",
        "gemini-4-neon-zero",
        "gemini-4-neon-low",
        "gemini-4-neon-medium",
        "gemini-4-neon-high",
        "gemini-4-neon-xhigh",
    ):
        assert normalize_wire_model_name(alias, custom_gateway=False) == "gemini-4-neon"
        assert normalize_wire_model_name(alias, custom_gateway=True) == alias

    rc_path = Path(__file__).resolve().parent.parent / "server" / "rate_card.json"
    rc = json.loads(rc_path.read_text(encoding="utf-8"))
    for key in (
        "gemini-4-neon",
        "neon",
        "gemini-4-neon-low",
        "gemini-4-neon-medium",
        "gemini-4-neon-high",
        "gemini-4-neon-xhigh",
    ):
        entry = rc["gemini_models"][key]
        assert entry["input"] == 3.00
        assert entry["cached_input"] == 0.15
        assert entry["output"] == 15.00
        assert entry["long_context_input_multiplier"] == 2.0
        assert entry["long_context_output_multiplier"] == 2.0

    for prefix in ("gemini-4-neon", "neon"):
        assert rc["gemini_thinking_levels"]["prefixes"][prefix] == ["LOW", "MEDIUM", "HIGH", "EXTRA_HIGH"]

    from server.gateway import KNOWN_GEMINI_MODELS
    from server.regions import GLOBAL_ONLY_MODELS

    assert "gemini-4-neon" in KNOWN_GEMINI_MODELS
    assert "gemini-4-neon" in GLOBAL_ONLY_MODELS
    assert "gemini-4-neon-high" in GLOBAL_ONLY_MODELS
    assert "neon" in GLOBAL_ONLY_MODELS

    neon_limits = rc["model_limits"]["prefixes"]["neon"]
    assert neon_limits["context_window"] == 1048576
    assert neon_limits["max_output_tokens"] == 65536
    assert neon_limits["input_modalities"] == ["text", "image", "pdf", "audio", "video"]


def test_qa_model_override_decouples_qa_from_escalation_and_passes_solo_gate(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    repo = tmp_path / "repo_qa_override"
    _init_git_repo(repo)
    jm = JobManager(repo, worker_backend=lambda _req: {"text": "ok"})
    job_id = "job-qa-override"
    jm.store.diff_path(job_id).parent.mkdir(parents=True, exist_ok=True)
    jm.store.diff_path(job_id).write_text("diff --git a/test_app.py b/test_app.py\n+assert True\n", encoding="utf-8")

    monkeypatch.setenv("CC_AGY_BALANCED_QA_REVIEW", "1")
    monkeypatch.setenv("CC_AGY_AUTONOMOUS_SOLO", "1")
    monkeypatch.setenv("CC_AGY_QA_MODEL", "gemini-4-neon-medium")
    monkeypatch.setenv("CC_AGY_ESCALATE_MODEL_ON_FAILURE", "gemini-4-neon-high")
    monkeypatch.delenv("CC_AGY_QA_TIMEOUT_MS", raising=False)
    monkeypatch.delenv("CC_AGY_QA_THINKING_LEVEL", raising=False)
    monkeypatch.delenv("CC_AGY_FORCE_WORKER_THINKING_LEVEL", raising=False)

    seen_calls: list[dict[str, Any]] = []

    def _fake_ask_gemini(**kwargs: Any) -> dict[str, Any]:
        seen_calls.append(dict(kwargs))
        return {"text": "VERDICT: PASS\nAll requirements satisfied.", "usage": {}}

    import server.genai_ask as genai_ask_mod

    monkeypatch.setattr(genai_ask_mod, "ask_gemini", _fake_ask_gemini)

    receipt = {
        "job_id": job_id,
        "model": "gemini-4-neon-low",
        "status": "ok",
        "acceptance_passed": True,
        "files_changed": ["app.py", "test_app.py"],
        "applied": False,
        "worktree_dir": str(repo),
        "raw_user_prompt": "Update x to 2",
    }
    jm.store.write_receipt(job_id, receipt)
    jm._maybe_run_balanced_pre_apply_qa(
        job_id,
        receipt,
        auto_apply=False,
        in_place=False,
        is_cancelled_now=False,
    )
    assert len(seen_calls) == 1
    assert seen_calls[0]["model"] == "gemini-4-neon-medium"
    assert seen_calls[0]["thinking_level"] == "MEDIUM"
    assert seen_calls[0]["timeout_ms"] == 90_000
    assert jm._resolve_escalation_target_model("gemini-4-neon-low") == "gemini-4-neon-high"


def test_qa_default_timeout_scales_for_high_and_honors_explicit_override(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    repo = tmp_path / "repo_qa_timeout"
    _init_git_repo(repo)
    jm = JobManager(repo, worker_backend=lambda _req: {"text": "ok"})
    monkeypatch.setenv("CC_AGY_BALANCED_QA_REVIEW", "1")
    monkeypatch.setenv("CC_AGY_AUTONOMOUS_SOLO", "1")
    monkeypatch.setenv("CC_AGY_ESCALATE_MODEL_ON_FAILURE", "gemini-4-neon-high")
    monkeypatch.delenv("CC_AGY_QA_MODEL", raising=False)
    monkeypatch.delenv("CC_AGY_QA_THINKING_LEVEL", raising=False)
    monkeypatch.delenv("CC_AGY_FORCE_WORKER_THINKING_LEVEL", raising=False)

    seen_timeouts: list[int] = []

    def _fake_ask_gemini(**kwargs: Any) -> dict[str, Any]:
        seen_timeouts.append(int(kwargs["timeout_ms"]))
        return {"text": "VERDICT: PASS\nAll requirements satisfied.", "usage": {}}

    import server.genai_ask as genai_ask_mod

    monkeypatch.setattr(genai_ask_mod, "ask_gemini", _fake_ask_gemini)

    for idx, env_override in enumerate((None, "180000")):
        job_id = f"job-qa-timeout-{idx}"
        jm.store.diff_path(job_id).parent.mkdir(parents=True, exist_ok=True)
        jm.store.diff_path(job_id).write_text("diff --git a/app.py b/app.py\n+x = 2\n", encoding="utf-8")
        if env_override is None:
            monkeypatch.delenv("CC_AGY_QA_TIMEOUT_MS", raising=False)
        else:
            monkeypatch.setenv("CC_AGY_QA_TIMEOUT_MS", env_override)
        receipt = {
            "job_id": job_id,
            "model": "gemini-4-neon-low",
            "status": "ok",
            "acceptance_passed": True,
            "files_changed": ["app.py"],
            "applied": False,
            "worktree_dir": str(repo),
            "raw_user_prompt": "Update x to 2",
        }
        jm.store.write_receipt(job_id, receipt)
        jm._maybe_run_balanced_pre_apply_qa(
            job_id,
            receipt,
            auto_apply=False,
            in_place=False,
            is_cancelled_now=False,
        )
    assert seen_timeouts == [240_000, 180_000]


def test_qa_never_retries_timeout_errors_but_retries_transient_5xx(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    repo = tmp_path / "repo_qa_retry"
    _init_git_repo(repo)
    jm = JobManager(repo, worker_backend=lambda _req: {"text": "ok"})
    monkeypatch.setenv("CC_AGY_BALANCED_QA_REVIEW", "1")
    monkeypatch.setenv("CC_AGY_AUTONOMOUS_SOLO", "1")
    monkeypatch.setenv("CC_AGY_ESCALATE_MODEL_ON_FAILURE", "gemini-4-neon-high")
    monkeypatch.delenv("CC_AGY_QA_MODEL", raising=False)

    class ReadTimeout(Exception):
        pass

    import server.genai_ask as genai_ask_mod

    for idx, (exc_factory, expected_attempts) in enumerate(
        (
            (lambda: TimeoutError("upstream read timed out"), 1),
            (lambda: ReadTimeout("client read timed out"), 1),
            (lambda: ConnectionError("502 Bad Gateway: connection reset by peer"), 2),
        )
    ):
        attempts = 0

        def _failing_ask(**_kwargs: Any) -> dict[str, Any]:
            nonlocal attempts
            attempts += 1
            raise exc_factory()

        monkeypatch.setattr(genai_ask_mod, "ask_gemini", _failing_ask)
        job_id = f"job-qa-retry-{idx}"
        jm.store.diff_path(job_id).parent.mkdir(parents=True, exist_ok=True)
        jm.store.diff_path(job_id).write_text("diff --git a/app.py b/app.py\n+x = 2\n", encoding="utf-8")
        receipt = {
            "job_id": job_id,
            "model": "gemini-4-neon-low",
            "status": "ok",
            "acceptance_passed": True,
            "files_changed": ["app.py"],
            "applied": False,
            "worktree_dir": str(repo),
            "raw_user_prompt": "Update x to 2",
        }
        jm.store.write_receipt(job_id, receipt)
        jm._maybe_run_balanced_pre_apply_qa(
            job_id,
            receipt,
            auto_apply=False,
            in_place=False,
            is_cancelled_now=False,
        )
        assert attempts == expected_attempts


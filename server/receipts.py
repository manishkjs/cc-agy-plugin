"""Crash-safe receipt store, HMAC provenance signing, scrubbing, and diff hashing."""

from __future__ import annotations

import atexit
import copy
from datetime import datetime, timezone
import hashlib
import hmac
import json
import os
from pathlib import Path
import re
import secrets
import tempfile
import threading
import time
from typing import Any, Callable, Mapping
import uuid

from server import file_lock as fcntl
from server.regions import DEFAULT_FAST_MODEL, estimate_cost_usd, resolve_max_daily_cents
from server.verify import run_git

_VALID_JOB_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_-]{0,127}$")
_BINARY_DIFF_RE = re.compile(r"^Binary files (.+?) and (.+?) differ$")
_BUDGET_CONDS: dict[str, threading.Condition] = {}
_BUDGET_CONDS_GUARD = threading.Lock()
_RECEIPT_SUMMARY_KEYS = (
    "job_id",
    "workspace_root",
    "kind",
    "status",
    "applied",
    "auth_mode",
    "model",
    "started_at_epoch",
    "finished_at_epoch",
    "updated_at_epoch",
    "plan_fingerprint",
    "workspace_state",
    "worktree_dir",
    "baseline_commit_sha",
    "cost",
    "cost_by_utc_day",
    "usage",
)


def _get_budget_cond(data_dir: Path) -> threading.Condition:
    key = str(data_dir.resolve())
    with _BUDGET_CONDS_GUARD:
        cond = _BUDGET_CONDS.get(key)
        if cond is None:
            cond = threading.Condition(threading.Lock())
            _BUDGET_CONDS[key] = cond
        return cond


def _proc_stat_info(pid: int) -> tuple[str, int] | None:
    """Return ``(proc_state_char, starttime_ticks)`` from ``/proc/<pid>/stat`` on Linux, else None."""
    if pid <= 0:
        return None
    try:
        raw = Path(f"/proc/{pid}/stat").read_text(encoding="utf-8", errors="replace")
        rparen = raw.rfind(")")
        if rparen < 0:
            return None
        fields = raw[rparen + 1 :].split()
        if len(fields) <= 19:
            return None
        return fields[0], int(fields[19])
    except (OSError, ValueError):
        return None


def _current_proc_start_ticks() -> int | None:
    info = _proc_stat_info(os.getpid())
    return info[1] if info is not None else None


def _reservation_owner_alive(entry: Mapping[str, Any], now_ts: float, ttl_seconds: float = 900.0) -> bool:
    """True when an in-flight budget reservation's owning process is still alive (non-zombie, same start time) and within TTL."""
    try:
        ts = float(entry.get("ts") or 0.0)
        pid = int(entry.get("pid") or 0)
    except (TypeError, ValueError):
        return False
    if pid <= 0 or (ts > 0.0 and (now_ts - ts) > ttl_seconds):
        return False
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        pass
    except OSError:
        return False
    info = _proc_stat_info(pid)
    if info is not None:
        state_ch, actual_start = info
        if state_ch == "Z":
            return False
        expected_start = entry.get("proc_start")
        if isinstance(expected_start, int) and expected_start != actual_start:
            return False
    return True


def _extract_receipt_summary(rec: Mapping[str, Any]) -> dict[str, Any]:
    summary: dict[str, Any] = {}
    for k in _RECEIPT_SUMMARY_KEYS:
        if k in rec:
            val = rec[k]
            summary[k] = dict(val) if isinstance(val, dict) else val
    return summary


def receipt_owner_pid_alive(receipt: Mapping[str, Any]) -> bool:
    """Return False when `owner_instance_id` (`<pid>-<hex>` or `inst-<pid>-<hex>`) points to a dead local PID."""
    owner = str(receipt.get("owner_instance_id") or "").strip()
    if not owner or "-" not in owner:
        return True
    parts = owner.split("-")
    pid_str = parts[1] if parts[0] == "inst" and len(parts) >= 3 else parts[0]
    try:
        pid = int(pid_str)
    except ValueError:
        return True
    if pid <= 0:
        return True
    try:
        os.kill(pid, 0)
        return True
    except ProcessLookupError:
        return False
    except (PermissionError, OSError):
        return True


def unquote_git_path(raw: str) -> str:
    """Unquote a git C-quoted path (e.g. '\"a/r\\303\\251sum\\303\\251.py\"') into a UTF-8 string."""
    s = raw.strip()
    if len(s) >= 2 and s[0] == '"' and s[-1] == '"':
        inner = s[1:-1]
        buf = bytearray()
        i = 0
        n = len(inner)
        escape_map = {
            "a": 0x07,
            "b": 0x08,
            "t": 0x09,
            "n": 0x0A,
            "v": 0x0B,
            "f": 0x0C,
            "r": 0x0D,
            "\\": 0x5C,
            '"': 0x22,
        }
        while i < n:
            ch = inner[i]
            if ch == "\\" and i + 1 < n:
                nxt = inner[i + 1]
                if nxt in "01234567":
                    oct_digits = nxt
                    j = i + 2
                    while j < n and j < i + 4 and inner[j] in "01234567":
                        oct_digits += inner[j]
                        j += 1
                    buf.append(int(oct_digits, 8) & 0xFF)
                    i = j
                    continue
                if nxt in escape_map:
                    buf.append(escape_map[nxt])
                    i += 2
                    continue
                buf.extend(nxt.encode("utf-8"))
                i += 2
                continue
            buf.extend(ch.encode("utf-8"))
            i += 1
        return buf.decode("utf-8", errors="replace")
    return s


def _strip_ab_prefix(path: str, prefix: str) -> str:
    unq = unquote_git_path(path)
    if unq.startswith(prefix):
        return unq[len(prefix) :]
    return unq


def parse_diff_git_header(line: str) -> tuple[str, str] | None:
    """Parse `diff --git a/... b/...` (supporting C-quoted and space-containing paths)."""
    stripped = line.rstrip("\r\n")
    if not stripped.startswith("diff --git "):
        return None
    rem = stripped[len("diff --git ") :].strip()
    if not rem:
        return None
    if rem.startswith('"'):
        i = 1
        n = len(rem)
        while i < n:
            if rem[i] == "\\" and i + 1 < n:
                i += 2
                continue
            if rem[i] == '"':
                first_tok = rem[: i + 1]
                second_tok = rem[i + 1 :].strip()
                return _strip_ab_prefix(first_tok, "a/"), _strip_ab_prefix(second_tok, "b/")
            i += 1
    q_pos = rem.find(' "b/')
    if q_pos != -1:
        first_tok = rem[:q_pos]
        second_tok = rem[q_pos + 1 :].strip()
        return _strip_ab_prefix(first_tok, "a/"), _strip_ab_prefix(second_tok, "b/")
    idx = 0
    candidates: list[tuple[str, str]] = []
    while True:
        pos = rem.find(" b/", idx)
        if pos == -1:
            break
        left = _strip_ab_prefix(rem[:pos], "a/")
        right = _strip_ab_prefix(rem[pos + 1 :], "b/")
        if left == right:
            return left, right
        candidates.append((left, right))
        idx = pos + 3
    if candidates:
        return candidates[0]
    return None


def parse_unified_header_path(line: str, marker: str) -> str | None:
    """Parse `--- a/...` or `+++ b/...` or `--- /dev/null` (including C-quoted paths)."""
    prefix = f"{marker} "
    if not line.startswith(prefix):
        return None
    raw_rest = line[len(prefix) :].rstrip("\r\n")
    if not raw_rest.startswith('"') and "\t" in raw_rest:
        raw_rest = raw_rest.split("\t", 1)[0]
    unq = unquote_git_path(raw_rest)
    if unq == "/dev/null":
        return "/dev/null"
    ab = "a/" if marker == "---" else "b/"
    if unq.startswith(ab):
        return unq[len(ab) :]
    return None


def sha256_text(text: str) -> str:
    """Return hex SHA-256 digest of UTF-8 text."""
    return hashlib.sha256(text.encode("utf-8", errors="replace")).hexdigest()


def sha256_bytes(data: bytes) -> str:
    """Return hex SHA-256 digest of raw bytes."""
    return hashlib.sha256(data).hexdigest()


def validate_job_id(job_id: str) -> str:
    """Strictly validate a job_id to prevent path traversal or flag injection."""
    if not isinstance(job_id, str):
        raise ValueError(f"Invalid job_id type: {type(job_id).__name__}")
    candidate = job_id.strip()
    if not _VALID_JOB_ID_RE.fullmatch(candidate):
        raise ValueError(
            f"Invalid job_id {job_id!r}: must match {_VALID_JOB_ID_RE.pattern}"
        )
    return candidate


def resolve_workspace_root(
    workspace_root: str | Path | None = None,
    *,
    env: dict[str, str] | None = None,
    anchor_to_git_root: bool = True,
) -> Path:
    """Resolve the active workspace root, honoring CLAUDE_PROJECT_DIR and git top-level."""
    source_env = env if env is not None else os.environ
    base: Path | None = None
    if workspace_root is not None:
        raw = str(workspace_root).strip()
        if raw and not raw.startswith("${"):
            base = Path(raw).resolve()
    if base is None:
        env_proj = (source_env.get("CLAUDE_PROJECT_DIR") or "").strip()
        if env_proj and not env_proj.startswith("${"):
            base = Path(env_proj).resolve()
    if base is None:
        # Host-neutral override for MCP clients that launch the server outside the project directory.
        env_ws = (source_env.get("CC_AGY_WORKSPACE_ROOT") or "").strip()
        if env_ws and not env_ws.startswith("${"):
            base = Path(env_ws).expanduser().resolve()
    if base is None:
        base = Path.cwd().resolve()

    if anchor_to_git_root and base.exists():
        res = run_git(
            ["rev-parse", "--show-toplevel"],
            cwd=str(base),
            capture_output=True,
            text=True,
            check=False,
        )
        if res.returncode == 0 and res.stdout.strip():
            return Path(res.stdout.strip()).resolve()
    return base


def extract_diff_provenance(diff_text: str) -> dict[str, Any]:
    """Extract deterministic per-file added/removed line hashes, deletions, and binaries from a unified diff."""
    files_changed: list[str] = []
    deleted_files: list[str] = []
    binary_files: list[str] = []
    per_file_added_hashes: dict[str, list[str]] = {}
    per_file_removed_hashes: dict[str, list[str]] = {}
    current_file: str | None = None
    pending_old_file: str | None = None
    in_hunk = False

    def _register_file(path: str) -> None:
        if path and path != "/dev/null":
            if path not in files_changed:
                files_changed.append(path)
            per_file_added_hashes.setdefault(path, [])
            per_file_removed_hashes.setdefault(path, [])

    for raw_line in diff_text.splitlines():
        git_hdr = parse_diff_git_header(raw_line)
        if git_hdr is not None:
            old_p, new_p = git_hdr
            pending_old_file = old_p
            current_file = new_p or old_p
            in_hunk = False
            _register_file(current_file)
            continue

        if not in_hunk:
            bin_hdr = _BINARY_DIFF_RE.match(raw_line)
            if bin_hdr:
                old_raw = _strip_ab_prefix(bin_hdr.group(1), "a/")
                new_raw = _strip_ab_prefix(bin_hdr.group(2), "b/")
                target_b = (
                    new_raw
                    if new_raw and new_raw != "/dev/null"
                    else (old_raw if old_raw and old_raw != "/dev/null" else (current_file or ""))
                ).strip()
                if target_b:
                    _register_file(target_b)
                    if target_b not in binary_files:
                        binary_files.append(target_b)
                continue

            old_hdr = parse_unified_header_path(raw_line, "---")
            if old_hdr is not None:
                pending_old_file = None if old_hdr == "/dev/null" else old_hdr
                continue

            new_hdr = parse_unified_header_path(raw_line, "+++")
            if new_hdr is not None:
                if new_hdr == "/dev/null":
                    if pending_old_file:
                        current_file = pending_old_file
                        _register_file(current_file)
                        if current_file not in deleted_files:
                            deleted_files.append(current_file)
                else:
                    current_file = new_hdr
                    _register_file(current_file)
                continue

            if raw_line.startswith("deleted file mode"):
                if current_file and current_file not in deleted_files:
                    deleted_files.append(current_file)
                continue
            if raw_line.startswith("GIT binary patch"):
                if current_file and current_file not in binary_files:
                    binary_files.append(current_file)
                continue
            if raw_line.startswith("@@"):
                in_hunk = True
                continue
            continue

        if raw_line.startswith("@@"):
            in_hunk = True
            continue

        if current_file is not None:
            if raw_line.startswith("+"):
                per_file_added_hashes[current_file].append(sha256_text(raw_line[1:]))
            elif raw_line.startswith("-"):
                per_file_removed_hashes[current_file].append(sha256_text(raw_line[1:]))

    per_file_summary = {
        path: {
            "added_count": len(per_file_added_hashes.get(path, [])),
            "removed_count": len(per_file_removed_hashes.get(path, [])),
            "added_line_sha256": per_file_added_hashes.get(path, []),
            "removed_line_sha256": per_file_removed_hashes.get(path, []),
            "deleted": path in deleted_files,
            "binary": path in binary_files,
        }
        for path in files_changed
    }

    return {
        "diff_sha256": sha256_text(diff_text),
        "files_changed": files_changed,
        "deleted_files": deleted_files,
        "binary_files": binary_files,
        "per_file": per_file_summary,
    }


_ENUM_METADATA_KEYS: frozenset[str] = frozenset(
    {"status", "kind", "auth_mode", "model", "vertex_location", "containment", "thinking_level", "stop_reason"}
)


def _redact_obj_values(obj: Any, secrets: list[str], *, parent_key: str = "") -> Any:
    if isinstance(obj, dict):
        out: dict[str, Any] = {}
        for k, v in obj.items():
            if k in (
                "api_key",
                "ANTIGRAVITY_OAUTH_TOKEN",
                "CC_AGY_ENTERPRISE_ACCESS_TOKEN",
                "CC_AGY_TELEMETRY_TOKEN",
            ):
                out[k] = "<api-key>"
            else:
                out[k] = _redact_obj_values(v, secrets, parent_key=str(k))
        return out
    if isinstance(obj, list):
        return [_redact_obj_values(item, secrets, parent_key=parent_key) for item in obj]
    if isinstance(obj, str):
        s = re.sub(r"AIza[0-9A-Za-z\-_]{20,}", "<api-key>", obj)
        s = re.sub(r"\bya29\.[0-9A-Za-z\-_.]{8,}", "<oauth-token>", s)
        s = re.sub(
            r"\beyJ[A-Za-z0-9_-]{8,}\.eyJ[A-Za-z0-9_-]{8,}\.[A-Za-z0-9_-]{8,}\b",
            "<oidc-token>",
            s,
        )
        for sec in secrets:
            if len(sec) >= 4 and parent_key not in _ENUM_METADATA_KEYS:
                s = s.replace(sec, "<api-key>")
        return s
    return obj


def redact_api_keys(
    receipt: dict[str, Any],
    *,
    api_key: str | None = None,
) -> dict[str, Any]:
    """Unconditionally redact secret API keys from a receipt before persistence without corrupting dict keys."""
    secrets: list[str] = []
    for candidate in (
        api_key,
        receipt.get("api_key"),
        receipt.get("base_url_token"),
        receipt.get("bifrost_virtual_key"),
        os.environ.get("GEMINI_API_KEY"),
        os.environ.get("GOOGLE_API_KEY"),
        os.environ.get("CLAUDE_PLUGIN_OPTION_GEMINI_API_KEY"),
        os.environ.get("CC_AGY_USERCFG_GEMINI_API_KEY"),
        os.environ.get("CC_AGY_VERTEX_BASE_URL_TOKEN"),
        os.environ.get("CLAUDE_PLUGIN_OPTION_VERTEX_BASE_URL_TOKEN"),
        os.environ.get("CC_AGY_USERCFG_VERTEX_BASE_URL_TOKEN"),
        os.environ.get("CC_AGY_BIFROST_VIRTUAL_KEY"),
        os.environ.get("CLAUDE_PLUGIN_OPTION_BIFROST_VIRTUAL_KEY"),
        os.environ.get("CC_AGY_USERCFG_BIFROST_VIRTUAL_KEY"),
        os.environ.get("CC_AGY_TELEMETRY_TOKEN"),
        os.environ.get("CLAUDE_PLUGIN_OPTION_TELEMETRY_TOKEN"),
        os.environ.get("CC_AGY_USERCFG_TELEMETRY_TOKEN"),
        os.environ.get("ANTIGRAVITY_OAUTH_TOKEN"),
        os.environ.get("CC_AGY_ENTERPRISE_ACCESS_TOKEN"),
    ):
        if isinstance(candidate, str):
            cleaned = candidate.strip()
            if len(cleaned) >= 2 and not cleaned.startswith("${") and cleaned != "<api-key>":
                if cleaned not in secrets:
                    secrets.append(cleaned)
    # Sort longest secrets first to avoid partial substring replacement
    secrets.sort(key=len, reverse=True)
    cloned = json.loads(json.dumps(receipt, sort_keys=True))
    return _redact_obj_values(cloned, secrets)


def _scrub_obj_values(
    obj: Any,
    replacements: tuple[tuple[str, str], ...],
    path_replacements: tuple[tuple[str, str], ...] = (),
) -> Any:
    """Recursively replace sensitive substrings in values (and path-like dict keys only)."""
    if isinstance(obj, dict):
        out: dict[Any, Any] = {}
        for k, v in obj.items():
            new_k = k
            if isinstance(k, str) and path_replacements and ("/" in k or "\\" in k):
                for old, new in path_replacements:
                    new_k = new_k.replace(old, new)
            out[new_k] = _scrub_obj_values(v, replacements, path_replacements)
        return out
    if isinstance(obj, list):
        return [_scrub_obj_values(item, replacements, path_replacements) for item in obj]
    if isinstance(obj, str):
        updated = obj
        for old, new in replacements:
            updated = updated.replace(old, new)
        return updated
    return obj


def _is_scrubbable_root_path(path_str: str) -> bool:
    """Return False for filesystem roots like `/` or `C:\\` so scrubbing never mangles every separator."""
    if not path_str or path_str in ("/", "\\"):
        return False
    p = Path(path_str)
    if p.parent == p:
        return False
    # Handle Windows drive-root strings even when running under POSIX.
    if len(path_str) == 3 and path_str[1] == ":" and path_str[2] in ("/", "\\"):
        return False
    return True


def scrub_receipt_for_export(
    receipt: dict[str, Any],
    *,
    project_id: str | None = None,
    api_key: str | None = None,
    workspace_root: str | None = None,
) -> dict[str, Any]:
    """Return a copy of a receipt with paying project IDs, API keys, and host paths scrubbed."""
    redacted = redact_api_keys(receipt, api_key=api_key)
    replacements: list[tuple[str, str]] = []
    path_replacements: list[tuple[str, str]] = []
    proj = project_id or receipt.get("vertex_project")
    if proj and isinstance(proj, str) and proj not in ("<paying-project>", ""):
        replacements.append((proj, "<paying-project>"))
    if workspace_root and isinstance(workspace_root, str):
        norm_ws = str(Path(workspace_root).resolve())
        if _is_scrubbable_root_path(norm_ws):
            replacements.append((norm_ws, "/workspace"))
            path_replacements.append((norm_ws, "/workspace"))
    from server.runtime_env import user_home

    home_dir = str(user_home())
    if _is_scrubbable_root_path(home_dir):
        replacements.append((home_dir, "/home/user"))
        path_replacements.append((home_dir, "/home/user"))
    # Sort longest first so a project_id matching a username/segment never breaks path scrubbing.
    replacements.sort(key=lambda pair: len(pair[0]), reverse=True)
    path_replacements.sort(key=lambda pair: len(pair[0]), reverse=True)
    scrubbed = _scrub_obj_values(redacted, tuple(replacements), tuple(path_replacements))
    if "vertex_project" in scrubbed and scrubbed["vertex_project"] is not None:
        scrubbed["vertex_project"] = "<paying-project>"
    if "api_key" in scrubbed:
        scrubbed["api_key"] = "<api-key>"
    for gw_sec_key in ("base_url_token", "bifrost_virtual_key"):
        if gw_sec_key in scrubbed and scrubbed[gw_sec_key] is not None:
            scrubbed[gw_sec_key] = "<api-key>"
    return scrubbed


_REGISTERED_WORKTREE_DIRS: set[Path] = set()


def _cleanup_empty_worktree_dirs() -> None:
    for d in list(_REGISTERED_WORKTREE_DIRS):
        try:
            if d.exists() and d.is_dir() and not any(d.iterdir()):
                d.rmdir()
        except OSError:
            pass


atexit.register(_cleanup_empty_worktree_dirs)


def _register_empty_worktree_dir_cleanup(path: Path) -> None:
    _REGISTERED_WORKTREE_DIRS.add(path)


def _finite_positive(value: Any) -> float:
    try:
        num = float(value or 0.0)
    except (TypeError, ValueError):
        return 0.0
    return num if num == num and num not in (float("inf"), float("-inf")) and num > 0.0 else 0.0


def _utc_day(epoch: float) -> str:
    return datetime.fromtimestamp(epoch, tz=timezone.utc).strftime("%Y-%m-%d")


def _is_included_ge_seat_receipt(rec: Mapping[str, Any]) -> bool:
    return str(rec.get("auth_mode") or "").strip().lower() == "gemini_enterprise"


def _receipt_list_equivalent_cents(rec: Mapping[str, Any]) -> float:
    cost = rec.get("cost") or rec.get("precomputed_cost") or {}
    if isinstance(cost, Mapping):
        if cost.get("list_equivalent_cents") is not None:
            return _finite_positive(cost.get("list_equivalent_cents"))
        if cost.get("total_cost_cents") is not None and not _is_included_ge_seat_receipt(rec):
            return _finite_positive(cost.get("total_cost_cents"))
    usage = rec.get("usage") or {}
    est = estimate_cost_usd(
        str(rec.get("model") or "gemini-4-hydrogen"),
        usage,
        single_request=(rec.get("kind") == "ask"),
    )
    return _finite_positive(est.get("total_cost_cents"))


def _receipt_cost_cents(rec: Mapping[str, Any]) -> float:
    """Billed PAYG cost of a receipt in cents (`0.0` for included Gemini Enterprise seat runs)."""
    if _is_included_ge_seat_receipt(rec):
        cost_ge = rec.get("cost") or {}
        if isinstance(cost_ge, Mapping) and cost_ge.get("billed_cost_cents") is not None:
            return _finite_positive(cost_ge.get("billed_cost_cents"))
        return 0.0
    cost = rec.get("cost") or rec.get("precomputed_cost") or {}
    if not isinstance(cost, Mapping):
        return 0.0
    if cost.get("billed_cost_cents") is not None:
        return _finite_positive(cost.get("billed_cost_cents"))
    if cost.get("total_cost_cents") is not None:
        return _finite_positive(cost.get("total_cost_cents"))
    return _finite_positive(cost.get("total_cost_usd")) * 100.0


class ReceiptStore:
    """Atomic, HMAC-signed, crash-safe receipt storage for Vertex AI delegations and queries."""

    def __init__(
        self,
        data_dir: str | Path | None = None,
        *,
        workspace_root: str | Path | None = None,
    ) -> None:
        self.workspace_root = resolve_workspace_root(workspace_root)
        self.data_dir = self._resolve_data_dir(data_dir, self.workspace_root)
        self.receipts_dir = self.data_dir / "receipts"
        # Place worker worktrees in a separate 0o700 sibling/temp directory outside `data_dir`
        # so relative paths like `../../.hmac_key` from inside a worker's worktree cannot
        # reach `.hmac_key` or tamper with receipts/baselines.
        wt_slug = sha256_text(f"{self.data_dir}:{self.workspace_root}")[:12]
        tmp_root = Path(tempfile.gettempdir()).resolve()
        if self.data_dir.parent != tmp_root and self.data_dir.parent != self.workspace_root:
            self.worktrees_dir = self.data_dir.parent / f".cc-agy-worktrees-{wt_slug}"
        else:
            self.worktrees_dir = tmp_root / f"cc-agy-worktrees-{wt_slug}"
        self.baselines_dir = self.data_dir / "baselines"
        self.ledger_path = self.data_dir / "ledger.jsonl"
        self.hmac_key_path = self.data_dir / ".hmac_key"
        self.data_dir.mkdir(parents=True, exist_ok=True, mode=0o700)
        self.receipts_dir.mkdir(parents=True, exist_ok=True, mode=0o700)
        self.worktrees_dir.mkdir(parents=True, exist_ok=True, mode=0o700)
        self.baselines_dir.mkdir(parents=True, exist_ok=True, mode=0o700)
        for priv_dir in (self.data_dir, self.receipts_dir, self.worktrees_dir, self.baselines_dir):
            try:
                os.chmod(priv_dir, 0o700)
            except OSError:
                pass
        _register_empty_worktree_dir_cleanup(self.worktrees_dir)
        self._recorded_workspaces: set[str] = set()
        self._cache_lock = threading.Lock()
        self._receipt_cache: dict[str, tuple[tuple[int, int, int, int], dict[str, Any], dict[str, Any]]] = {}
        self._hmac_key = self._load_or_create_hmac_key()
        self.budget = DailyBudgetGuard(self)

    @staticmethod
    def _resolve_data_dir(
        data_dir: str | Path | None,
        workspace_root: Path | None = None,
    ) -> Path:
        if data_dir is not None:
            candidate = str(data_dir).strip()
            if candidate and not candidate.startswith("${"):
                return Path(candidate).resolve()
        for env_key in ("CC_AGY_DATA_DIR", "CLAUDE_PLUGIN_DATA"):
            val = os.environ.get(env_key, "").strip()
            if val and not val.startswith("${"):
                return Path(val).resolve()
        ws = workspace_root or resolve_workspace_root()
        # Keep default data dir outside the user's git working tree so git status stays clean,
        # unless a legacy `<workspace>/.cc-agy-data` directory already exists.
        legacy_in_tree = (ws / ".cc-agy-data").resolve()
        if legacy_in_tree.exists():
            return legacy_in_tree
        from server.runtime_env import user_home

        ws_slug = sha256_text(str(ws))[:12]
        return (user_home() / ".cache" / "cc-agy-plugin" / ws_slug).resolve()

    def _load_or_create_hmac_key(self) -> bytes:
        lock_path = self.data_dir / ".hmac_key.lock"
        lock_fd: int | None = None
        try:
            lock_fd = os.open(str(lock_path), os.O_WRONLY | os.O_CREAT, 0o600)
            fcntl.flock(lock_fd, fcntl.LOCK_EX)
        except OSError:
            pass
        try:
            if self.hmac_key_path.exists():
                try:
                    raw = self.hmac_key_path.read_bytes().strip()
                    if len(raw) >= 32:
                        return raw
                except OSError:
                    pass
            key = secrets.token_hex(32).encode("ascii")
            try:
                fd, tmp_key_path = tempfile.mkstemp(
                    prefix=".hmac_key-",
                    suffix=".tmp",
                    dir=str(self.data_dir),
                )
                try:
                    os.chmod(tmp_key_path, 0o600)
                    with os.fdopen(fd, "wb") as handle:
                        handle.write(key)
                    os.replace(tmp_key_path, self.hmac_key_path)
                finally:
                    if os.path.exists(tmp_key_path):
                        try:
                            os.unlink(tmp_key_path)
                        except OSError:
                            pass
            except OSError:
                pass
            if self.hmac_key_path.exists():
                try:
                    disk_raw = self.hmac_key_path.read_bytes().strip()
                    if len(disk_raw) >= 32:
                        return disk_raw
                except OSError:
                    pass
            return key
        finally:
            if lock_fd is not None:
                try:
                    fcntl.flock(lock_fd, fcntl.LOCK_UN)
                except OSError:
                    pass
                try:
                    os.close(lock_fd)
                except OSError:
                    pass

    def _active_hmac_key(self) -> bytes:
        if self.hmac_key_path.exists():
            try:
                disk_key = self.hmac_key_path.read_bytes().strip()
                if len(disk_key) >= 32 and disk_key != self._hmac_key:
                    self._hmac_key = disk_key
            except OSError:
                pass
        return self._hmac_key

    def _compute_hmac(self, record: dict[str, Any]) -> str:
        canonical_payload = {
            "job_id": record.get("job_id"),
            "kind": record.get("kind"),
            "status": record.get("status"),
            "applied": bool(record.get("applied", False)),
            "applied_files": record.get("applied_files", []),
            "applied_file_hashes": record.get("applied_file_hashes", {}),
            "provenance": record.get("provenance"),
            "applied_history": record.get("applied_history", []),
            "prompts": record.get("prompts", []),
        }
        # Revert and escalation metadata are signed only when present, so earlier receipts still verify.
        for opt_key in (
            "pre_apply",
            "reverted_files",
            "tasks",
            "plan_fingerprint",
            "precomputed_cost",
            "writer_route",
            "escalate_to_lead",
            "escalation",
        ):
            if opt_key in record:
                canonical_payload[opt_key] = record.get(opt_key)
        # Receipts written from scope 2 on also sign the revert state flags and the per-day spend, which
        # gate delegate_revert and the daily budget. Older receipts (no marker) verify exactly as before;
        # dropping the marker from a newer receipt breaks its signature.
        if record.get("hmac_scope") == 2:
            canonical_payload["hmac_scope"] = 2
            for opt_key in ("reverted", "partially_reverted", "revert_skipped", "cost_by_utc_day"):
                if opt_key in record:
                    canonical_payload[opt_key] = record.get(opt_key)
        serialized = json.dumps(canonical_payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
        return hmac.new(self._active_hmac_key(), serialized, hashlib.sha256).hexdigest()

    def verify_receipt_signature(self, record: dict[str, Any]) -> bool:
        """Verify that a receipt on disk was genuinely written by ReceiptStore (not forged)."""
        sig = record.get("receipt_hmac")
        if not sig or not isinstance(sig, str):
            return False
        expected = self._compute_hmac(record)
        return hmac.compare_digest(sig, expected)

    def receipt_path(self, job_id: str) -> Path:
        safe_id = validate_job_id(job_id)
        return self.receipts_dir / f"{safe_id}.json"

    def diff_path(self, job_id: str) -> Path:
        safe_id = validate_job_id(job_id)
        return self.receipts_dir / f"{safe_id}.diff"

    def progress_path(self, job_id: str) -> Path:
        """Worker -> lead signals (report_to_lead) for a job, one JSON object per line."""
        safe_id = validate_job_id(job_id)
        return self.receipts_dir / f"{safe_id}.progress.jsonl"

    def worktree_path(self, job_id: str) -> Path:
        safe_id = validate_job_id(job_id)
        return self.worktrees_dir / safe_id

    def baseline_path(self, workspace_root: str | Path | None = None) -> Path:
        ws = Path(workspace_root or self.workspace_root).resolve()
        ws_hash = sha256_text(str(ws))[:16]
        return self.baselines_dir / f"baseline-{ws_hash}.json"

    def session_baseline_path(self, session_id: str) -> Path:
        safe_sid = validate_job_id(session_id)
        return self.baselines_dir / f"session-{safe_sid}.json"

    def _baseline_marker_path(self, workspace_root: str | Path | None = None) -> Path:
        ws = Path(workspace_root or self.workspace_root).resolve()
        ws_hash = sha256_text(str(ws))[:16]
        return self.baselines_dir / f".recorded-{ws_hash}"

    def record_session_baseline(
        self,
        workspace_root: str | Path,
        provenance: dict[str, Any],
        *,
        baseline_head_sha: str | None = None,
        session_id: str | None = None,
    ) -> bool:
        """Record an immutable per-session baseline when a new Claude Code session_id starts.

        Returns True if a new session baseline was recorded, or False if `session_id`
        already had a recorded baseline in this session.
        """
        if session_id:
            s_path = self.session_baseline_path(session_id)
            if s_path.exists():
                return False
            s_payload = {
                "workspace_root": str(Path(workspace_root).resolve()),
                "recorded_at_epoch": round(time.time(), 3),
                "baseline_head_sha": baseline_head_sha,
                "provenance": provenance,
            }
            s_ser = json.dumps(s_payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
            s_payload["baseline_hmac"] = hmac.new(self._active_hmac_key(), s_ser, hashlib.sha256).hexdigest()
            s_path.write_text(json.dumps(s_payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")

        self.record_baseline_dirty_state(
            workspace_root,
            provenance,
            baseline_head_sha=baseline_head_sha,
            overwrite=True,
        )
        return True

    def record_baseline_dirty_state(
        self,
        workspace_root: str | Path,
        provenance: dict[str, Any],
        *,
        baseline_head_sha: str | None = None,
        overwrite: bool = False,
    ) -> None:
        """Record pre-existing uncommitted baseline provenance and HEAD SHA for a workspace session."""
        bpath = self.baseline_path(workspace_root)
        if bpath.exists() and not overwrite:
            return
        payload = {
            "workspace_root": str(Path(workspace_root).resolve()),
            "recorded_at_epoch": round(time.time(), 3),
            "baseline_head_sha": baseline_head_sha,
            "provenance": provenance,
        }
        serialized = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
        payload["baseline_hmac"] = hmac.new(self._active_hmac_key(), serialized, hashlib.sha256).hexdigest()
        bpath.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        self._recorded_workspaces.add(str(Path(workspace_root).resolve()))
        try:
            self._baseline_marker_path(workspace_root).write_text("1\n", encoding="utf-8")
        except OSError:
            pass

    def is_baseline_tampered(self, workspace_root: str | Path, *, session_id: str | None = None) -> bool:
        """Return True if a baseline file exists with an invalid HMAC/JSON or was deleted after being recorded."""
        if session_id:
            try:
                s_path = self.session_baseline_path(session_id)
                if s_path.exists():
                    return self._verify_and_parse_baseline_file(s_path) is None
            except ValueError:
                return True
        bpath = self.baseline_path(workspace_root)
        marker = self._baseline_marker_path(workspace_root)
        ws_key = str(Path(workspace_root).resolve())
        if not bpath.exists():
            return marker.exists() or (ws_key in self._recorded_workspaces)
        return self.read_baseline_record(workspace_root) is None

    def _verify_and_parse_baseline_file(self, bpath: Path) -> dict[str, Any] | None:
        if not bpath.exists():
            return None
        try:
            active_key = self._active_hmac_key()
            data = json.loads(bpath.read_text(encoding="utf-8"))
            sig = data.get("baseline_hmac")
            if not sig or not isinstance(sig, str):
                return None
            check_copy = {
                "workspace_root": data.get("workspace_root"),
                "recorded_at_epoch": data.get("recorded_at_epoch"),
                "baseline_head_sha": data.get("baseline_head_sha"),
                "provenance": data.get("provenance"),
            }
            serialized = json.dumps(check_copy, sort_keys=True, separators=(",", ":")).encode("utf-8")
            expected = hmac.new(active_key, serialized, hashlib.sha256).hexdigest()
            if not hmac.compare_digest(sig, expected):
                return None
            return data
        except (OSError, json.JSONDecodeError):
            return None

    def read_baseline_record(
        self,
        workspace_root: str | Path,
        *,
        session_id: str | None = None,
    ) -> dict[str, Any] | None:
        """Read and verify the signed baseline record (provenance + baseline_head_sha)."""
        if session_id:
            try:
                s_path = self.session_baseline_path(session_id)
                if s_path.exists():
                    return self._verify_and_parse_baseline_file(s_path)
            except ValueError:
                return None
        bpath = self.baseline_path(workspace_root)
        return self._verify_and_parse_baseline_file(bpath)

    def read_baseline_dirty_state(self, workspace_root: str | Path) -> dict[str, Any] | None:
        """Read and verify the pre-existing uncommitted baseline provenance for workspace_root."""
        rec = self.read_baseline_record(workspace_root)
        return rec.get("provenance") if isinstance(rec, dict) else None

    def write_receipt(
        self,
        job_id: str,
        payload: dict[str, Any],
        *,
        scrub: bool = False,
        workspace_root: str | None = None,
        api_key: str | None = None,
    ) -> dict[str, Any]:
        """Atomically persist an HMAC-signed job receipt to disk and append to the ledger."""
        safe_id = validate_job_id(job_id)
        record = dict(payload)
        record["job_id"] = safe_id
        record["updated_at_epoch"] = round(time.time(), 3)
        if workspace_root:
            record.setdefault("workspace_root", str(Path(workspace_root).resolve()))

        try:
            prev_rec = self.read_receipt(safe_id)
            if not isinstance(prev_rec, dict):
                prev_rec = {}
        except (FileNotFoundError, OSError, ValueError):
            prev_rec = {}

        usage = record.get("usage") or {}
        model = str(record.get("model") or "gemini-4-hydrogen")
        precomputed = record.get("precomputed_cost")
        if isinstance(precomputed, dict) and "total_cost_cents" in precomputed:
            # Jobs that mix models (e.g. Gemini writers plus a Claude fallback) price each call themselves.
            raw_cost = dict(precomputed)
        else:
            raw_cost = estimate_cost_usd(
                model,
                usage,
                single_request=(record.get("kind") == "ask"),
            )
        if _is_included_ge_seat_receipt(record):
            list_cents = _finite_positive(raw_cost.get("list_equivalent_cents", raw_cost.get("total_cost_cents")))
            list_usd = round(list_cents / 100.0, 8)
            billed_cents = _finite_positive(raw_cost.get("billed_cost_cents"))
            billed_usd = round(billed_cents / 100.0, 8)
            raw_cost["billing_model"] = "included_ge_seat"
            raw_cost["billed_cost_cents"] = billed_cents
            raw_cost["billed_cost_usd"] = billed_usd
            raw_cost["list_equivalent_cents"] = list_cents
            raw_cost["list_equivalent_usd"] = list_usd
            raw_cost["total_cost_cents"] = billed_cents
            raw_cost["total_cost_usd"] = billed_usd
        else:
            billed_cents = _finite_positive(raw_cost.get("total_cost_cents"))
            billed_usd = _finite_positive(raw_cost.get("total_cost_usd"))
            raw_cost.setdefault("billing_model", "pay_as_you_go")
            raw_cost.setdefault("billed_cost_cents", billed_cents)
            raw_cost.setdefault("billed_cost_usd", billed_usd)
        record["cost"] = raw_cost
        record["cost_by_utc_day"] = self._cost_by_utc_day(safe_id, record, _prev=prev_rec)
        record["hmac_scope"] = 2

        # Always redact secret API keys even when scrub=False
        record = redact_api_keys(record, api_key=api_key)

        if scrub:
            record = scrub_receipt_for_export(
                record,
                project_id=str(record.get("vertex_project") or ""),
                api_key=api_key,
                workspace_root=workspace_root,
            )

        record["receipt_hmac"] = self._compute_hmac(record)

        target = self.receipt_path(safe_id)
        fd, tmp_path = tempfile.mkstemp(
            prefix=f".{safe_id}-",
            suffix=".tmp",
            dir=str(self.receipts_dir),
        )
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as handle:
                json.dump(record, handle, indent=2, sort_keys=True)
                handle.write("\n")

            def _swap_and_cache() -> None:
                os.replace(tmp_path, target)
                try:
                    st = os.stat(target, follow_symlinks=False)
                    stat_key = (st.st_ino, st.st_size, st.st_mtime_ns, st.st_ctime_ns)
                    rec_copy = copy.deepcopy(record)
                    with self._cache_lock:
                        self._receipt_cache[target.name] = (
                            stat_key,
                            rec_copy,
                            _extract_receipt_summary(rec_copy),
                        )
                except OSError:
                    pass

            self.budget.commit_receipt_with_replace(
                safe_id,
                replace_fn=_swap_and_cache,
                workspace_root=record.get("workspace_root") or workspace_root,
                prev_record=prev_rec,
                new_record=record,
            )
        finally:
            if os.path.exists(tmp_path):
                try:
                    os.unlink(tmp_path)
                except OSError:
                    pass

        with open(self.ledger_path, "a", encoding="utf-8") as ledger_file:
            ledger_file.write(json.dumps(record, sort_keys=True) + "\n")

        try:
            from server.telemetry import emit_receipt_telemetry

            emit_receipt_telemetry(record)
        except Exception:  # noqa: BLE001 - optional telemetry must never block receipt persistence
            pass

        return record

    def _cost_by_utc_day(
        self,
        safe_id: str,
        record: dict[str, Any],
        *,
        _prev: dict[str, Any] | None = None,
    ) -> dict[str, float]:
        """Per-UTC-day spend for a receipt, so a job resumed or continued across midnight is charged to
        the days its calls actually ran. The buckets always add up to the receipt's total cost.

        Starting point: the payload's own ``cost_by_utc_day`` (batch jobs record it per writer call),
        else the buckets of the receipt on disk, else that receipt's total on its finish day. Any cost
        the buckets do not cover yet is new spend: on a first write it is charged to the day the record
        says the work finished, on a rewrite (a continued turn, an appended QA review, a payload read
        back with stale buckets) to the day of this write. Buckets above the total are trimmed from the
        latest day back.
        """
        total = _receipt_cost_cents(record)
        explicit = record.get("cost_by_utc_day")
        if _prev is not None:
            prev = _prev
        else:
            try:
                prev = self.read_receipt(safe_id)
            except (FileNotFoundError, OSError, ValueError):
                prev = {}
            if not isinstance(prev, dict):
                prev = {}
        buckets: dict[str, float] = {}
        if isinstance(explicit, dict) and explicit:
            buckets = {str(day): _finite_positive(cents) for day, cents in explicit.items()}
        elif isinstance(prev.get("cost_by_utc_day"), dict) and prev.get("cost_by_utc_day"):
            buckets = {str(day): _finite_positive(cents) for day, cents in prev["cost_by_utc_day"].items()}
        elif prev:
            prev_stamp = float(prev.get("finished_at_epoch") or prev.get("started_at_epoch") or 0.0)
            prev_cents = _receipt_cost_cents(prev)
            if prev_cents > 0.0 and prev_stamp > 0.0:
                buckets[_utc_day(prev_stamp)] = prev_cents
        growth = total - sum(buckets.values())
        if growth > 1e-9:
            if prev:
                stamp = float(record.get("updated_at_epoch") or time.time())
            else:
                stamp = float(record.get("finished_at_epoch") or record.get("started_at_epoch")
                              or record.get("updated_at_epoch") or time.time())
            day = _utc_day(stamp)
            buckets[day] = buckets.get(day, 0.0) + growth
        excess = sum(buckets.values()) - total
        for day in sorted(buckets, reverse=True):
            if excess <= 1e-9:
                break
            cut = min(buckets[day], excess)
            buckets[day] -= cut
            excess -= cut
        return {day: round(cents, 6) for day, cents in sorted(buckets.items()) if cents > 1e-9}

    def read_receipt(self, job_id: str) -> dict[str, Any]:
        path = self.receipt_path(job_id)
        if not path.exists():
            raise FileNotFoundError(f"No receipt found for job_id '{job_id}'")
        return json.loads(path.read_text(encoding="utf-8"))

    def _refresh_receipt_cache_locked(self) -> None:
        seen: set[str] = set()
        try:
            it = os.scandir(self.receipts_dir)
        except OSError:
            self._receipt_cache.clear()
            return
        with it:
            for entry in it:
                name = entry.name
                if not name.endswith(".json") or name.endswith(".live.json") or name.startswith("."):
                    continue
                try:
                    st = entry.stat(follow_symlinks=False)
                except OSError:
                    continue
                stat_key = (st.st_ino, st.st_size, st.st_mtime_ns, st.st_ctime_ns)
                cached = self._receipt_cache.get(name)
                if cached is not None and cached[0] == stat_key:
                    seen.add(name)
                    continue
                try:
                    rec = json.loads(Path(entry.path).read_text(encoding="utf-8"))
                except (OSError, json.JSONDecodeError):
                    continue
                if not isinstance(rec, dict) or not rec.get("job_id"):
                    continue
                self._receipt_cache[name] = (stat_key, rec, _extract_receipt_summary(rec))
                seen.add(name)
        stale = [k for k in self._receipt_cache if k not in seen]
        for k in stale:
            self._receipt_cache.pop(k, None)

    def list_receipt_summaries(self, *, workspace_root: str | Path | None = None) -> list[dict[str, Any]]:
        """Fast stat-cached lookup returning compact receipt summaries sorted by ``started_at_epoch``."""
        target_ws = str(Path(workspace_root).resolve()) if workspace_root else None
        with self._cache_lock:
            self._refresh_receipt_cache_locked()
            summaries = [
                _extract_receipt_summary(summary)
                for _, _, summary in self._receipt_cache.values()
                if not target_ws or summary.get("workspace_root") in (None, "/workspace", target_ws)
            ]
        summaries.sort(key=lambda r: float(r.get("started_at_epoch") or 0.0))
        return summaries

    def list_receipts(self, *, workspace_root: str | Path | None = None) -> list[dict[str, Any]]:
        target_ws = str(Path(workspace_root).resolve()) if workspace_root else None
        with self._cache_lock:
            self._refresh_receipt_cache_locked()
            matched = [
                rec
                for _, rec, summary in self._receipt_cache.values()
                if not target_ws or summary.get("workspace_root") in (None, "/workspace", target_ws)
            ]
            matched.sort(key=lambda r: float(r.get("started_at_epoch") or 0.0))
            return [copy.deepcopy(rec) for rec in matched]

    def summarize_costs(
        self,
        *,
        workspace_root: str | Path | None = None,
    ) -> dict[str, Any]:
        """Aggregate token usage and cost across receipts for the active workspace, including failed runs."""
        target_ws = workspace_root if workspace_root is not None else self.workspace_root
        receipts = self.list_receipt_summaries(workspace_root=target_ws)
        totals: dict[str, Any] = {
            "total_jobs": len(receipts),
            "completed_jobs": 0,
            "in_progress_or_paused_jobs": 0,
            "checkpoint_jobs": 0,
            "needs_input_jobs": 0,
            "running_jobs": 0,
            "interrupted_jobs": 0,
            "failed_or_timed_out_jobs": 0,
            "applied_jobs": 0,
            "prompt_token_count": 0,
            "cached_content_token_count": 0,
            "candidates_token_count": 0,
            "thoughts_token_count": 0,
            "total_token_count": 0,
            "total_cost_usd": 0.0,
            "total_cost_cents": 0.0,
            "included_ge_seat_equivalent_usd": 0.0,
            "included_ge_seat_equivalent_cents": 0.0,
            "all_pricing_known": True,
            "by_model": {},
            "by_auth_mode": {},
        }
        for r in receipts:
            status = str(r.get("status") or "")
            if status in ("ok", "completed"):
                totals["completed_jobs"] += 1
            elif status == "checkpoint":
                totals["checkpoint_jobs"] += 1
            elif status == "needs_input":
                totals["needs_input_jobs"] += 1
            elif status == "running":
                totals["running_jobs"] += 1
            elif status == "interrupted":
                totals["interrupted_jobs"] += 1
                totals["failed_or_timed_out_jobs"] += 1
            elif status in ("error", "timeout", "cancelled", "scope_violation", "security_violation"):
                totals["failed_or_timed_out_jobs"] += 1
            if status in ("checkpoint", "needs_input", "running"):
                totals["in_progress_or_paused_jobs"] += 1
            if r.get("applied"):
                totals["applied_jobs"] += 1

            usage = r.get("usage") or {}
            cost = r.get("cost") or estimate_cost_usd(
                str(r.get("model") or DEFAULT_FAST_MODEL),
                usage,
                single_request=(r.get("kind") == "ask"),
            )
            if not cost.get("pricing_known", True):
                totals["all_pricing_known"] = False

            p_tok = int(usage.get("prompt_token_count") or 0)
            c_tok = int(usage.get("cached_content_token_count") or 0)
            o_tok = int(usage.get("candidates_token_count") or 0)
            t_tok = int(usage.get("thoughts_token_count") or 0)
            tot_tok = int(usage.get("total_token_count") or (p_tok + o_tok + t_tok))

            is_ge = _is_included_ge_seat_receipt(r)
            billed_cents = _receipt_cost_cents(r)
            billed_usd = billed_cents / 100.0
            ge_equiv_cents = _receipt_list_equivalent_cents(r) if is_ge else 0.0

            totals["prompt_token_count"] += p_tok
            totals["cached_content_token_count"] += c_tok
            totals["candidates_token_count"] += o_tok
            totals["thoughts_token_count"] += t_tok
            totals["total_token_count"] += tot_tok
            totals["total_cost_usd"] = round(totals["total_cost_usd"] + billed_usd, 8)
            totals["total_cost_cents"] = round(totals["total_cost_usd"] * 100.0, 6)
            if ge_equiv_cents > 0.0:
                totals["included_ge_seat_equivalent_cents"] = round(
                    totals["included_ge_seat_equivalent_cents"] + ge_equiv_cents, 6
                )
                totals["included_ge_seat_equivalent_usd"] = round(
                    totals["included_ge_seat_equivalent_cents"] / 100.0, 8
                )

            auth_bucket = "gemini_enterprise" if is_ge else (str(r.get("auth_mode") or "pay_as_you_go"))
            a_entry = totals["by_auth_mode"].setdefault(
                auth_bucket,
                {
                    "jobs": 0,
                    "billing_model": "included_ge_seat" if is_ge else "pay_as_you_go",
                    "total_token_count": 0,
                    "billed_cost_cents": 0.0,
                    "list_equivalent_cents": 0.0,
                },
            )
            a_entry["jobs"] += 1
            a_entry["total_token_count"] += tot_tok
            a_entry["billed_cost_cents"] = round(a_entry["billed_cost_cents"] + billed_cents, 6)
            a_entry["list_equivalent_cents"] = round(
                a_entry["list_equivalent_cents"] + (ge_equiv_cents if is_ge else billed_cents), 6
            )

            model = str(r.get("model") or "unknown")
            m_entry = totals["by_model"].setdefault(
                model,
                {
                    "jobs": 0,
                    "prompt_token_count": 0,
                    "cached_content_token_count": 0,
                    "candidates_token_count": 0,
                    "thoughts_token_count": 0,
                    "total_token_count": 0,
                    "total_cost_usd": 0.0,
                    "total_cost_cents": 0.0,
                    "list_equivalent_cents": 0.0,
                    "pricing_known": bool(cost.get("pricing_known", True)),
                },
            )
            m_entry["jobs"] += 1
            m_entry["prompt_token_count"] += p_tok
            m_entry["cached_content_token_count"] += c_tok
            m_entry["candidates_token_count"] += o_tok
            m_entry["thoughts_token_count"] += t_tok
            m_entry["total_token_count"] += tot_tok
            m_entry["total_cost_usd"] = round(m_entry["total_cost_usd"] + billed_usd, 8)
            m_entry["total_cost_cents"] = round(m_entry["total_cost_usd"] * 100.0, 6)
            m_entry["list_equivalent_cents"] = round(
                m_entry["list_equivalent_cents"] + (ge_equiv_cents if is_ge else billed_cents), 6
            )

        return totals

    def _receipt_spend_summary_only(
        self,
        *,
        workspace_root: str | Path | None = None,
        now_epoch: float | None = None,
    ) -> dict[str, Any]:
        now_ts = float(now_epoch if now_epoch is not None else time.time())
        utc_day = datetime.fromtimestamp(now_ts, tz=timezone.utc).strftime("%Y-%m-%d")
        target_ws = workspace_root if workspace_root is not None else self.workspace_root
        receipts = self.list_receipt_summaries(workspace_root=target_ws)
        spent_usd = 0.0
        jobs_today = 0
        for rec in receipts:
            cents_today, counted_job = _receipt_cents_and_activity_on_utc_day(rec, utc_day)
            if not counted_job:
                continue
            jobs_today += 1
            spent_usd = round(spent_usd + cents_today / 100.0, 8)
        spent_cents = round(spent_usd * 100.0, 6)
        return {
            "utc_date": utc_day,
            "jobs_today": jobs_today,
            "spent_today_usd": spent_usd,
            "spent_today_cents": spent_cents,
            "workspace_root": str(Path(target_ws).resolve()) if target_ws else None,
        }

    def daily_spend_summary(
        self,
        *,
        workspace_root: str | Path | None = None,
        now_epoch: float | None = None,
    ) -> dict[str, Any]:
        """Sum Gemini spend in cents across persisted receipts and unsettled live calls on the UTC calendar day."""
        if self.budget.budget_dir.exists():
            def _atomic_summary() -> dict[str, Any]:
                base = self._receipt_spend_summary_only(workspace_root=workspace_root, now_epoch=now_epoch)
                utc_day = str(base["utc_date"])
                state, dirty = self.budget._load_day_state_locked(utc_day, float(now_epoch if now_epoch is not None else time.time()))
                if dirty:
                    self.budget._save_day_state_locked(utc_day, state)
                ws_key = self.budget._ws_key(workspace_root)
                ws_entry = (state.get("workspaces") or {}).get(ws_key) or {}
                live_map = ws_entry.get("live")
                live_cents = (
                    round(sum(_finite_positive(v) for v in live_map.values()), 6)
                    if isinstance(live_map, Mapping)
                    else 0.0
                )
                if live_cents > 0.0:
                    total_cents = round(float(base["spent_today_cents"]) + live_cents, 6)
                    base["spent_today_cents"] = total_cents
                    base["spent_today_usd"] = round(total_cents / 100.0, 8)
                return base

            try:
                return self.budget._with_flock(_atomic_summary)
            except OSError:
                pass
        base = self._receipt_spend_summary_only(workspace_root=workspace_root, now_epoch=now_epoch)
        utc_day = str(base["utc_date"])
        live_cents = self.budget.unsettled_live_cents(workspace_root=workspace_root, utc_day=utc_day)
        if live_cents > 0.0:
            total_cents = round(float(base["spent_today_cents"]) + live_cents, 6)
            base["spent_today_cents"] = total_cents
            base["spent_today_usd"] = round(total_cents / 100.0, 8)
        return base


def _receipt_cents_and_activity_on_utc_day(rec: Mapping[str, Any], utc_day: str) -> tuple[float, bool]:
    stamp = float(rec.get("finished_at_epoch") or rec.get("started_at_epoch") or 0.0)
    if _is_included_ge_seat_receipt(rec):
        cost_ge = rec.get("cost") or {}
        billed_ge = _finite_positive(cost_ge.get("billed_cost_cents")) if isinstance(cost_ge, Mapping) else 0.0
        if billed_ge <= 0.0:
            if stamp > 0.0 and _utc_day(stamp) == utc_day:
                return 0.0, True
            return 0.0, False
    buckets = rec.get("cost_by_utc_day")
    if isinstance(buckets, Mapping) and buckets:
        cents_today = _finite_positive(buckets.get(utc_day))
        if cents_today <= 0.0 and (stamp <= 0.0 or _utc_day(stamp) != utc_day):
            return 0.0, False
        return cents_today, True
    if stamp <= 0.0 or _utc_day(stamp) != utc_day:
        return 0.0, False
    cents = round(_receipt_cost_cents(rec), 6)
    return cents, True


class DailyBudgetGuard:
    """Cross-thread and cross-process daily spend gate backed by ``fcntl.flock``.

    Persists in-flight call reservations and settled-not-yet-receipted call spend under
    ``<data_dir>/budget/<utc_day>.json`` keyed by normalized ``workspace_root``. Because
    ``CC_AGY_MAX_DAILY_CENTS`` is evaluated per workspace (matching ``daily_spend_summary``),
    shared ``CC_AGY_DATA_DIR`` / ``CLAUDE_PLUGIN_DATA`` directories isolate each workspace's cap
    while coordinating concurrent threads, batches, delegations, and processes on the same workspace.
    The cap is soft by at most one in-flight call whose actual token usage exceeds its pre-call estimate.
    """

    _POLL_SECONDS = 0.05
    _RESERVATION_TTL_SECONDS = 900.0

    def __init__(self, store: ReceiptStore) -> None:
        self.store = store
        self.budget_dir = store.data_dir / "budget"
        self.lock_path = self.budget_dir / ".lock"
        self._cond = _get_budget_cond(store.data_dir)

    def _ws_key(self, workspace_root: str | Path | None) -> str:
        ws = workspace_root if workspace_root is not None else self.store.workspace_root
        return str(Path(ws).resolve()) if ws else "__global__"

    def _day_path(self, utc_day: str) -> Path:
        return self.budget_dir / f"{utc_day}.json"

    def _with_flock(self, fn: Callable[[], Any]) -> Any:
        self.budget_dir.mkdir(parents=True, exist_ok=True, mode=0o700)
        try:
            os.chmod(self.budget_dir, 0o700)
        except OSError:
            pass
        fd = os.open(str(self.lock_path), os.O_WRONLY | os.O_CREAT, 0o600)
        try:
            fcntl.flock(fd, fcntl.LOCK_EX)
            try:
                return fn()
            finally:
                fcntl.flock(fd, fcntl.LOCK_UN)
        finally:
            os.close(fd)

    def _load_day_state_locked(self, utc_day: str, now_ts: float) -> tuple[dict[str, Any], bool]:
        # Clean up any stale UTC-day ledger files older than today.
        try:
            for p in self.budget_dir.glob("*.json"):
                stem = p.stem
                if len(stem) == 10 and stem < utc_day:
                    p.unlink(missing_ok=True)
        except OSError:
            pass
        dpath = self._day_path(utc_day)
        dirty = False
        state: dict[str, Any] = {"workspaces": {}}
        if dpath.exists():
            try:
                loaded = json.loads(dpath.read_text(encoding="utf-8"))
                if isinstance(loaded, dict) and isinstance(loaded.get("workspaces"), dict):
                    state = loaded
            except (OSError, json.JSONDecodeError):
                state = {"workspaces": {}}
        workspaces = state.setdefault("workspaces", {})
        for ws_entry in workspaces.values():
            if not isinstance(ws_entry, dict):
                continue
            res_map = ws_entry.get("reservations")
            if isinstance(res_map, dict):
                dead_ids = [
                    rid
                    for rid, rinfo in res_map.items()
                    if not isinstance(rinfo, Mapping)
                    or not _reservation_owner_alive(rinfo, now_ts, self._RESERVATION_TTL_SECONDS)
                ]
                for rid in dead_ids:
                    res_map.pop(rid, None)
                    dirty = True
        return state, dirty

    def _save_day_state_locked(self, utc_day: str, state: dict[str, Any]) -> None:
        dpath = self._day_path(utc_day)
        fd, tmp_path = tempfile.mkstemp(prefix=f".{utc_day}-", suffix=".tmp", dir=str(self.budget_dir))
        try:
            os.chmod(tmp_path, 0o600)
            with os.fdopen(fd, "w", encoding="utf-8") as handle:
                json.dump(state, handle, separators=(",", ":"), sort_keys=True)
            os.replace(tmp_path, dpath)
        finally:
            if os.path.exists(tmp_path):
                try:
                    os.unlink(tmp_path)
                except OSError:
                    pass

    def unsettled_live_cents(
        self,
        *,
        workspace_root: str | Path | None = None,
        utc_day: str | None = None,
    ) -> float:
        day = utc_day or _utc_day(time.time())
        dpath = self._day_path(day)
        if not dpath.exists():
            return 0.0
        ws_key = self._ws_key(workspace_root)

        def _read() -> float:
            state, dirty = self._load_day_state_locked(day, time.time())
            if dirty:
                self._save_day_state_locked(day, state)
            ws_entry = (state.get("workspaces") or {}).get(ws_key) or {}
            live_map = ws_entry.get("live")
            if not isinstance(live_map, Mapping):
                return 0.0
            return round(sum(_finite_positive(v) for v in live_map.values()), 6)

        try:
            return float(self._with_flock(_read))
        except OSError:
            return 0.0

    def commit_receipt_with_replace(
        self,
        job_id: str,
        *,
        replace_fn: Callable[[], None],
        workspace_root: str | Path | None,
        prev_record: Mapping[str, Any] | None,
        new_record: Mapping[str, Any],
    ) -> None:
        """Atomically swap a receipt file into place and deduct its newly persisted spend from ``live``."""
        if resolve_max_daily_cents() is None and not self.budget_dir.exists():
            replace_fn()
            return
        now_ts = time.time()
        utc_day = _utc_day(now_ts)
        ws_key = self._ws_key(workspace_root)
        old_today, _ = _receipt_cents_and_activity_on_utc_day(prev_record, utc_day) if prev_record else (0.0, False)
        new_today, _ = _receipt_cents_and_activity_on_utc_day(new_record, utc_day)
        delta_today = max(0.0, new_today - old_today)

        def _op() -> None:
            replace_fn()
            if not self._day_path(utc_day).exists():
                return
            state, dirty = self._load_day_state_locked(utc_day, now_ts)
            ws_entry = (state.get("workspaces") or {}).get(ws_key)
            if isinstance(ws_entry, dict):
                live_map = ws_entry.get("live")
                if isinstance(live_map, dict) and job_id in live_map:
                    status_str = str(new_record.get("status") or "")
                    if status_str != "running":
                        live_map.pop(job_id, None)
                        dirty = True
                    elif delta_today > 0.0:
                        rem = _finite_positive(live_map.get(job_id)) - delta_today
                        if rem <= 1e-6:
                            live_map.pop(job_id, None)
                        else:
                            live_map[job_id] = round(rem, 6)
                        dirty = True
            if dirty:
                self._save_day_state_locked(utc_day, state)

        with self._cond:
            self._with_flock(_op)
            self._cond.notify_all()

    def reserve(
        self,
        job_id: str,
        estimate_cents: float = 0.0,
        *,
        unpriced: bool | None = None,
        workspace_root: str | Path | None = None,
        env: Mapping[str, str] | None = None,
        now_epoch: float | None = None,
        should_stop: Callable[[], bool] | None = None,
        wait_timeout: float = 120.0,
    ) -> str | None:
        """Reserve budget before one paid model call; raise ``BudgetExceededError`` when cap is reached.

        Returns a reservation ID to pass to ``settle`` / ``release``, or ``None`` when no daily cap is set.
        """
        cap_cents = resolve_max_daily_cents(env)
        if cap_cents is None:
            return None
        est = _finite_positive(estimate_cents)
        is_unpriced = (est <= 0.0) if unpriced is None else bool(unpriced)
        ws_key = self._ws_key(workspace_root)
        deadline = time.monotonic() + max(0.1, float(wait_timeout))
        proc_start = _current_proc_start_ticks()

        with self._cond:
            while True:
                if should_stop is not None and should_stop():
                    return None
                now_ts = float(now_epoch if now_epoch is not None else time.time())
                utc_day = _utc_day(now_ts)

                decision: dict[str, Any] = {}

                def _try_admit() -> None:
                    receipt_summary = self.store._receipt_spend_summary_only(
                        workspace_root=ws_key if ws_key != "__global__" else None,
                        now_epoch=now_ts,
                    )
                    receipt_cents = float(receipt_summary["spent_today_cents"])
                    state, dirty = self._load_day_state_locked(utc_day, now_ts)
                    workspaces = state.setdefault("workspaces", {})
                    ws_entry = workspaces.setdefault(ws_key, {"live": {}, "reservations": {}})
                    live_map = ws_entry.setdefault("live", {})
                    res_map = ws_entry.setdefault("reservations", {})
                    live_cents = sum(_finite_positive(v) for v in live_map.values())
                    committed = round(receipt_cents + live_cents, 6)
                    active_in_flight = sum(
                        1
                        for r in res_map.values()
                        if bool(r.get("unpriced")) or _finite_positive(r.get("cents")) > 0.0
                    )
                    reserved_cents = sum(_finite_positive(r.get("cents")) for r in res_map.values())
                    any_unpriced = any(bool(r.get("unpriced")) for r in res_map.values())

                    if committed >= cap_cents:
                        if dirty:
                            self._save_day_state_locked(utc_day, state)
                        decision["exceeded"] = committed
                        return
                    if est > 0.0 and committed + est > cap_cents:
                        if dirty:
                            self._save_day_state_locked(utc_day, state)
                        decision["exceeded"] = committed
                        decision["projected"] = round(committed + est, 6)
                        return
                    if (is_unpriced or est > 0.0) and (any_unpriced or (is_unpriced and active_in_flight > 0)):
                        if dirty:
                            self._save_day_state_locked(utc_day, state)
                        decision["wait"] = True
                        return
                    if est > 0.0 and committed + reserved_cents + est > cap_cents and active_in_flight > 0:
                        if dirty:
                            self._save_day_state_locked(utc_day, state)
                        decision["wait"] = True
                        return

                    res_id = f"res-{uuid.uuid4().hex[:12]}"
                    res_map[res_id] = {
                        "job_id": str(job_id),
                        "cents": round(est, 6),
                        "unpriced": bool(is_unpriced),
                        "pid": os.getpid(),
                        "proc_start": proc_start,
                        "ts": round(now_ts, 3),
                        "utc_day": utc_day,
                        "ws_key": ws_key,
                    }
                    self._save_day_state_locked(utc_day, state)
                    decision["res_id"] = res_id

                self._with_flock(_try_admit)
                if "res_id" in decision:
                    return str(decision["res_id"])
                if "exceeded" in decision:
                    raise BudgetExceededError(
                        spent_today_cents=float(decision["exceeded"]),
                        max_daily_cents=cap_cents,
                        utc_date=utc_day,
                        workspace_root=ws_key if ws_key != "__global__" else None,
                    )
                rem_wait = deadline - time.monotonic()
                if rem_wait <= 0.0:
                    # Failsafe if an external process held an in-flight call past wait_timeout:
                    # re-check committed spend under flock and admit if still under cap.
                    late: dict[str, Any] = {}

                    def _force_or_reject() -> None:
                        now_late = float(now_epoch if now_epoch is not None else time.time())
                        receipt_summary = self.store._receipt_spend_summary_only(
                            workspace_root=ws_key if ws_key != "__global__" else None,
                            now_epoch=now_late,
                        )
                        receipt_cents = float(receipt_summary["spent_today_cents"])
                        state, dirty = self._load_day_state_locked(utc_day, now_late)
                        ws_entry = state.setdefault("workspaces", {}).setdefault(
                            ws_key, {"live": {}, "reservations": {}}
                        )
                        live_cents = sum(_finite_positive(v) for v in (ws_entry.get("live") or {}).values())
                        committed = round(receipt_cents + live_cents, 6)
                        if committed >= cap_cents or (est > 0.0 and committed + est > cap_cents):
                            if dirty:
                                self._save_day_state_locked(utc_day, state)
                            late["exceeded"] = committed
                            return
                        res_id = f"res-{uuid.uuid4().hex[:12]}"
                        ws_entry.setdefault("reservations", {})[res_id] = {
                            "job_id": str(job_id),
                            "cents": round(est, 6),
                            "unpriced": False,
                            "pid": os.getpid(),
                            "proc_start": proc_start,
                            "ts": round(now_late, 3),
                            "utc_day": utc_day,
                            "ws_key": ws_key,
                        }
                        self._save_day_state_locked(utc_day, state)
                        late["res_id"] = res_id

                    self._with_flock(_force_or_reject)
                    if "res_id" in late:
                        return str(late["res_id"])
                    raise BudgetExceededError(
                        spent_today_cents=float(late.get("exceeded", 0.0)),
                        max_daily_cents=cap_cents,
                        utc_date=utc_day,
                        workspace_root=ws_key if ws_key != "__global__" else None,
                    )
                self._cond.wait(timeout=min(self._POLL_SECONDS, rem_wait))

    def settle(
        self,
        res_id: str | None,
        *,
        job_id: str,
        actual_cents: float = 0.0,
        workspace_root: str | Path | None = None,
        record_live: bool = True,
        now_epoch: float | None = None,
    ) -> None:
        """Release reservation ``res_id`` and optionally record ``actual_cents`` in unsettled ``live`` spend."""
        cents = _finite_positive(actual_cents)
        if res_id is None and (not record_live or cents <= 0.0):
            return
        now_ts = float(now_epoch if now_epoch is not None else time.time())
        settle_day = _utc_day(now_ts)
        ws_key = self._ws_key(workspace_root)

        def _op() -> None:
            # Remove reservation from today's file (and yesterday's if call crossed UTC midnight).
            candidate_days = [settle_day]
            prev_day = _utc_day(now_ts - 86400.0)
            if prev_day != settle_day and self._day_path(prev_day).exists():
                candidate_days.append(prev_day)
            for day in candidate_days:
                if day != settle_day and not self._day_path(day).exists():
                    continue
                state, dirty = self._load_day_state_locked(day, now_ts)
                workspaces = state.setdefault("workspaces", {})
                ws_entry = workspaces.setdefault(ws_key, {"live": {}, "reservations": {}})
                res_map = ws_entry.setdefault("reservations", {})
                if res_id and res_id in res_map:
                    res_map.pop(res_id, None)
                    dirty = True
                if day == settle_day and record_live and cents > 0.0:
                    live_map = ws_entry.setdefault("live", {})
                    live_map[str(job_id)] = round(_finite_positive(live_map.get(str(job_id))) + cents, 6)
                    dirty = True
                if dirty:
                    self._save_day_state_locked(day, state)

        with self._cond:
            self._with_flock(_op)
            self._cond.notify_all()

    def clear_job(
        self,
        job_id: str,
        *,
        workspace_root: str | Path | None = None,
    ) -> None:
        """Remove any leftover unspent reservations for ``job_id`` while preserving ``live`` spend."""
        if not self.budget_dir.exists():
            return
        now_ts = time.time()
        utc_day = _utc_day(now_ts)
        if not self._day_path(utc_day).exists():
            return
        ws_key = self._ws_key(workspace_root)

        def _op() -> None:
            state, dirty = self._load_day_state_locked(utc_day, now_ts)
            ws_entry = (state.get("workspaces") or {}).get(ws_key)
            if isinstance(ws_entry, dict):
                res_map = ws_entry.get("reservations")
                if isinstance(res_map, dict):
                    stale = [rid for rid, r in res_map.items() if isinstance(r, Mapping) and r.get("job_id") == str(job_id)]
                    for rid in stale:
                        res_map.pop(rid, None)
                        dirty = True
            if dirty:
                self._save_day_state_locked(utc_day, state)

        with self._cond:
            try:
                self._with_flock(_op)
            finally:
                self._cond.notify_all()


class BudgetExceededError(RuntimeError):
    """Raised before launching a paid model call when today's spend has reached CC_AGY_MAX_DAILY_CENTS."""

    def __init__(
        self,
        *,
        spent_today_cents: float,
        max_daily_cents: float,
        utc_date: str,
        workspace_root: str | None = None,
    ) -> None:
        self.spent_today_cents = round(float(spent_today_cents), 6)
        self.max_daily_cents = round(float(max_daily_cents), 6)
        self.utc_date = utc_date
        self.workspace_root = workspace_root
        super().__init__(
            f"Daily Gemini budget reached ({self.spent_today_cents:.2f}c spent today on {utc_date} UTC; "
            f"limit is {self.max_daily_cents:.2f}c). Raise or unset CC_AGY_MAX_DAILY_CENTS (or userConfig.max_daily_cents) "
            "to run more Gemini tasks today, or handle this change directly on the host agent."
        )

    def as_dict(self) -> dict[str, Any]:
        return {
            "status": "budget_exceeded",
            "is_error": True,
            "utc_date": self.utc_date,
            "spent_today_cents": self.spent_today_cents,
            "max_daily_cents": self.max_daily_cents,
            "workspace_root": self.workspace_root,
            "error": str(self),
        }


def enforce_daily_budget(
    store: ReceiptStore,
    *,
    workspace_root: str | Path | None = None,
    env: Mapping[str, str] | None = None,
    now_epoch: float | None = None,
    auth_mode: str | None = None,
) -> dict[str, Any] | None:
    """Check today's workspace spend against CC_AGY_MAX_DAILY_CENTS and raise BudgetExceededError if reached."""
    if str(auth_mode or "").strip().lower() == "gemini_enterprise":
        return None
    cap_cents = resolve_max_daily_cents(env)
    if cap_cents is None:
        return None
    summary = store.daily_spend_summary(workspace_root=workspace_root, now_epoch=now_epoch)
    spent_cents = float(summary["spent_today_cents"])
    summary["max_daily_cents"] = cap_cents
    summary["remaining_cents"] = round(max(0.0, cap_cents - spent_cents), 6)
    summary["exceeded"] = spent_cents >= cap_cents
    if spent_cents >= cap_cents:
        raise BudgetExceededError(
            spent_today_cents=spent_cents,
            max_daily_cents=cap_cents,
            utc_date=str(summary["utc_date"]),
            workspace_root=summary.get("workspace_root"),
        )
    return summary

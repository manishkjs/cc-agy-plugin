"""OS-level confinement for Gemini Enterprise (`agy` CLI) workers.

A write worker runs `agy --dangerously-skip-permissions`, so `agy` never stops to ask
before it edits a file or runs a command. Telling the model which files it may touch is
only an instruction. This module makes the operating system enforce it instead:

- Linux uses `bwrap` (bubblewrap). The whole filesystem is mounted read-only, the job's
  isolated repo copy and `agy`'s own runtime state directory are writable (while persistent
  `settings.json`, `mcp/`, `plugins/`, `builtin/`, and `updater/` inside `agy`'s config
  directory stay read-only, and `bin/` is overlaid with a private per-job `tmpfs` keeping
  existing non-shim entries read-only so `agy` can write its runtime `agentapi` shim
  without persisting files across sessions), `/tmp`, `~/.cache`, the plugin data directory
  (`.hmac_key` and receipts), and sibling worktrees are replaced with private `tmpfs`
  mounts, and credential stores (including symlinked dotfiles) are hidden.
- macOS uses `sandbox-exec` with a Seatbelt profile that denies writes outside the same
  places (protecting `agy`'s persistent settings/plugins/MCP/`bin` subpaths and their
  symlink targets, and pre-staging the `agentapi` shim on the host when the launched binary
  is supplied; note that Seatbelt has no per-job `tmpfs`, so if a concurrent interactive
  `agy` invocation uses a different path string on the same shared `agentapi` shim, a
  running worker's shell commands may hit `EPERM`) and denies reads of the same credential
  stores and plugin data/worktree directories (except
  `~/Library/Keychains`, which stays readable and writable for `agy`'s keyring OAuth token,
  and `~/.gemini/config/projects`, which stays readable and writable for `agy` project
  descriptors while `~/.gemini/config` settings/plugins/MCP and `outside-of-project.json`
  stay protected).

`agy` must reach Google over the network, and neither tool can filter by host, so the
network stays on. Remote git access is blocked by masking `git-remote-http(s)` and `ssh`
binaries inside `bwrap` and by `git_guard_environment` as defense in depth.

`CC_AGY_WORKER_SANDBOX` picks the policy:

- `auto` (default): sandbox when a backend works; otherwise run `agy` without
  `--dangerously-skip-permissions`, so actions that need approval come back as
  `denied_actions` for the lead agent to handle.
- `required`: refuse to start a write worker (at 0 tokens) when no backend works.
- `off`: the previous behavior, no sandbox and no permission prompts. Explicit opt-out.
"""

from __future__ import annotations

from collections.abc import Mapping
import contextlib
from dataclasses import dataclass, field
import os
from pathlib import Path
import re
import shutil
import stat
import subprocess
import sys
import tempfile
import threading
from typing import Any

SANDBOX_MODES = ("auto", "required", "off")
DEFAULT_SANDBOX_MODE = "auto"
BACKEND_BWRAP = "bwrap"
BACKEND_SEATBELT = "seatbelt"
_SEATBELT_BIN = "/usr/bin/sandbox-exec"
_PROBE_TIMEOUT_SECONDS = 5.0

# Credential and agent-token stores a worker never needs. Both symlink paths and their
# resolved targets are hidden when they exist; nothing missing is ever created.
_HIDDEN_HOME_DIRS = (
    ".ssh",
    ".gnupg",
    ".aws",
    ".azure",
    ".kube",
    ".docker",
    ".helm",
    ".terraform.d",
    ".pulumi",
    ".sops",
    ".age",
    ".password-store",
    ".local/share/keyrings",
    ".local/share/opencode",
    ".config/gh",
    ".config/gcloud",
    ".config/opencode",
    ".config/cursor",
    ".config/claude",
    ".config/anthropic",
    ".config/openai",
    ".config/hub",
    ".config/glab-cli",
    ".config/doctl",
    ".config/heroku",
    ".config/stripe",
    ".config/npm",
    ".config/pip",
    ".config/pypoetry",
    ".config/uv",
    ".claude",
    ".codex",
    ".cursor",
    ".gemini/config",
    ".anthropic",
    ".openai",
    ".gem",
    "Library/Keychains",
)
# macOS `agy` stores and refreshes its OAuth token in the login keychain
# (`~/Library/Keychains` via `/usr/bin/security`), so Seatbelt must keep it
# readable and writable. Kept in `_HIDDEN_HOME_DIRS` for Linux `bwrap`.
_SEATBELT_KEYCHAIN_DIRS = ("Library/Keychains",)
# On macOS Seatbelt, `~/.gemini/config` stays denied so personal plugins/MCP/settings
# cannot leak into workers, while `agy` still needs `stat` on the parent dirs and
# read+write on `~/.gemini/config/projects` (except `outside-of-project.json` writes).
_SEATBELT_PROJECT_PARENT_DIRS = (".gemini", ".gemini/config")
_SEATBELT_PROJECTS_DIR = ".gemini/config/projects"
_SEATBELT_READONLY_PROJECT_FILES = ("outside-of-project.json",)
_HIDDEN_HOME_FILES = (
    ".netrc",
    ".git-credentials",
    ".pypirc",
    ".npmrc",
    ".yarnrc.yml",
    ".vault-token",
    ".docker/config.json",
    ".kube/config",
    ".cargo/credentials",
    ".cargo/credentials.toml",
    ".gem/credentials",
    ".bundle/config",
    ".composer/auth.json",
    ".pgpass",
    ".my.cnf",
    ".dbshell",
    ".psql_history",
    ".bash_history",
    ".zsh_history",
    ".python_history",
    ".lesshst",
    ".viminfo",
    ".wget-hsts",
)

# Subpaths inside `~/.gemini/antigravity-cli` that a worker must not modify so it cannot
# persist settings, instructions, skills, MCP servers, hooks, or binaries across sessions.
_READONLY_CONFIG_DIRS = (
    "mcp",
    "plugins",
    "builtin",
    "bin",
    "updater",
    "skills",
    "extensions",
    "rules",
    "agents",
    "commands",
    "hooks",
    "workflows",
    "prompts",
)
_READONLY_CONFIG_FILES = (
    "settings.json",
    "config.json",
    "mcp.json",
    "mcp_config.json",
    "hooks.json",
    "GEMINI.md",
    "AGENTS.md",
    "CLAUDE.md",
    "SYSTEM.md",
    "instructions.md",
)

# `agy` ensures an executable `agentapi` shim (staged via `.agentapi.*.tmp`) exists inside
# `<config_dir>/bin/` before running shell commands, and aborts commands on EROFS/EPERM if
# it must write one. Linux `bwrap` overlays `bin/` with a disposable per-job `tmpfs` while
# macOS Seatbelt keeps `bin/` write-denied and pre-stages the shim from the host.
_AGENTAPI_SHIM_NAME = "agentapi"
_MAX_EPHEMERAL_BIN_ENTRIES = 256
# Absolute paths free of ASCII control characters and double-quote-special Bash metacharacters
# so `exec "<path>" agentapi "$@"` stays literal (allowing spaces, unicode, `~`, and parentheses).
_SAFE_SHIM_EXECUTABLE_RE = re.compile(r'^/[^\x00-\x1f\x7f"$`\\!{}]+$')

_SHARED_MULTICALL_BINARIES = frozenset(
    {"git", "busybox", "toybox", "coreutils", "env", "sh", "bash", "dash", "zsh", "ash", "python", "python3"}
)

# Remote transport binaries masked inside Linux `bwrap` so even `env -u GIT_CONFIG_COUNT`
# cannot push over HTTP(S), FTP, or SSH.
_MASKED_EXEC_PATHS = (
    "/usr/bin/ssh",
    "/usr/bin/scp",
    "/usr/bin/sftp",
    "/usr/lib/git-core/git-remote-http",
    "/usr/lib/git-core/git-remote-https",
    "/usr/lib/git-core/git-remote-ftp",
    "/usr/lib/git-core/git-remote-ftps",
    "/usr/libexec/git-core/git-remote-http",
    "/usr/libexec/git-core/git-remote-https",
    "/usr/libexec/git-core/git-remote-ftp",
    "/usr/libexec/git-core/git-remote-ftps",
)

# Git settings applied to every `agy` subprocess as defense in depth: no credential helpers
# or prompts, no network transports by default, and push URLs rewritten to a blocked scheme.
_PUSH_BLOCK_PREFIXES = ("/", ".", "~", "file:", "http:", "https:", "ssh:", "git:", "git@")
_BLOCKED_PUSH_SCHEME = "cc-agy-push-blocked://"

_PROBE_LOCK = threading.Lock()
_PROBE_CACHE: dict[tuple[str, str], tuple[bool, str]] = {}


class WorkerSandboxError(RuntimeError):
    """No OS sandbox is usable while `CC_AGY_WORKER_SANDBOX=required`."""


@dataclass(frozen=True)
class SandboxPlan:
    """How one worker will be confined.

    Attributes:
        mode: The configured policy (`auto`, `required`, or `off`).
        backend: `bwrap`, `seatbelt`, or None when the worker is not sandboxed.
        skip_permissions: Whether `agy` may run with `--dangerously-skip-permissions`.
        command_prefix: Arguments to put in front of the `agy` command line.
        warning: A short note for receipts when the worker is unsandboxed or downgraded, or None.
    """

    mode: str
    backend: str | None
    skip_permissions: bool
    command_prefix: tuple[str, ...] = field(default_factory=tuple)
    warning: str | None = None

    def wrap(self, command: list[str]) -> list[str]:
        """Return `command` prefixed with the sandbox launcher (unchanged when there is none)."""
        return [*self.command_prefix, *command]

    def summary(self) -> dict[str, Any]:
        """Return a JSON-safe description for receipts and digests."""
        return {"mode": self.mode, "backend": self.backend, "skip_permissions": self.skip_permissions}


def _setting(env: Mapping[str, str] | None, *names: str) -> str:
    for source in (env, os.environ):
        if source is None:
            continue
        for name in names:
            cleaned = str(source.get(name) or "").strip()
            if cleaned and not cleaned.startswith("${"):
                return cleaned
    return ""


def resolve_sandbox_mode(env: Mapping[str, str] | None = None) -> str:
    """Return the worker sandbox policy from `CC_AGY_WORKER_SANDBOX` (default `auto`).

    Args:
        env: Optional environment mapping; falls back to `os.environ` when None.

    Returns:
        One of `auto`, `required`, or `off`.

    Raises:
        ValueError: If the value is not one of `auto`, `required`, or `off`.
    """
    raw = _setting(
        env, "CC_AGY_WORKER_SANDBOX", "CLAUDE_PLUGIN_OPTION_WORKER_SANDBOX", "CC_AGY_USERCFG_WORKER_SANDBOX"
    ).lower()
    aliases = {
        "": DEFAULT_SANDBOX_MODE,
        "on": "auto",
        "1": "auto",
        "true": "auto",
        "require": "required",
        "strict": "required",
        "0": "off",
        "false": "off",
        "none": "off",
        "disabled": "off",
    }
    mode = aliases.get(raw, raw)
    if mode not in SANDBOX_MODES:
        raise ValueError(f"CC_AGY_WORKER_SANDBOX must be one of {', '.join(SANDBOX_MODES)} (got {raw!r}).")
    return mode


def _probe(command: list[str]) -> tuple[bool, str, bool]:
    """Run `command` and return `(works, detail, cacheable)`."""
    try:
        proc = subprocess.run(
            command, stdin=subprocess.DEVNULL, capture_output=True, timeout=_PROBE_TIMEOUT_SECONDS, check=False
        )
    except subprocess.TimeoutExpired as exc:
        return False, f"TimeoutExpired: {exc}", False
    except (OSError, subprocess.SubprocessError) as exc:
        return False, f"{type(exc).__name__}: {exc}", True
    if proc.returncode != 0:
        detail = proc.stderr.decode("utf-8", errors="replace").strip().splitlines()
        return False, detail[-1] if detail else f"exit code {proc.returncode}", True
    return True, "", True


def detect_sandbox_backend(env: Mapping[str, str] | None = None) -> tuple[str | None, str | None, str]:
    """Find a working sandbox launcher for this machine.

    The launcher is probed with the exact namespace and mount flags used at launch (`--proc`,
    `--tmpfs /tmp`, `--ro-bind-try`, `--unshare-pid`, `--unshare-ipc`, `--new-session`),
    because `bwrap` can be missing, too old, or blocked inside restricted containers.
    Transient timeouts are not cached.

    Args:
        env: Optional environment mapping; falls back to `os.environ` when None.

    Returns:
        `(backend, launcher_path, reason)`. `backend` and `launcher_path` are None when
        nothing works, and `reason` then says why.
    """
    if sys.platform.startswith("linux"):
        launcher = _setting(env, "CC_AGY_BWRAP_BIN") or shutil.which("bwrap") or ""
        if not launcher:
            return None, None, "bubblewrap (`bwrap`) is not installed"
        probe_cmd = [
            launcher,
            "--ro-bind", "/", "/",
            "--dev", "/dev",
            "--proc", "/proc",
            "--tmpfs", "/tmp",
            "--ro-bind-try", "/nonexistent-cc-agy-probe", "/nonexistent-cc-agy-probe",
            "--unshare-pid",
            "--unshare-ipc",
            "--new-session",
            "--die-with-parent",
            "true",
        ]
        backend = BACKEND_BWRAP
    elif sys.platform == "darwin":
        launcher = _SEATBELT_BIN if Path(_SEATBELT_BIN).exists() else ""
        if not launcher:
            return None, None, "`sandbox-exec` is not available"
        probe_cmd = [launcher, "-p", "(version 1)(allow default)", "/usr/bin/true"]
        backend = BACKEND_SEATBELT
    else:
        return None, None, f"no supported sandbox on platform {sys.platform!r}"

    cache_key = (backend, launcher)
    with _PROBE_LOCK:
        cached = _PROBE_CACHE.get(cache_key)
    if cached is None:
        works, detail, cacheable = _probe(probe_cmd)
        if cacheable:
            with _PROBE_LOCK:
                _PROBE_CACHE[cache_key] = (works, detail)
    else:
        works, detail = cached
    if not works:
        return None, None, f"`{launcher}` is installed but does not work here ({detail})"
    return backend, launcher, ""


def _resolve_existing_dir(home: Path, relative: str) -> tuple[Path, ...]:
    """Return existing directory path(s) for `home / relative`, resolving symlinks."""
    path = home / relative
    results: list[Path] = []
    try:
        resolved = path.resolve(strict=True)
    except (OSError, RuntimeError):
        return ()
    if not resolved.is_dir():
        return ()
    results.append(resolved)
    if path.exists() and not path.is_symlink() and path != resolved:
        results.append(path)
    return tuple(results)


def _resolve_existing_file(home: Path, relative: str) -> tuple[Path, ...]:
    """Return existing file path(s) for `home / relative`, resolving symlinks."""
    path = home / relative
    results: list[Path] = []
    try:
        resolved = path.resolve(strict=True)
    except (OSError, RuntimeError):
        return ()
    if not resolved.is_file():
        return ()
    results.append(resolved)
    if path.exists() and not path.is_symlink() and path != resolved:
        results.append(path)
    return tuple(results)


def _is_worktrees_container(directory: Path) -> bool:
    name = directory.name
    return (
        name == "worktrees"
        or name.startswith(".cc-agy-worktrees-")
        or name.startswith("cc-agy-worktrees-")
    )


def _has_plugin_data_markers(directory: Path) -> bool:
    return (
        (directory / ".hmac_key").exists()
        or (directory / "ledger.jsonl").exists()
        or (directory / "receipts").is_dir()
    )


def _data_dir_for(workspace: Path) -> Path | None:
    """Return the plugin data dir associated with `workspace`, or None when not recognizable."""
    parent = workspace.parent
    if not _is_worktrees_container(parent):
        return None
    grandparent = parent.parent
    if grandparent == Path(grandparent.anchor) or grandparent == Path.home():
        return None
    if parent.name == "worktrees" or _has_plugin_data_markers(grandparent):
        return grandparent
    try:
        for child in grandparent.iterdir():
            if child != parent and child.is_dir() and _has_plugin_data_markers(child):
                return child
    except OSError:
        pass
    return None


def _extra_xdg_hidden_dirs(env: Mapping[str, str] | None) -> tuple[Path, ...]:
    """Return existing XDG credential/config directories when XDG_*_HOME is customized."""
    found: list[Path] = []
    xdg_data = _setting(env, "XDG_DATA_HOME")
    if xdg_data:
        base_data = Path(xdg_data).expanduser()
        for rel in ("opencode", "keyrings"):
            found.extend(_resolve_existing_dir(base_data, rel))
    xdg_cfg = _setting(env, "XDG_CONFIG_HOME")
    if xdg_cfg:
        base_cfg = Path(xdg_cfg).expanduser()
        for rel in (
            "gcloud",
            "gh",
            "opencode",
            "cursor",
            "claude",
            "anthropic",
            "openai",
            "hub",
            "glab-cli",
            "doctl",
            "heroku",
            "stripe",
            "npm",
            "pip",
            "pypoetry",
            "uv",
        ):
            found.extend(_resolve_existing_dir(base_cfg, rel))
    return tuple(found)


_SAFE_DOTENV_SUFFIXES = (".example", ".sample", ".template", ".dist")


def _outside_dotenv_files(home: Path, workspace: Path, *, max_files: int = 64) -> tuple[Path, ...]:
    """Find `.env` and `.env.*` files under `home` (up to depth 3) outside `workspace`."""
    try:
        ws_resolved = workspace.resolve()
    except OSError:
        ws_resolved = workspace
    results: list[Path] = []
    search_dirs: list[Path] = [home]
    frontier: list[Path] = [home]
    for _depth in range(3):
        next_frontier: list[Path] = []
        for parent in frontier:
            try:
                for child in parent.iterdir():
                    if len(search_dirs) >= 96:
                        break
                    if child.name.startswith(".") or child.is_symlink():
                        continue
                    if child.is_dir():
                        search_dirs.append(child)
                        next_frontier.append(child)
            except OSError:
                continue
            if len(search_dirs) >= 96:
                break
        frontier = next_frontier
        if not frontier or len(search_dirs) >= 96:
            break
    for directory in search_dirs:
        try:
            for entry in directory.iterdir():
                if len(results) >= max_files:
                    return tuple(results)
                name = entry.name
                if not (name == ".env" or name.startswith(".env.")):
                    continue
                if name.lower().endswith(_SAFE_DOTENV_SUFFIXES):
                    continue
                resolved = entry.resolve(strict=True)
                if not resolved.is_file():
                    continue
                if resolved == ws_resolved or ws_resolved in resolved.parents:
                    continue
                results.append(resolved)
                if entry.exists() and not entry.is_symlink() and entry != resolved:
                    results.append(entry)
        except OSError:
            continue
    return tuple(results)


def _is_active_conversation_entry(entry_name: str, active: str) -> bool:
    """Return True when `entry_name` belongs to `active` (including `.db`, `.db-wal`, `.db-shm`, `.pb`)."""
    if not active:
        return False
    return entry_name == active or entry_name.startswith(f"{active}.")


def _foreign_conversation_files(config_dir: Path, active_conversation_id: str | None) -> tuple[Path, ...]:
    """Return existing conversation files in `config_dir/conversations` not belonging to this job."""
    conv_dir = config_dir / "conversations"
    if not conv_dir.is_dir():
        return ()
    active = (active_conversation_id or "").strip()
    masked: list[Path] = []
    try:
        for entry in conv_dir.iterdir():
            if _is_active_conversation_entry(entry.name, active):
                continue
            try:
                resolved = entry.resolve(strict=True)
            except OSError:
                continue
            if resolved.is_file():
                masked.append(resolved)
    except OSError:
        return ()
    return tuple(masked)


def _foreign_brain_dirs(config_dir: Path, active_conversation_id: str | None) -> tuple[Path, ...]:
    """Return existing `config_dir/brain/<id>` directories belonging to other conversations.

    Real `agy` stores per-conversation transcripts and scratch artifacts under
    `config_dir/brain/<conversation_id>/`. Masking only foreign `<other_id>` subdirectories
    keeps `brain/` writable when Turn 1 allocates a new conversation ID while preserving
    `brain/<conversation_id>/` across `delegate_continue` and resumed `ask_gemini` turns.
    """
    brain_dir = config_dir / "brain"
    if not brain_dir.is_dir():
        return ()
    active = (active_conversation_id or "").strip()
    masked: list[Path] = []
    try:
        for entry in brain_dir.iterdir():
            if _is_active_conversation_entry(entry.name, active):
                continue
            try:
                resolved = entry.resolve(strict=True)
            except OSError:
                continue
            if resolved.is_dir():
                masked.append(resolved)
    except OSError:
        return ()
    return tuple(masked)


def _protected_plugin_dirs(
    workspace: Path,
    home: Path,
    *,
    data_dir: Path | None = None,
    env: Mapping[str, str] | None = None,
) -> tuple[Path, ...]:
    """Return plugin data and sibling-worktree directories that must be masked before binding `workspace`."""
    candidates: list[Path] = []
    if data_dir is not None:
        candidates.append(data_dir)
    explicit_data = _setting(env, "CC_AGY_DATA_DIR", "CLAUDE_PLUGIN_DATA")
    if explicit_data:
        candidates.append(Path(explicit_data).expanduser())
    inferred = _data_dir_for(workspace)
    if inferred is not None:
        candidates.append(inferred)
    if _is_worktrees_container(workspace.parent):
        candidates.append(workspace.parent)
    claude_plugin_data = home / ".claude" / "plugins" / "data"
    if claude_plugin_data.is_dir():
        candidates.append(claude_plugin_data)

    seen: set[str] = set()
    ordered: list[Path] = []
    for raw in candidates:
        try:
            resolved = raw.resolve()
        except (OSError, RuntimeError):
            continue
        if not resolved.is_dir():
            continue
        if resolved in (Path(resolved.anchor), home.resolve()):
            continue
        key = str(resolved)
        if key not in seen:
            seen.add(key)
            ordered.append(resolved)
    return tuple(ordered)


def _prepare_config_dir_guards(config_dir: Path) -> tuple[tuple[Path, ...], tuple[Path, ...]]:
    """Ensure critical settings/plugin subpaths inside `config_dir` exist so they can be bound read-only."""
    ro_dirs: list[Path] = []
    ro_files: list[Path] = []
    if not config_dir.is_dir():
        return (), ()
    for subdir in _READONLY_CONFIG_DIRS:
        target_dir = config_dir / subdir
        try:
            if not target_dir.exists() and not target_dir.is_symlink():
                target_dir.mkdir(mode=0o700, exist_ok=True)
            resolved_dir = target_dir.resolve(strict=True)
            if resolved_dir.is_dir():
                ro_dirs.append(resolved_dir)
        except OSError:
            continue
    for filename in _READONLY_CONFIG_FILES:
        target_file = config_dir / filename
        try:
            if not target_file.exists() and not target_file.is_symlink():
                stub = "{}\n" if filename.endswith(".json") else ""
                target_file.write_text(stub, encoding="utf-8")
                target_file.chmod(0o600)
            resolved_file = target_file.resolve(strict=True)
            if resolved_file.is_file():
                ro_files.append(resolved_file)
        except OSError:
            continue
    return tuple(ro_dirs), tuple(ro_files)


def _is_agentapi_shim_entry(name: str) -> bool:
    return name == _AGENTAPI_SHIM_NAME or (
        name.startswith(f".{_AGENTAPI_SHIM_NAME}.") and name.endswith(".tmp")
    )


def _paths_overlap(first: Path, second: Path) -> bool:
    return first == second or first in second.parents or second in first.parents


def _symlinked_config_guards(config_dir: Path) -> tuple[str, ...]:
    """Return guarded entries in `config_dir` that are symlinks (swappable in a RW `bwrap` bind)."""
    found: list[str] = []
    for name in (*_READONLY_CONFIG_DIRS, *_READONLY_CONFIG_FILES):
        try:
            if (config_dir / name).is_symlink():
                found.append(name)
        except OSError:
            continue
    return tuple(found)


def _record_incomplete_confinement(mode: str, backend: str, detail: str, warnings: list[str]) -> None:
    """Fail closed under `required`, or record a warning while keeping `backend` active under `auto`."""
    if mode == "required":
        raise WorkerSandboxError(f"CC_AGY_WORKER_SANDBOX=required, but {detail}.")
    warnings.append(
        f"Worker sandbox warning ({detail}): keeping {backend} active for remaining filesystem masking, "
        "but running without --dangerously-skip-permissions so actions that need approval come back "
        "as denied_actions."
    )


def _resolve_ephemeral_bin_dir(config_dir: Path) -> Path | None:
    """Return `config_dir/bin` when it is a real directory strictly inside `config_dir` and unaliased."""
    raw_bin = config_dir / "bin"
    try:
        if raw_bin.is_symlink():
            return None
        resolved_cfg = config_dir.resolve()
        resolved_bin = raw_bin.resolve(strict=True)
    except (OSError, RuntimeError):
        return None
    if not resolved_bin.is_dir() or resolved_bin == resolved_cfg or resolved_cfg not in resolved_bin.parents:
        return None
    for subdir in _READONLY_CONFIG_DIRS:
        if subdir == "bin":
            continue
        try:
            other = (config_dir / subdir).resolve(strict=True)
        except (OSError, RuntimeError):
            continue
        if _paths_overlap(resolved_bin, other):
            return None
    return resolved_bin


def _bwrap_ephemeral_bin_args(
    bin_dir: Path,
    *,
    priority_names: frozenset[str] = frozenset(),
) -> tuple[list[str], int]:
    """Return `(bwrap_args, truncated_count)` for a disposable `bin/` preserving non-shim entries."""
    args = ["--tmpfs", str(bin_dir)]
    try:
        entries = sorted(
            bin_dir.iterdir(),
            key=lambda entry: (entry.name not in priority_names, entry.name),
        )
    except OSError:
        return args, 0
    added = 0
    truncated = 0
    for entry in entries:
        if _is_agentapi_shim_entry(entry.name):
            continue
        try:
            is_link = entry.is_symlink()
            is_regular_or_dir = False if is_link else (entry.is_file() or entry.is_dir())
            if not is_link and not is_regular_or_dir:
                continue
            if added >= _MAX_EPHEMERAL_BIN_ENTRIES:
                truncated += 1
                continue
            if is_link:
                # Recreate symlinks instead of bind-mounting their host targets so links
                # pointing into masked secret directories stay blocked inside the sandbox.
                args += ["--symlink", os.readlink(entry), str(entry)]
            else:
                args += ["--ro-bind-try", str(entry), str(entry)]
            added += 1
        except OSError:
            continue
    return args, truncated


def _priority_bin_names(
    executable: str | Path | None,
    *,
    bin_dir: Path | None = None,
) -> frozenset[str]:
    names = {"agy", "webm_encoder"}
    if executable is None:
        return frozenset(names)
    resolved_bin: Path | None = None
    if bin_dir is not None:
        try:
            resolved_bin = bin_dir.resolve()
        except (OSError, RuntimeError):
            resolved_bin = bin_dir
    expanded = os.path.expanduser(os.fspath(executable))
    exe_path = Path(expanded)
    if exe_path.name:
        names.add(exe_path.name)
    for resolver in (lambda: Path(os.path.abspath(expanded)), exe_path.resolve):
        with contextlib.suppress(OSError, RuntimeError, ValueError):
            cand = resolver()
            if cand.name:
                names.add(cand.name)
            if resolved_bin is not None and resolved_bin in cand.parents:
                names.add(cand.relative_to(resolved_bin).parts[0])
    return frozenset(names)


def _prestage_agentapi_shim(config_dir: Path, executable: str | Path) -> str | None:
    """Atomically ensure `<config_dir>/bin/agentapi` matches `executable` on the host.

    Used on macOS Seatbelt, which has no per-job `tmpfs` mount and keeps `bin/` read-only.
    Preserves an already-absolute path string verbatim (without collapsing `//` or `..`) to
    match the executable path recorded on macOS. Returns a warning string if pre-staging was
    skipped or failed, or None on success.
    """
    if os.name == "nt":
        return None
    expanded = os.path.expanduser(os.fspath(executable))
    exe_str = expanded if os.path.isabs(expanded) else os.path.abspath(expanded)
    shim_path = config_dir / "bin" / _AGENTAPI_SHIM_NAME
    if not _SAFE_SHIM_EXECUTABLE_RE.fullmatch(exe_str):
        return (
            f"Skipped pre-staging {shim_path} because the `agy` path contains characters unsupported "
            "by double-quoted shim staging; sandboxed shell commands on macOS may fail."
        )
    try:
        if not Path(exe_str).is_file():
            return f"Skipped pre-staging {shim_path} because `{exe_str}` does not exist."
        bin_dir = config_dir / "bin"
        if bin_dir.is_symlink():
            return (
                f"Skipped pre-staging {shim_path} because {bin_dir} is a symlink; "
                "sandboxed shell commands on macOS may fail."
            )
        bin_dir.mkdir(mode=0o700, exist_ok=True)
        if not bin_dir.is_dir() or bin_dir.is_symlink():
            return f"Skipped pre-staging {shim_path} because {bin_dir} is not a real directory."
        if shim_path.is_symlink():
            return (
                f"Skipped pre-staging {shim_path} because it is a symlink; "
                "sandboxed shell commands on macOS may fail."
            )
        want = f'#!/bin/sh\nexec "{exe_str}" agentapi "$@"\n'.encode("utf-8")
        if shim_path.exists():
            st = shim_path.lstat()
            if not stat.S_ISREG(st.st_mode):
                return f"Skipped pre-staging {shim_path} because it is not a regular file."
            if (st.st_mode & 0o500) == 0o500 and st.st_size == len(want):
                try:
                    if shim_path.read_bytes() == want:
                        return None
                except OSError:
                    pass
        fd, tmp_name = tempfile.mkstemp(prefix=f".{_AGENTAPI_SHIM_NAME}.", suffix=".tmp", dir=str(bin_dir))
        try:
            try:
                os.fchmod(fd, 0o700)
            except BaseException:
                os.close(fd)
                raise
            with os.fdopen(fd, "wb") as handle:
                handle.write(want)
            os.replace(tmp_name, shim_path)
        except BaseException:
            with contextlib.suppress(OSError):
                os.unlink(tmp_name)
            raise
    except OSError as exc:
        return (
            f"Could not pre-stage {shim_path} ({exc}); "
            "sandboxed shell commands on macOS may fail."
        )
    return None


def _build_bwrap_prefix_with_warnings(
    launcher: str,
    *,
    workspace: Path,
    config_dir: Path,
    home: Path,
    adc_path: Path | None,
    readonly_paths: tuple[Path, ...] = (),
    data_dir: Path | None = None,
    env: Mapping[str, str] | None = None,
    read_only_workspace: bool = False,
    conversation_id: str | None = None,
    executable: str | Path | None = None,
) -> tuple[list[str], list[str]]:
    """Build `(bwrap_args, warnings)` confining one worker. Order matters: later mounts win."""
    warnings: list[str] = []
    args = [
        launcher,
        "--ro-bind", "/", "/",
        "--dev", "/dev",
        "--proc", "/proc",
        "--tmpfs", "/tmp",
        "--unshare-pid",
        "--unshare-ipc",
        "--new-session",
        "--die-with-parent",
    ]
    for cache_dir in _resolve_existing_dir(home, ".cache"):
        args += ["--tmpfs", str(cache_dir)]
    for protected_dir in _protected_plugin_dirs(workspace, home, data_dir=data_dir, env=env):
        args += ["--tmpfs", str(protected_dir)]

    masked_dirs_seen: set[str] = set()
    for rel in _HIDDEN_HOME_DIRS:
        for hidden_dir in _resolve_existing_dir(home, rel):
            if hidden_dir == config_dir or hidden_dir in config_dir.parents:
                continue
            key = str(hidden_dir)
            if key not in masked_dirs_seen:
                masked_dirs_seen.add(key)
                args += ["--tmpfs", key]
    for xdg_dir in _extra_xdg_hidden_dirs(env):
        key = str(xdg_dir)
        if key not in masked_dirs_seen:
            masked_dirs_seen.add(key)
            args += ["--tmpfs", key]

    masked_files_seen: set[str] = set()
    for rel in _HIDDEN_HOME_FILES:
        for hidden_file in _resolve_existing_file(home, rel):
            key = str(hidden_file)
            if key not in masked_files_seen:
                masked_files_seen.add(key)
                # `--dev-bind` keeps /dev/null readable (a plain bind mount is `nodev`).
                args += ["--dev-bind", "/dev/null", key]
    for dotenv_file in _outside_dotenv_files(home, workspace):
        key = str(dotenv_file)
        if key not in masked_files_seen:
            masked_files_seen.add(key)
            args += ["--dev-bind", "/dev/null", key]

    if adc_path is not None and adc_path.is_file():
        args += ["--ro-bind", str(adc_path), str(adc_path)]
    for path in readonly_paths:
        # Re-expose paths a private mount above may hide (for example an `agy` binary under /tmp).
        if path.exists():
            args += ["--ro-bind", str(path), str(path)]

    masked_execs_seen: set[str] = set()
    for exec_str in _MASKED_EXEC_PATHS:
        exec_path = Path(exec_str)
        if not exec_path.exists():
            continue
        if exec_path.is_symlink():
            try:
                target = exec_path.resolve(strict=True)
            except OSError:
                continue
            if target.name in _SHARED_MULTICALL_BINARIES or target.name.startswith("python3."):
                continue
        else:
            target = exec_path
        if not target.is_file():
            continue
        key = str(target)
        if key not in masked_execs_seen:
            masked_execs_seen.add(key)
            args += ["--dev-bind", "/dev/null", key]

    # `agy` writes logs, crash reports, and conversation state in `config_dir`, while its
    # persistent settings, MCP configs, and plugins are re-bound read-only on top. When
    # `config_dir/bin` is a real, unaliased directory (enforced by `plan_worker_sandbox`), it
    # gets a disposable per-job `tmpfs` (with existing non-shim entries kept read-only) so
    # `agy` can write its runtime `agentapi` shim without persisting anything to the host.
    args += ["--bind", str(config_dir), str(config_dir)]
    ro_cfg_dirs, ro_cfg_files = _prepare_config_dir_guards(config_dir)
    ephemeral_bin = _resolve_ephemeral_bin_dir(config_dir)
    priority_names = _priority_bin_names(executable, bin_dir=ephemeral_bin)
    if config_dir.is_dir() and ephemeral_bin is None:
        warnings.append(
            f"Did not mount a per-job tmpfs on {config_dir / 'bin'} because it is not a real "
            "directory or overlaps another protected directory."
        )
    for cfg_dir in dict.fromkeys(ro_cfg_dirs):
        if ephemeral_bin is not None and cfg_dir == ephemeral_bin:
            bin_args, truncated = _bwrap_ephemeral_bin_args(cfg_dir, priority_names=priority_names)
            args += bin_args
            if truncated > 0:
                warnings.append(
                    f"Omitted {truncated} extra entries from {cfg_dir} inside the sandbox "
                    f"(cap: {_MAX_EPHEMERAL_BIN_ENTRIES})."
                )
        else:
            args += ["--ro-bind", str(cfg_dir), str(cfg_dir)]
    for cfg_file in ro_cfg_files:
        args += ["--ro-bind", str(cfg_file), str(cfg_file)]
    brain_dir = config_dir / "brain"
    try:
        if not brain_dir.exists() and not brain_dir.is_symlink():
            brain_dir.mkdir(mode=0o700, exist_ok=True)
    except OSError:
        pass
    for foreign_brain in _foreign_brain_dirs(config_dir, conversation_id):
        args += ["--tmpfs", str(foreign_brain)]
    for foreign_conv in _foreign_conversation_files(config_dir, conversation_id):
        args += ["--dev-bind", "/dev/null", str(foreign_conv)]

    ws_flag = "--ro-bind" if read_only_workspace else "--bind"
    args += [ws_flag, str(workspace), str(workspace), "--chdir", str(workspace), "--"]
    return args, warnings


def build_bwrap_prefix(
    launcher: str,
    *,
    workspace: Path,
    config_dir: Path,
    home: Path,
    adc_path: Path | None,
    readonly_paths: tuple[Path, ...] = (),
    data_dir: Path | None = None,
    env: Mapping[str, str] | None = None,
    read_only_workspace: bool = False,
    conversation_id: str | None = None,
    executable: str | Path | None = None,
) -> list[str]:
    """Build the `bwrap` arguments that confine one worker. Order matters: later mounts win."""
    args, _ = _build_bwrap_prefix_with_warnings(
        launcher,
        workspace=workspace,
        config_dir=config_dir,
        home=home,
        adc_path=adc_path,
        readonly_paths=readonly_paths,
        data_dir=data_dir,
        env=env,
        read_only_workspace=read_only_workspace,
        conversation_id=conversation_id,
        executable=executable,
    )
    return args


def _resolve_guard_targets(config_dir: Path, name: str, *, is_dir: bool) -> list[Path]:
    """Return `config_dir/name` plus its resolved target (including dangling symlinks)."""
    cand = config_dir / name
    targets = [cand]
    targets.extend(_resolve_existing_dir(config_dir, name) if is_dir else _resolve_existing_file(config_dir, name))
    with contextlib.suppress(OSError, RuntimeError):
        if cand.is_symlink():
            targets.append(cand.resolve(strict=False))
    return targets


def _enclosing_workspace_targets(
    workspace: Path,
    *,
    config_dir: Path,
    home: Path,
    data_dir: Path | None = None,
    env: Mapping[str, str] | None = None,
) -> tuple[str, ...]:
    """Return labels for sensitive roots enclosed by `workspace` (which mounting it would unmask)."""
    resolved_home = home.resolve() if home.exists() else home
    checks: list[tuple[str, Path]] = [("HOME", resolved_home), ("config_dir", config_dir)]
    if data_dir is not None:
        checks.append(("data_dir", data_dir))
    for protected in _protected_plugin_dirs(workspace, home, data_dir=data_dir, env=env):
        checks.append(("plugin_data", protected))
    for xdg_dir in _extra_xdg_hidden_dirs(env):
        checks.append(("XDG_hidden_dir", xdg_dir))
    labels: list[str] = []
    for label, target in checks:
        try:
            resolved_target = target.resolve() if target.exists() else target
        except (OSError, RuntimeError):
            resolved_target = target
        if workspace == resolved_target or workspace in resolved_target.parents:
            if label not in labels:
                labels.append(label)
    return tuple(labels)


def sandbox_backend_usable_for_workspace(
    *,
    workspace_dir: str | Path,
    config_dir: str | Path,
    data_dir: str | Path | None = None,
    env: Mapping[str, str] | None = None,
) -> bool:
    """Return True when `plan_worker_sandbox` will keep an OS sandbox backend active (read-only)."""
    try:
        mode = resolve_sandbox_mode(env)
    except ValueError:
        return False
    if mode == "off":
        return False
    backend, launcher, _ = detect_sandbox_backend(env)
    if backend is None or launcher is None:
        return False
    try:
        workspace = Path(workspace_dir).resolve()
        config = Path(config_dir).expanduser().resolve()
        home = Path(_setting(env, "HOME") or Path.home()).expanduser()
        resolved_data = Path(data_dir).expanduser().resolve() if data_dir else None
    except (OSError, RuntimeError):
        return False
    if mode == "required":
        if _enclosing_workspace_targets(workspace, config_dir=config, home=home, data_dir=resolved_data, env=env):
            return False
        if backend == BACKEND_BWRAP and config.is_dir() and _symlinked_config_guards(config):
            return False
    return True


def _sbpl_string(path: Path) -> str:
    return '"' + str(path).replace("\\", "\\\\").replace('"', '\\"') + '"'


def build_seatbelt_profile(
    *,
    workspace: Path,
    config_dir: Path,
    home: Path,
    adc_path: Path | None,
    data_dir: Path | None = None,
    env: Mapping[str, str] | None = None,
    read_only_workspace: bool = False,
    conversation_id: str | None = None,
) -> str:
    """Build a `sandbox-exec` profile. In SBPL the last matching rule wins."""
    resolved_home = home.resolve() if home.exists() else home
    writable = [config_dir, Path("/private/tmp"), Path("/private/var/folders")]
    if not read_only_workspace:
        writable.insert(0, workspace)
    lines = [
        "(version 1)",
        "(allow default)",
        "(deny file-write*)",
        "(allow file-write* "
        + " ".join(f"(subpath {_sbpl_string(p)})" for p in writable)
        + ' (literal "/dev/null") (literal "/dev/tty") (regex #"^/dev/fd/"))',
    ]

    ro_cfg_dirs: list[Path] = []
    for sub in _READONLY_CONFIG_DIRS:
        ro_cfg_dirs.extend(_resolve_guard_targets(config_dir, sub, is_dir=True))
    ro_cfg_files: list[Path] = []
    for fn in _READONLY_CONFIG_FILES:
        ro_cfg_files.extend(_resolve_guard_targets(config_dir, fn, is_dir=False))
    lines.append(
        "(deny file-write* "
        + " ".join(f"(subpath {_sbpl_string(p)})" for p in dict.fromkeys(ro_cfg_dirs))
        + " "
        + " ".join(f"(literal {_sbpl_string(p)})" for p in dict.fromkeys(ro_cfg_files))
        + ")"
    )

    hidden_dirs: list[Path] = list(_foreign_brain_dirs(config_dir, conversation_id))
    keychain_dirs: list[Path] = []
    project_parent_dirs: list[Path] = []
    project_dirs: list[Path] = []
    for base in (home, resolved_home):
        hidden_dirs.append(base / ".cache")
        hidden_dirs.append(base / "Library" / "Caches")
        for rel in _SEATBELT_KEYCHAIN_DIRS:
            keychain_dirs.append(base / rel)
            keychain_dirs.extend(_resolve_existing_dir(base, rel))
        for rel in _SEATBELT_PROJECT_PARENT_DIRS:
            project_parent_dirs.append(base / rel)
            project_parent_dirs.extend(_resolve_existing_dir(base, rel))
        project_dirs.append(base / _SEATBELT_PROJECTS_DIR)
        for resolved_cfg in _resolve_existing_dir(base, ".gemini/config"):
            project_dirs.append(resolved_cfg / "projects")
        project_dirs.extend(_resolve_existing_dir(base, _SEATBELT_PROJECTS_DIR))
        for rel in _HIDDEN_HOME_DIRS:
            if rel in _SEATBELT_KEYCHAIN_DIRS:
                continue
            cand = base / rel
            if cand != config_dir and cand not in config_dir.parents:
                hidden_dirs.append(cand)
            for resolved_dir in _resolve_existing_dir(base, rel):
                if resolved_dir != config_dir and resolved_dir not in config_dir.parents:
                    hidden_dirs.append(resolved_dir)
    for xdg_dir in _extra_xdg_hidden_dirs(env):
        hidden_dirs.append(xdg_dir)
    for protected_dir in _protected_plugin_dirs(workspace, home, data_dir=data_dir, env=env):
        hidden_dirs.append(protected_dir)

    hidden_files: list[Path] = []
    for base in (home, resolved_home):
        for rel in _HIDDEN_HOME_FILES:
            hidden_files.append(base / rel)
            for resolved_file in _resolve_existing_file(base, rel):
                hidden_files.append(resolved_file)
    for dotenv_file in _outside_dotenv_files(home, workspace):
        hidden_files.append(dotenv_file)
    for foreign_conv in _foreign_conversation_files(config_dir, conversation_id):
        hidden_files.append(foreign_conv)

    dedup_dirs = list(dict.fromkeys(hidden_dirs))
    dedup_files = list(dict.fromkeys(hidden_files))
    dedup_keychain_dirs = list(dict.fromkeys(keychain_dirs))
    dedup_project_parent_dirs = list(dict.fromkeys(project_parent_dirs))
    dedup_project_dirs = list(dict.fromkeys(project_dirs))
    lines.append(
        "(deny file-read* file-write* "
        + " ".join(f"(subpath {_sbpl_string(p)})" for p in dedup_dirs)
        + " "
        + " ".join(f"(literal {_sbpl_string(p)})" for p in dedup_files)
        + ")"
    )
    if dedup_keychain_dirs:
        # Allow macOS keychain read+write after `(deny file-write*)` and the hidden-path
        # deny rule so `agy` can read and refresh its keyring OAuth token (last rule wins).
        lines.append(
            "(allow file-read* file-write* "
            + " ".join(f"(subpath {_sbpl_string(p)})" for p in dedup_keychain_dirs)
            + ")"
        )
    if dedup_project_parent_dirs:
        # Allow metadata-only `stat` on `~/.gemini` and `~/.gemini/config` so Go's
        # `os.MkdirAll("~/.gemini/config/projects")` succeeds without exposing siblings.
        lines.append(
            "(allow file-read-metadata "
            + " ".join(f"(literal {_sbpl_string(p)})" for p in dedup_project_parent_dirs)
            + ")"
        )
    if dedup_project_dirs:
        # Allow read+write on `~/.gemini/config/projects` for `default-cli-project.json`
        # and `--new-project` descriptors, while keeping `outside-of-project.json` read-only.
        lines.append(
            "(allow file-read* file-write* "
            + " ".join(f"(subpath {_sbpl_string(p)})" for p in dedup_project_dirs)
            + ")"
        )
        readonly_project_files: list[Path] = []
        for proj_dir in dedup_project_dirs:
            for filename in _SEATBELT_READONLY_PROJECT_FILES:
                readonly_project_files.append(proj_dir / filename)
                readonly_project_files.extend(_resolve_existing_file(proj_dir, filename))
        dedup_readonly_project_files = list(dict.fromkeys(readonly_project_files))
        lines.append(
            "(deny file-write* "
            + " ".join(f"(literal {_sbpl_string(p)})" for p in dedup_readonly_project_files)
            + ")"
        )
    reopen = [workspace]
    if adc_path is not None:
        reopen.append(adc_path)
    if not read_only_workspace:
        lines.append(f"(allow file-write* (subpath {_sbpl_string(workspace)}))")
    lines.append("(allow file-read* " + " ".join(f"(subpath {_sbpl_string(p)})" for p in reopen) + ")")
    return "\n".join(lines)


def plan_worker_sandbox(
    *,
    workspace_dir: str | Path,
    config_dir: str | Path,
    env: Mapping[str, str] | None = None,
    adc_path: str | Path | None = None,
    readonly_paths: tuple[str | Path, ...] = (),
    data_dir: str | Path | None = None,
    read_only_workspace: bool = False,
    conversation_id: str | None = None,
    executable: str | Path | None = None,
) -> SandboxPlan:
    """Decide how to confine one `agy` worker.

    Args:
        workspace_dir: The job's isolated repo copy; the only writable project path.
        config_dir: `agy`'s state directory, which it must be able to write for runtime logs.
        env: Environment to read settings from (defaults to `os.environ` when None).
        adc_path: An Application Default Credentials file to keep readable (seat mode), or None.
        readonly_paths: Extra paths to keep readable, such as the folder holding `agy`.
        data_dir: Explicit plugin data directory holding `.hmac_key` and receipts, or None.
        read_only_workspace: Whether `workspace_dir` itself should be mounted read-only (`plan` mode).
        conversation_id: Active `agy` conversation ID to keep accessible inside `config_dir/conversations`.
        executable: Path to the `agy` binary being launched, used to prioritize keeping it exposed
            inside an ephemeral `bin/` mount (Linux) or pre-stage its `agentapi` shim (macOS).

    Returns:
        A `SandboxPlan` describing the launcher prefix and permission mode.

    Raises:
        WorkerSandboxError: If the policy is `required` and no backend works.
        ValueError: If `CC_AGY_WORKER_SANDBOX` has an unknown value.
    """
    mode = resolve_sandbox_mode(env)
    if mode == "off":
        return SandboxPlan(
            mode=mode,
            backend=None,
            skip_permissions=not read_only_workspace,
            warning="Worker sandbox is off (CC_AGY_WORKER_SANDBOX=off): `agy` can edit any file your account can.",
        )
    backend, launcher, reason = detect_sandbox_backend(env)
    if backend is None or launcher is None:
        if mode == "required":
            raise WorkerSandboxError(
                f"CC_AGY_WORKER_SANDBOX=required, but no OS sandbox is usable: {reason}. Install bubblewrap "
                "(Linux) or set CC_AGY_WORKER_SANDBOX=auto to run without permission skipping instead."
            )
        return SandboxPlan(
            mode=mode,
            backend=None,
            skip_permissions=False,
            warning=(
                f"No OS sandbox is usable ({reason}), so `agy` runs without --dangerously-skip-permissions. "
                "Actions that need approval come back as denied_actions."
            ),
        )

    workspace = Path(workspace_dir).resolve()
    config = Path(config_dir).expanduser().resolve()
    config.mkdir(parents=True, exist_ok=True)
    home = Path(_setting(env, "HOME") or Path.home()).expanduser()
    resolved_data_dir = Path(data_dir).expanduser().resolve() if data_dir else None
    enclosing = _enclosing_workspace_targets(
        workspace, config_dir=config, home=home, data_dir=resolved_data_dir, env=env
    )
    skip_permissions = not read_only_workspace
    plan_warnings: list[str] = []
    if enclosing:
        skip_permissions = False
        _record_incomplete_confinement(
            mode,
            backend,
            f"workspace {workspace} encloses {', '.join(enclosing)}, so mounting it would "
            "expose enclosed paths inside the workspace",
            plan_warnings,
        )
    if backend == BACKEND_BWRAP:
        sym_guards = _symlinked_config_guards(config)
        if sym_guards:
            skip_permissions = False
            _record_incomplete_confinement(
                mode,
                backend,
                f"guarded path(s) in {config} are symlinks ({', '.join(sym_guards)}) and "
                "cannot be locked against replacement inside bwrap",
                plan_warnings,
            )
    adc = Path(adc_path).resolve() if adc_path else None
    raw_executable = os.path.expanduser(os.fspath(executable)) if executable else None
    if backend == BACKEND_BWRAP:
        prefix, bwrap_warnings = _build_bwrap_prefix_with_warnings(
            launcher,
            workspace=workspace,
            config_dir=config,
            home=home,
            adc_path=adc,
            readonly_paths=tuple(Path(p).resolve() for p in readonly_paths),
            data_dir=resolved_data_dir,
            env=env,
            read_only_workspace=read_only_workspace,
            conversation_id=conversation_id,
            executable=raw_executable,
        )
        plan_warnings.extend(bwrap_warnings)
    else:
        if home.is_dir():
            with contextlib.suppress(OSError):
                (home / ".gemini" / "config" / "projects").mkdir(parents=True, exist_ok=True)
        if raw_executable is not None:
            shim_warning = _prestage_agentapi_shim(config, raw_executable)
            if shim_warning:
                plan_warnings.append(shim_warning)
        profile = build_seatbelt_profile(
            workspace=workspace,
            config_dir=config,
            home=home,
            adc_path=adc,
            data_dir=resolved_data_dir,
            env=env,
            read_only_workspace=read_only_workspace,
            conversation_id=conversation_id,
        )
        prefix = [launcher, "-p", profile]
    return SandboxPlan(
        mode=mode,
        backend=backend,
        skip_permissions=skip_permissions,
        command_prefix=tuple(prefix),
        warning=" ".join(plan_warnings) if plan_warnings else None,
    )


def git_guard_environment() -> dict[str, str]:
    """Git settings for worker subprocesses (defense in depth alongside OS credential/helper masking).

    Local operations (commit, diff, log, fetching from a path on disk) keep working.
    """
    entries: list[tuple[str, str]] = [
        ("credential.helper", ""),
        ("core.askPass", ""),
        ("core.sshCommand", "false"),
        ("protocol.allow", "never"),
        ("protocol.file.allow", "always"),
    ]
    entries += [(f"url.{_BLOCKED_PUSH_SCHEME}.pushInsteadOf", prefix) for prefix in _PUSH_BLOCK_PREFIXES]
    out = {"GIT_TERMINAL_PROMPT": "0", "GIT_CONFIG_COUNT": str(len(entries))}
    for idx, (key, value) in enumerate(entries):
        out[f"GIT_CONFIG_KEY_{idx}"] = key
        out[f"GIT_CONFIG_VALUE_{idx}"] = value
    return out


_SANDBOX_REMEDIATION = (
    "Install bubblewrap (`bwrap`) on Linux or use macOS `sandbox-exec`, or set CC_AGY_WORKER_SANDBOX=auto."
)


def inspect_worker_sandbox(
    env: Mapping[str, str] | None = None,
    *,
    config_dir: str | Path | None = None,
) -> dict[str, Any]:
    """Summarize the worker sandbox for `doctor` (runs the cached launcher probe, never `agy`)."""
    try:
        mode = resolve_sandbox_mode(env)
    except ValueError as exc:
        return {
            "ok": False,
            "active": False,
            "mode": None,
            "backend": None,
            "launcher": None,
            "reason": str(exc),
            "error": str(exc),
        }
    if mode == "off":
        return {
            "ok": True,
            "active": False,
            "mode": "off",
            "backend": None,
            "launcher": None,
            "reason": "disabled by configuration",
            "error": None,
        }
    backend, launcher, reason = detect_sandbox_backend(env)
    err = (
        f"CC_AGY_WORKER_SANDBOX=required, and no OS sandbox is available ({reason}). {_SANDBOX_REMEDIATION}"
        if (backend is None and mode == "required")
        else None
    )
    ok = backend is not None or mode == "auto"
    active = backend is not None
    warning: str | None = None
    if backend == BACKEND_BWRAP and config_dir is not None:
        sym_guards: tuple[str, ...] = ()
        with contextlib.suppress(OSError, RuntimeError):
            cfg_path = Path(config_dir).expanduser().resolve()
            if cfg_path.is_dir():
                sym_guards = _symlinked_config_guards(cfg_path)
        if sym_guards:
            detail = (
                f"guarded path(s) in {cfg_path} are symlinks ({', '.join(sym_guards)}) and "
                "cannot be locked against replacement inside bwrap"
            )
            reason = detail
            if mode == "required":
                ok = False
                active = False
                err = f"CC_AGY_WORKER_SANDBOX=required, but {detail}."
            else:
                warning = f"{detail}; bwrap stays active without --dangerously-skip-permissions."
    return {
        "ok": ok,
        "active": active,
        "mode": mode,
        "backend": backend,
        "launcher": launcher,
        "reason": reason or None,
        "error": err,
        **({"warning": warning} if warning else {}),
    }


def clear_probe_cache() -> None:
    """Drop cached launcher probe results (used by tests)."""
    with _PROBE_LOCK:
        _PROBE_CACHE.clear()

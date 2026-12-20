"""Standalone Antigravity CLI (`agy`) runtime adapter for Gemini Enterprise seats.

The Gemini Enterprise OAuth endpoint rejects Antigravity SDK requests
(`The Antigravity SDK is not available on an enterprise account`), while
permitting the standalone CLI (`Antigravity CLI` / `agy`). This module
discovers or bootstraps the external `agy` binary (skipping Google-internal
`jetski` builds), inspects local OAuth readiness without echoing tokens, maps
`agy` headless JSON / `stream-json` envelopes and token usage to Vertex/GenAI
accounting without double-counting thinking or cached tokens, and runs
cancelled-cleanly subprocesses for workers, single-shot Q&A, and batch writers.
"""

from __future__ import annotations

from collections import OrderedDict
import contextlib
import json
import os
import sys
from pathlib import Path
import queue
import re
import secrets
import shlex
import shutil
import signal
import subprocess
import tempfile
import threading
import time
from typing import Any, Callable, Mapping, Sequence

DEFAULT_PLUGIN_ROOT = Path(__file__).resolve().parent.parent
MANAGED_CLI_BIN_NAME = "agy.exe" if os.name == "nt" else "agy"

_USAGE_KEYS = (
    "prompt_token_count",
    "cached_content_token_count",
    "candidates_token_count",
    "thoughts_token_count",
    "total_token_count",
)

_SCRUBBED_SUBPROCESS_ENV_KEYS = frozenset(
    {
        "ANTHROPIC_API_KEY",
        "ANTHROPIC_AUTH_TOKEN",
        "OPENAI_API_KEY",
        "GEMINI_API_KEY",
        "GOOGLE_API_KEY",
        "GOOGLE_GENAI_USE_VERTEXAI",
        "GOOGLE_APPLICATION_CREDENTIALS",
        "GOOGLE_VERTEX_BASE_URL",
        "GOOGLE_GEMINI_BASE_URL",
        "CC_AGY_GEMINI_BASE_URL",
        "CC_AGY_VERTEX_BASE_URL_TOKEN",
        "CC_AGY_BIFROST_VIRTUAL_KEY",
        "GOOGLE_CLOUD_PROJECT",
        "GCLOUD_PROJECT",
        "VERTEX_PROJECT",
        "CLOUD_ML_PROJECT_ID",
        "GOOGLE_CLOUD_QUOTA_PROJECT",
        "CLOUDSDK_AUTH_ACCESS_TOKEN",
        "GITHUB_TOKEN",
        "GH_TOKEN",
        "AWS_SECRET_ACCESS_KEY",
        "AWS_SESSION_TOKEN",
        "AZURE_OPENAI_API_KEY",
        "CLAUDE_CODE_OAUTH_TOKEN",
        "AGY_USE_BAIC_FETCH_CONFIG",
        "AGY_LLM_GATEWAY_URL",
        "AGY_LLM_GATEWAY_API_KEY",
        "AGY_ADC_AUTH",
        "BAICODE_USER_TIER",
        "BIFROST_VK_AGY",
        "BIFROST_VK_DEFAULT",
        "BIFROST_POLICY_USER",
        "BIFROST_POLICY_PASSWORD",
        "SSH_AUTH_SOCK",
        "SSH_AGENT_PID",
        "SSH_ASKPASS",
        "SUDO_ASKPASS",
        "GPG_AGENT_INFO",
        "GIT_ASKPASS",
        "GIT_SSH",
        "GIT_SSH_COMMAND",
        "GIT_CONFIG_PARAMETERS",
        "GIT_CONFIG_COUNT",
        "GIT_CONFIG_GLOBAL",
        "GIT_TERMINAL_PROMPT",
        "KUBECONFIG",
        "DOCKER_AUTH_CONFIG",
        "PGPASSWORD",
        "MYSQL_PWD",
        "REDISCLI_AUTH",
        "VAULT_TOKEN",
        "NPM_TOKEN",
        "HF_TOKEN",
        "HUGGING_FACE_HUB_TOKEN",
        "GITLAB_TOKEN",
        "BITBUCKET_TOKEN",
        "SLACK_TOKEN",
        "SLACK_BOT_TOKEN",
    }
)
# Prefixes of variables that carry git config overrides (credential helpers, URL rewrites).
_SCRUBBED_SUBPROCESS_ENV_PREFIXES = ("CC_AGY_", "CLAUDE_PLUGIN_", "GIT_CONFIG_KEY_", "GIT_CONFIG_VALUE_")
# Marker every plugin-spawned agy child gets; scripts/hook_adapter.py then skips the
# orchestrator guards so strict mode never polices the worker's own tool calls.
WORKER_ENV_MARKER = "CC_AGY_IN_WORKER"
_SCRUBBED_SECRET_ENV_RE = re.compile(
    r"(?:^|_)(?:TOKEN|SECRET|PASSWORD|PASSWD|API_KEY|APIKEY|CREDENTIAL|CREDENTIALS|PRIVATE_KEY|AUTH_CONFIG)(?:$|_)",
    re.IGNORECASE,
)
_ALLOWED_SECRET_ENV_KEYS = frozenset({"ANTIGRAVITY_OAUTH_TOKEN"})

# Gemini Enterprise seat tiers `agy` accepts in `BAICODE_USER_TIER` for Developer tools metrics.
ENTERPRISE_USER_TIERS: frozenset[str] = frozenset({"gcp-ge-plus-tier", "gcp-ge-standard-tier"})
KNOWN_CONSUMER_USER_TIERS: frozenset[str] = frozenset(
    {
        "free-tier",
        "standard-tier",
        "legacy-tier",
        "g1-pro-tier",
        "g1-ultra-tier",
        "consumer",
        "personal",
        "individual",
        "trial",
    }
)
ENTERPRISE_LOCATIONS: frozenset[str] = frozenset({"global", "us", "eu"})
DEFAULT_ENTERPRISE_LOCATION = "global"
_HUMAN_ADC_TYPE = "authorized_user"


_ENTERPRISE_TIER_WORD_RE = re.compile(r"(?:^|[-_\s])enterprise(?:$|[-_\s])")
_NEGATED_ENTERPRISE_TIER_RE = re.compile(r"(?:^|[-_\s])(?:non|not|no)[-_\s]*enterprise(?:$|[-_\s])")


def is_enterprise_tier_id(tier_id: Any) -> bool:
    """Return True when `tier_id` identifies a licensed Gemini Enterprise tier."""
    if not isinstance(tier_id, str):
        return False
    tier_l = tier_id.strip().lower()
    if not tier_l or _NEGATED_ENTERPRISE_TIER_RE.search(tier_l):
        return False
    return bool(
        tier_l in ENTERPRISE_USER_TIERS
        or tier_l.startswith("gcp-ge-")
        or tier_l.startswith("gcp-enterprise")
        or _ENTERPRISE_TIER_WORD_RE.search(tier_l)
    )


def is_consumer_tier_id(tier_id: Any) -> bool:
    """Return True when `tier_id` identifies a personal/consumer Google AI tier."""
    if not isinstance(tier_id, str):
        return False
    tier_l = tier_id.strip().lower()
    if not tier_l or is_enterprise_tier_id(tier_l):
        return False
    return tier_l in KNOWN_CONSUMER_USER_TIERS

_EFFORT_SUFFIXES = frozenset({"low", "medium", "high", "xhigh", "max"})

_THINKING_TO_EFFORT: dict[str, str] = {
    "ZERO": "low",
    "MINIMAL": "low",
    "LOW": "low",
    "MEDIUM": "medium",
    "HIGH": "high",
    "EXTRA_HIGH": "xhigh",
    "XHIGH": "xhigh",
    "MAX": "max",
}

_BINARY_PROBE_LOCK = threading.Lock()
_BINARY_PROBE_CACHE: dict[tuple[str, int, int], tuple[bool, str]] = {}
_BINARY_CAPS_CACHE: dict[tuple[str, int, int], frozenset[str]] = {}
_MINIMAL_AGENT_REJECT_TTL_SECONDS = 900.0
_MINIMAL_AGENT_REJECT_MAX_ENTRIES = 64
_MINIMAL_AGENT_REJECTED_UNTIL: dict[tuple[str, int, int, str], float] = {}

_MODEL_FALLBACK_LOCK = threading.Lock()
_MODEL_FALLBACK_CACHE: dict[tuple[str, str, str, str], str] = {}

# Minimum supported external `agy` CLI version. Earlier builds silently ignore
# `--model`/`--effort` in headless print mode and execute `/`-prefixed prompts
# as slash commands instead of prompt text.
MIN_SUPPORTED_AGY_CLI_VERSION = "1.1.12"
_MIN_SUPPORTED_AGY_CLI_VERSION_TUPLE = (1, 1, 12)
# `excludeDefaultComponents: true` shipped in `agy` 1.2.1, headless discovery
# of workspace `.agents/agents/` custom agents was fixed in `agy` 1.2.11, and
# `agy` 1.3.4 stopped silently running the default agent when `--agent` fails.
_MIN_MINIMAL_AGENT_VERSION_TUPLE = (1, 3, 4)
# Canonical file-read tool name `read_file` is verified on `agy` 1.5.31+;
# older builds in `[1.3.4, 1.5.31)` use `view_file`.
_READ_FILE_TOOL_VERSION_TUPLE = (1, 5, 31)
_AGY_SEMVER_RE = re.compile(r"^v?(\d+)\.(\d+)(?:\.(\d+))?")
_AGY_VERSION_LINE_RE = re.compile(
    r"^(?:(?:agy|antigravity(?:[\s-]+cli)?)\s+)?(?:version\s+)?"
    r"v?([0-9]+\.[0-9]+(?:\.[0-9A-Za-z._-]+)?)\b",
    re.IGNORECASE,
)
_AGY_SETTINGS_FLAG_RE = re.compile(r"(?:^|\s)--settings(?:\s|=|$)")
_AGY_AGENT_FLAG_RE = re.compile(r"(?:^|\s)--agent(?:\s|=|$)")
_ASK_MINIMAL_AGENT_NAME = "cc-agy-plugin-ask"
_ASK_MINIMAL_MEDIA_AGENT_NAME = "cc-agy-plugin-ask-media"

# Ephemeral `--settings` deny lists applied whenever `agy --help` advertises
# `--settings` (introduced in `agy` 1.5.8). Covers all 8 `agy` permission
# actions (`command`, `unsandboxed`, `read_file`,
# `write_file`, `read_url`, `execute_url`, `download_url`, `mcp`). Clearing
# `"allow": []` prevents saved global `settings.json` allowlists from leaking,
# while setting `"toolPermission"` to `"request-review"` (when workspace reads
# are allowed) or `"strict"` (when toolless) overrides any saved
# `"always-proceed"` without turning workspace `read_file` into a soft-denied
# prompt.
_AGY_READ_ONLY_DENY_RULES = (
    "write_file(*)",
    "command(*)",
    "unsandboxed(*)",
    "mcp(*)",
    "read_url(*)",
    "execute_url(*)",
    "download_url(*)",
)
_AGY_NO_TOOLS_DENY_RULES = (
    "read_file(*)",
    *_AGY_READ_ONLY_DENY_RULES,
)


def parse_agy_version_tuple(version: str | None) -> tuple[int, int, int] | None:
    """Parse a leading semver triple from an `agy` version string.

    Args:
        version: Version string such as `"1.5.18"` or `"v1.1.12-beta.1"`, or
            `None`.

    Returns:
        `(major, minor, patch)` integer tuple, or `None` if `version` is empty
        or does not start with a numeric major.minor version.
    """
    if not isinstance(version, str):
        return None
    match = _AGY_SEMVER_RE.match(version.strip())
    if not match:
        return None
    return (int(match.group(1)), int(match.group(2)), int(match.group(3) or 0))


def is_agy_version_below_floor(
    version: str | None,
    floor: tuple[int, int, int] = _MIN_SUPPORTED_AGY_CLI_VERSION_TUPLE,
) -> bool:
    """Return True only when `version` parses as a semver strictly below `floor`."""
    parsed = parse_agy_version_tuple(version)
    return parsed is not None and parsed < floor


def format_agy_version_floor_error(
    agy_bin: str | Path,
    detected_version: str,
) -> tuple[str, str]:
    """Return `(error, remediation)` for an outdated `agy` CLI binary."""
    error = (
        f"Installed Antigravity CLI (`{agy_bin}`) has version {detected_version!r}, "
        f"which is below the minimum supported version {MIN_SUPPORTED_AGY_CLI_VERSION!r} "
        "(older builds silently ignore `--model`/`--effort` in headless mode and "
        "treat `/`-prefixed prompts as slash commands)."
    )
    remediation = (
        "Run `agy update` (or `python3 -m server.install --install-agy-cli`) "
        f"to upgrade to {MIN_SUPPORTED_AGY_CLI_VERSION} or newer."
    )
    return error, remediation


def _build_ephemeral_settings_json(*, allow_read_file: bool) -> str:
    """Return compact JSON for `agy --settings` enforcing read-only or toolless mode."""
    deny_rules = _AGY_READ_ONLY_DENY_RULES if allow_read_file else _AGY_NO_TOOLS_DENY_RULES
    # Upstream `PermissionGrantsFor` puts `read_file(/)` in Effective.Ask under
    # `"strict"` (which headless print mode soft-denies), while `"request-review"`
    # keeps DefaultAllow workspace `read_file` and still overrides `"always-proceed"`.
    tool_permission = "request-review" if allow_read_file else "strict"
    return json.dumps(
        {
            "toolPermission": tool_permission,
            "permissions": {"allow": [], "deny": list(deny_rules)},
        },
        separators=(",", ":"),
    )


def _compute_print_timeout_and_watchdog(timeout_seconds: float) -> tuple[str, float]:
    """Compute `(agy_print_timeout_arg, parent_watchdog_seconds)`.

    Passes the requested budget directly to `agy --print-timeout` and adds a
    bounded grace buffer to the parent watchdog so `agy` can finish startup,
    run `cleanupBackgroundTasks`, and flush its terminal result frame
    (`conversation_id`, `usage`, `finished_reason`) before the parent kills the
    process tree.
    """
    timeout_sec = max(0.05, float(timeout_seconds))
    if timeout_sec < 1.0:
        print_timeout_arg = f"{max(50, int(round(timeout_sec * 1000)))}ms"
        grace_sec = max(0.05, timeout_sec * 0.15)
    else:
        if abs(timeout_sec - round(timeout_sec)) < 1e-6:
            print_timeout_arg = f"{int(round(timeout_sec))}s"
        else:
            print_timeout_arg = f"{timeout_sec:.3f}".rstrip("0").rstrip(".") + "s"
        grace_sec = min(5.0, max(1.0, timeout_sec * 0.15))
    return print_timeout_arg, timeout_sec + grace_sec


def _extract_finished_reason(
    payload: Mapping[str, Any] | None,
    outer_event: Mapping[str, Any] | None = None,
) -> tuple[str, str | None]:
    """Extract normalized `finished_reason` from an `agy` result envelope.

    Args:
        payload: Primary result dictionary (or `None`).
        outer_event: Optional enclosing stream-json `result` event dict checked
            when `payload` does not carry `finished_reason`.

    Returns:
        `(reason, malformed_error)` where `reason` is lowercase non-empty only
        when the turn ended abnormally (e.g. `"print_timeout"`, `"interrupted"`),
        and `malformed_error` is non-None when `finished_reason` is not a string.
    """
    raw: Any = None
    has_key = False
    for source_map in (payload, outer_event):
        if isinstance(source_map, Mapping) and "finished_reason" in source_map:
            raw = source_map["finished_reason"]
            has_key = True
            if raw is not None:
                break
    if not has_key or raw is None:
        return "", None
    if not isinstance(raw, str):
        return "", "Antigravity CLI returned malformed finished_reason; expected a string."
    return raw.strip().lower(), None

class _BoundedLedger(OrderedDict):
    """Mapping that keeps only the `max_entries` most recently used keys."""

    def __init__(self, max_entries: int) -> None:
        super().__init__()
        self._max_entries = max_entries

    def __setitem__(self, key: Any, value: Any) -> None:
        super().__setitem__(key, value)
        self.move_to_end(key)
        while len(self) > self._max_entries:
            self.popitem(last=False)

    def get(self, key: Any, default: Any = None) -> Any:
        if key not in self:
            return default
        self.move_to_end(key)
        return super().__getitem__(key)


_CONV_LEDGER_LOCK = threading.Lock()
_CONVERSATION_USAGE_LEDGER: _BoundedLedger = _BoundedLedger(max_entries=512)
_MIN_ATTEMPT_SECONDS = 1.0

_AUTH_FAILED_MARKER_NAME = "cc-agy-auth-failed"
_AUTH_STATE_LOCK = threading.Lock()
_LAST_AUTH_FINGERPRINTS: dict[
    str,
    tuple[tuple[int, int, int] | None, tuple[int, int, int] | None, tuple[int, int, int] | None],
] = {}

_QUOTA_OR_TRANSIENT_PATTERNS = (
    "429",
    "resource_exhausted",
    "quota exhausted",
    "quota exceeded",
    "rate limit",
    "too many requests",
    "overloaded",
    "503",
    "service unavailable",
)

_THIRD_PARTY_AUTH_HOST_RE = re.compile(
    r"\b(?:[a-z0-9-]+\.)?(?:github\.com|npmjs\.org|pypi\.org|gitlab\.com|bitbucket\.org|docker\.io|amazonaws\.com|yarnpkg\.com|crates\.io|rubygems\.org)\b",
    re.IGNORECASE,
)

_EXPLICIT_HTTP_URL_HOST_RE = re.compile(
    r"https?://(?:[^/\s@]+@)?(\[[0-9a-f:]+\]|[a-z0-9._-]+)",
    re.IGNORECASE,
)
_GOOGLE_URL_HOST_SUFFIXES = ("google.com", "googleapis.com", "googleusercontent.com", "gstatic.com")

_GOOGLE_AUTH_HOST_OR_EXPLICIT_RE = re.compile(
    r"\b(?:googleapis\.com|cloudcode|antigravity|sign in with google|incomplete gcp onboarding)\b",
    re.IGNORECASE,
)

_POLICY_OR_IAM_DENIAL_PATTERNS = (
    "vpc service controls",
    "vpc-sc",
    "vpc_sc",
    "accessnotconfigured",
    "access_not_configured",
    "service_disabled",
    "permission_denied",
    "permissiondenied",
    "caller does not have permission",
    "iam permission",
)

_NON_AGY_TOOL_AUTH_PATTERNS = (
    "npm err!",
    "fatal: unable to access ",
    "fatal: authentication failed for 'http",
)

_OAUTH_CREDENTIAL_REJECTED_PATTERNS = (
    "not logged in",
    "not authenticated",
    "unauthenticated",
    "authentication required",
    "authentication failed",
    "silent auth failed",
    "login required",
    "please sign in",
    "sign in with google",
    "invalid oauth",
    "expired oauth",
    "missing oauth",
    "invalid_grant",
    "invalid_token",
    "token has been expired or revoked",
    "token expired",
    "expired or revoked",
    "credentials missing",
    "no stored credentials",
    "credentials are invalid",
    "incomplete gcp onboarding",
    "reauthentication required",
    "missing required authentication credential",
    "antigravity sdk is not available on an enterprise account",
)

_AUTH_ERROR_PATTERNS = _OAUTH_CREDENTIAL_REJECTED_PATTERNS

_AUTH_CONTEXT_HTTP_RE = re.compile(
    r"(?:googleapis\.com|cloudcode|antigravity|oauth|unauthenticated)"
    r"[^\n]{0,120}\b(?:401|403|unauthorized)\b"
    r"|\b(?:401|403|unauthorized)\b[^\n]{0,120}"
    r"(?:googleapis\.com|cloudcode|antigravity|oauth|sign[- ]in)"
    r"|(?:http(?:/\d(?:\.\d)?)?|status(?:\s+code)?|error(?:\s+code)?)\s*[:=]?\s*(?:401|403)\b"
    r"|\b(?:401\s+unauthorized|403\s+forbidden)\b",
    re.IGNORECASE,
)

_OAUTH_REJECTED_HTTP_401_RE = re.compile(
    r"(?:googleapis\.com|cloudcode|antigravity|oauth)[^\n]{0,120}\b401\b"
    r"|\b401\b[^\n]{0,120}(?:googleapis\.com|cloudcode|antigravity|oauth)"
    r"|\boauth\b[^\n]{0,80}\bunauthorized\b"
    r"|\bunauthorized\b[^\n]{0,80}\boauth\b",
    re.IGNORECASE,
)


def _clean_env_str(env: Mapping[str, str], *keys: str) -> str:
    for key in keys:
        val = env.get(key)
        if val is None:
            continue
        cleaned = str(val).strip()
        if cleaned and not cleaned.startswith("${"):
            return cleaned
    return ""


def _env_flag(name: str, env: Mapping[str, str]) -> bool | None:
    raw = _clean_env_str(env, name).lower()
    if not raw:
        return None
    if raw in ("1", "true", "yes", "on"):
        return True
    if raw in ("0", "false", "no", "off"):
        return False
    return None


def _home_dir(env: Mapping[str, str]) -> Path:
    explicit_home = _clean_env_str(env, "HOME", "USERPROFILE")
    if explicit_home:
        return Path(explicit_home).expanduser()
    return Path.home()


def _resolve_agy_signin_script(env: Mapping[str, str] | None = None) -> Path:
    """Return a runnable path to `scripts/agy_signin.sh`, honoring `XDG_DATA_HOME`."""
    source = env if env is not None else os.environ
    xdg_data = _clean_env_str(source, "XDG_DATA_HOME")
    data_home = Path(xdg_data).expanduser() if xdg_data else (_home_dir(source) / ".local" / "share")
    installed_script = data_home / "cc-agy-plugin" / "current" / "scripts" / "agy_signin.sh"
    if installed_script.is_file():
        return installed_script
    return DEFAULT_PLUGIN_ROOT / "scripts" / "agy_signin.sh"


def _terminal_signin_fallback(env: Mapping[str, str] | None = None, *, force: bool = False) -> str:
    """Return host-neutral terminal sign-in guidance pointing at the resolved `agy_signin.sh`."""
    script_path = _resolve_agy_signin_script(env)
    flag = " --force" if force else ""
    return f"(or run `bash {shlex.quote(str(script_path))}{flag}` in a terminal)"


def managed_agy_bin_dir(env: Mapping[str, str] | None = None) -> Path:
    """Return the per-user managed directory where `install_agy_cli.sh` places `agy`."""
    source = env if env is not None else os.environ
    explicit = _clean_env_str(source, "CC_AGY_CLI_INSTALL_DIR")
    if explicit:
        return Path(explicit).expanduser()
    home = _home_dir(source)
    if os.name == "nt":
        local_app = _clean_env_str(source, "LOCALAPPDATA")
        base = Path(local_app).expanduser() if local_app else (home / "AppData" / "Local")
        return base / "cc-agy-plugin" / "bin"
    xdg_data = _clean_env_str(source, "XDG_DATA_HOME")
    base = Path(xdg_data).expanduser() if xdg_data else (home / ".local" / "share")
    return base / "cc-agy-plugin" / "bin"


def agy_cli_config_dir(env: Mapping[str, str] | None = None) -> Path:
    """Return the active `agy` CLI state directory (`~/.gemini/antigravity-cli`)."""
    source = env if env is not None else os.environ
    explicit = _clean_env_str(source, "CC_AGY_CLI_CONFIG_DIR")
    if explicit:
        return Path(explicit).expanduser()
    home = _home_dir(source)
    default_dir = home / ".gemini" / "antigravity-cli"
    if os.name == "nt" and not default_dir.exists():
        for win_var in ("APPDATA", "LOCALAPPDATA"):
            win_base = _clean_env_str(source, win_var)
            if win_base:
                cand = Path(win_base).expanduser() / "antigravity-cli"
                if cand.exists():
                    return cand
    return default_dir


def is_external_agy_binary(
    path: str | Path,
    env: Mapping[str, str] | None = None,
) -> tuple[bool, str]:
    """Verify `path` is a runnable external `agy` CLI and not an internal `jetski` build."""
    cand = Path(path).expanduser()
    if not (cand.is_file() and os.access(cand, os.X_OK)):
        return False, "not_executable"
    try:
        resolved = cand.resolve()
        st = resolved.stat()
    except OSError as exc:
        return False, f"stat_error:{exc}"

    cache_key = (str(resolved), st.st_mtime_ns, st.st_size)
    with _BINARY_PROBE_LOCK:
        cached = _BINARY_PROBE_CACHE.get(cache_key)
    if cached is not None:
        return cached

    probe_env = build_agy_subprocess_env(env)
    try:
        proc = subprocess.run(
            [str(cand), "--help"],
            cwd=tempfile.gettempdir(),
            stdin=subprocess.DEVNULL,
            capture_output=True,
            text=True,
            check=False,
            timeout=5,
            env=probe_env,
        )
    except (OSError, subprocess.SubprocessError) as exc:
        verdict = (False, f"probe_failed:{exc}")
        with _BINARY_PROBE_LOCK:
            _BINARY_PROBE_CACHE[cache_key] = verdict
            _BINARY_CAPS_CACHE[cache_key] = frozenset()
        return verdict

    combined = f"{proc.stdout or ''}\n{proc.stderr or ''}"
    cap_set: set[str] = set()
    if _AGY_SETTINGS_FLAG_RE.search(combined):
        cap_set.add("--settings")
    if _AGY_AGENT_FLAG_RE.search(combined):
        cap_set.add("--agent")
    caps: frozenset[str] = frozenset(cap_set)
    if "--is_google_internal" in combined or "--use_stubby_auth" in combined:
        verdict = (False, "internal_jetski_binary")
    elif proc.returncode != 0:
        verdict = (False, f"exit_{proc.returncode}")
    elif "--output-format" not in combined:
        verdict = (False, "missing_output_format_flag")
    else:
        verdict = (True, "ok")

    with _BINARY_PROBE_LOCK:
        _BINARY_PROBE_CACHE[cache_key] = verdict
        _BINARY_CAPS_CACHE[cache_key] = caps if verdict[0] else frozenset()
    return verdict


def _supports_agy_help_flag(
    agy_bin: str | Path | None,
    flag: str,
    env: Mapping[str, str] | None = None,
) -> bool:
    """Return True when `agy_bin --help` advertises `flag`, cached by file stat."""
    if not agy_bin:
        return False
    cand = Path(agy_bin).expanduser()
    try:
        resolved = cand.resolve()
        st = resolved.stat()
    except OSError:
        return False
    cache_key = (str(resolved), st.st_mtime_ns, st.st_size)
    with _BINARY_PROBE_LOCK:
        if cache_key in _BINARY_PROBE_CACHE and cache_key in _BINARY_CAPS_CACHE:
            return bool(_BINARY_PROBE_CACHE[cache_key][0]) and flag in _BINARY_CAPS_CACHE[cache_key]
    ok, _ = is_external_agy_binary(cand, env=env)
    if not ok:
        return False
    with _BINARY_PROBE_LOCK:
        return flag in _BINARY_CAPS_CACHE.get(cache_key, frozenset())


def supports_agy_settings_flag(
    agy_bin: str | Path | None,
    env: Mapping[str, str] | None = None,
) -> bool:
    """Return True when `agy_bin --help` advertises the ephemeral `--settings` flag."""
    return _supports_agy_help_flag(agy_bin, "--settings", env=env)


def supports_agy_minimal_agent(
    agy_bin: str | Path | None,
    env: Mapping[str, str] | None = None,
) -> bool:
    """Return True when `agy_bin` supports `--agent` and is version 1.3.4 or newer."""
    if not _supports_agy_help_flag(agy_bin, "--agent", env=env):
        return False
    parsed = parse_agy_version_tuple(probe_agy_cli_version(agy_bin, env=env))
    return parsed is not None and parsed >= _MIN_MINIMAL_AGENT_VERSION_TUPLE


def _minimal_agent_reject_key(
    agy_bin: str | Path | None,
    env: Mapping[str, str] | None = None,
) -> tuple[str, int, int, str] | None:
    if not agy_bin:
        return None
    try:
        resolved = Path(agy_bin).expanduser().resolve()
        st = resolved.stat()
    except OSError:
        return None
    cfg_dir = os.path.abspath(os.path.expanduser(str(agy_cli_config_dir(env))))
    return (str(resolved), st.st_mtime_ns, st.st_size, cfg_dir)


def _is_minimal_agent_rejected(
    agy_bin: str | Path | None,
    env: Mapping[str, str] | None = None,
) -> bool:
    """Return True while a recent zero-turn rejection of the minimal agent is cached."""
    key = _minimal_agent_reject_key(agy_bin, env=env)
    if key is None:
        return False
    now = time.monotonic()
    with _BINARY_PROBE_LOCK:
        until = _MINIMAL_AGENT_REJECTED_UNTIL.get(key)
        if until is None:
            return False
        if until <= now:
            _MINIMAL_AGENT_REJECTED_UNTIL.pop(key, None)
            return False
        return True


def _note_minimal_agent_rejected(
    agy_bin: str | Path | None,
    env: Mapping[str, str] | None = None,
) -> None:
    """Cache a zero-turn minimal-agent rejection for `(agy_bin, config_dir)` with a bounded TTL."""
    key = _minimal_agent_reject_key(agy_bin, env=env)
    if key is None:
        return
    now = time.monotonic()
    with _BINARY_PROBE_LOCK:
        expired = [k for k, until in _MINIMAL_AGENT_REJECTED_UNTIL.items() if until <= now]
        for k in expired:
            _MINIMAL_AGENT_REJECTED_UNTIL.pop(k, None)
        while len(_MINIMAL_AGENT_REJECTED_UNTIL) >= _MINIMAL_AGENT_REJECT_MAX_ENTRIES and key not in _MINIMAL_AGENT_REJECTED_UNTIL:
            oldest = min(_MINIMAL_AGENT_REJECTED_UNTIL, key=_MINIMAL_AGENT_REJECTED_UNTIL.__getitem__)
            _MINIMAL_AGENT_REJECTED_UNTIL.pop(oldest, None)
        _MINIMAL_AGENT_REJECTED_UNTIL[key] = now + _MINIMAL_AGENT_REJECT_TTL_SECONDS


_VERSION_PROBE_CACHE: dict[tuple[str, int, int], str | None] = {}


def _read_installed_agy_version_offline(
    agy_bin: str | Path | None,
    env: Mapping[str, str] | None = None,
) -> str | None:
    """Read installed `agy` version from adjacent manifest metadata or cache without spawning `agy`."""
    del env
    if not agy_bin:
        return None
    cand_bin = Path(agy_bin).expanduser()
    bin_mtime_ns: int | None = None
    candidates: list[Path] = [cand_bin.parent / "agy.manifest.json"]
    try:
        resolved = cand_bin.resolve()
        st = resolved.stat()
        bin_mtime_ns = st.st_mtime_ns
        cache_key = (str(resolved), st.st_mtime_ns, st.st_size)
        with _BINARY_PROBE_LOCK:
            cached_ver = _VERSION_PROBE_CACHE.get(cache_key)
        if cached_ver:
            return cached_ver
        resolved_manifest = resolved.parent / "agy.manifest.json"
        if resolved_manifest not in candidates:
            candidates.append(resolved_manifest)
    except OSError:
        pass
    for cand in candidates:
        try:
            if not cand.is_file():
                continue
            cand_st = cand.stat()
            if cand_st.st_size <= 2:
                continue
            # If the binary was replaced in place (for example via `agy update`)
            # after the installer wrote `agy.manifest.json`, ignore the stale
            # manifest rather than pinning the user to an outdated version.
            if bin_mtime_ns is not None and cand_st.st_mtime_ns < bin_mtime_ns:
                continue
            data = json.loads(cand.read_text(encoding="utf-8"))
            if isinstance(data, dict):
                raw_ver = data.get("version")
                if isinstance(raw_ver, str) and raw_ver.strip():
                    return raw_ver.strip()
        except (OSError, ValueError):
            continue
    return None


def probe_agy_cli_version(
    agy_bin: str | Path | None,
    env: Mapping[str, str] | None = None,
) -> str | None:
    """Return the version string reported by `agy --version`, cached by file stat."""
    if not agy_bin:
        return None
    cand = Path(agy_bin).expanduser()
    if not (cand.is_file() and os.access(cand, os.X_OK)):
        return None
    try:
        resolved = cand.resolve()
        st = resolved.stat()
    except OSError:
        return None
    cache_key = (str(resolved), st.st_mtime_ns, st.st_size)
    with _BINARY_PROBE_LOCK:
        if cache_key in _VERSION_PROBE_CACHE:
            return _VERSION_PROBE_CACHE[cache_key]
    ver: str | None = None
    try:
        proc = subprocess.run(
            [str(cand), "--version"],
            cwd=tempfile.gettempdir(),
            stdin=subprocess.DEVNULL,
            capture_output=True,
            text=True,
            check=False,
            timeout=3,
            env=build_agy_subprocess_env(env),
        )
        if proc.returncode == 0:
            raw = (proc.stdout or proc.stderr or "").strip().splitlines()
            if raw:
                first_line = raw[0].strip()
                if first_line and not first_line.startswith(("{", "[")):
                    match = _AGY_VERSION_LINE_RE.match(first_line)
                    if match:
                        ver = match.group(1)
    except (OSError, subprocess.SubprocessError):
        ver = None
    if ver is None:
        ver = _read_installed_agy_version_offline(agy_bin, env=env)
    with _BINARY_PROBE_LOCK:
        _VERSION_PROBE_CACHE[cache_key] = ver
    return ver


def _explicit_cli_bin_override(source: Mapping[str, str]) -> str:
    return _clean_env_str(
        source,
        "CC_AGY_CLI_BIN",
        "CLAUDE_PLUGIN_OPTION_AGY_CLI_PATH",
        "CC_AGY_USERCFG_AGY_CLI_PATH",
    )


def resolve_agy_cli_binary(
    env: Mapping[str, str] | None = None,
) -> tuple[str | None, list[str]]:
    """Locate the external `agy` binary, returning `(valid_path, skipped_internal_paths)`."""
    source = env if env is not None else os.environ
    skipped_internal: list[str] = []
    explicit = _explicit_cli_bin_override(source)

    if explicit:
        ok, reason = is_external_agy_binary(explicit, env=source)
        if ok:
            return str(Path(explicit).expanduser()), skipped_internal
        if reason == "internal_jetski_binary":
            skipped_internal.append(explicit)
        return None, skipped_internal

    candidates: list[Path] = []
    candidates.append(managed_agy_bin_dir(source) / MANAGED_CLI_BIN_NAME)

    path_var = source.get("PATH") if env is not None else os.environ.get("PATH")
    if path_var:
        which_hit = shutil.which("agy", path=path_var)
        if which_hit:
            candidates.append(Path(which_hit))

    home = _home_dir(source)
    candidates.append(home / ".local" / "bin" / MANAGED_CLI_BIN_NAME)

    seen: set[str] = set()
    for cand in candidates:
        key = str(cand)
        if key in seen:
            continue
        seen.add(key)
        ok, reason = is_external_agy_binary(cand, env=source)
        if ok:
            return str(cand), skipped_internal
        if reason == "internal_jetski_binary":
            skipped_internal.append(str(cand))

    return None, skipped_internal


def _read_onboarding_metadata_ext(config_dir: Path) -> tuple[bool, str | None, str | None, bool]:
    """Return `(complete, companion_project, tier_id, consumer_only)` from `cache/onboarding.json`."""
    onboarding_file = config_dir / "cache" / "onboarding.json"
    settings_file = config_dir / "settings.json"
    candidate_files = (onboarding_file, settings_file)
    for meta_file in candidate_files:
        try:
            if not (meta_file.is_file() and meta_file.stat().st_size > 2):
                continue
            data = json.loads(meta_file.read_text(encoding="utf-8"))
            if not isinstance(data, dict):
                continue
            if meta_file == settings_file and not any(
                k in data
                for k in ("onboardingComplete", "enterpriseOnboardingComplete", "consumerOnboardingComplete")
            ):
                continue
            raw_proj = data.get("cloudaicompanionProject")
            comp_proj = str(raw_proj).strip() if isinstance(raw_proj, str) and str(raw_proj).strip() else None
            raw_tier = data.get("tierId")
            tier_id = str(raw_tier).strip() if isinstance(raw_tier, str) and str(raw_tier).strip() else None
            ent_flag = data.get("enterpriseOnboardingComplete") is True
            cons_flag = data.get("consumerOnboardingComplete") is True
            raw_prev_auth = data.get("previousAuthMethod")
            prev_auth = str(raw_prev_auth).strip().lower() if isinstance(raw_prev_auth, str) else ""
            is_business_auth = prev_auth in ("gcp", "wif", "adc", "gateway")
            if tier_id is None and (ent_flag or (is_business_auth and not cons_flag)):
                tier_id = f"gcp-enterprise-{prev_auth}" if prev_auth and prev_auth != "gcp" else "gcp-enterprise"
            complete = any(
                data.get(flag_key) is True
                for flag_key in (
                    "onboardingComplete",
                    "enterpriseOnboardingComplete",
                    "consumerOnboardingComplete",
                )
            ) or bool(tier_id or comp_proj)
            is_ge_tier = bool(
                ent_flag
                or (is_business_auth and not cons_flag)
                or is_enterprise_tier_id(tier_id)
            )
            is_known_consumer_tier = is_consumer_tier_id(tier_id)
            consumer_only = bool(
                not ent_flag
                and not is_ge_tier
                and (
                    (cons_flag and not comp_proj)
                    or is_known_consumer_tier
                )
            )
            return complete, comp_proj, tier_id, consumer_only
        except (OSError, ValueError):
            continue
    return False, None, None, False


def _read_onboarding_metadata(config_dir: Path) -> tuple[bool, str | None, str | None]:
    """Read non-secret onboarding flags, `cloudaicompanionProject`, and `tierId` from `cache/onboarding.json`."""
    complete, comp_proj, tier_id, _ = _read_onboarding_metadata_ext(config_dir)
    return complete, comp_proj, tier_id


def _plugin_option(source: Mapping[str, str], suffix: str) -> str:
    """Read one plugin option from its env var, Claude `userConfig`, or `.mcp.json` mirror."""
    return _clean_env_str(
        source,
        f"CC_AGY_{suffix}",
        f"CLAUDE_PLUGIN_OPTION_{suffix}",
        f"CC_AGY_USERCFG_{suffix}",
    )


def _gemini_adc_setting_enabled(config_dir: Path) -> bool:
    """Return True when `<gemini_dir>/config/config.json` sets `userSettings.enableAdc` to true."""
    settings_file = config_dir.parent / "config" / "config.json"
    try:
        if not settings_file.is_file():
            return False
        data = json.loads(settings_file.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return False
    user_settings = data.get("userSettings") if isinstance(data, dict) else None
    return isinstance(user_settings, dict) and user_settings.get("enableAdc") is True


def resolve_enterprise_adc_seat(env: Mapping[str, str] | None = None) -> dict[str, Any]:
    """Resolve the opt-in Gemini Enterprise human ADC seat mode for `agy` without network calls.

    Seat mode is requested by `CC_AGY_ENTERPRISE_ADC=true`, by `AGY_ADC_AUTH=true` in the
    caller's shell, or automatically when `agy` has `userSettings.enableAdc` set and the ADC
    file belongs to a human (`authorized_user`). `CC_AGY_ENTERPRISE_ADC=false` turns it off.

    It becomes `active` only when the ADC file is a human credential (a `service_account`
    is never a licensed seat), a project is known (`CC_AGY_ENTERPRISE_PROJECT` or the ADC
    `quota_project_id`), that project passes `CC_AGY_ALLOWED_PROJECTS` and
    `CC_AGY_BLOCKED_PROJECTS`, and the location and tier are valid. No secret is returned.

    Returns:
        A dict with `requested`, `active`, `project`, `location`, `user_tier`, `adc_type`,
        `adc_path`, `source`, and `error` (why a requested seat is not active, else None).
    """
    from server.regions import read_adc_metadata, resolve_allowed_projects, resolve_blocked_projects

    source = env if env is not None else os.environ
    seat: dict[str, Any] = {
        "requested": False,
        "active": False,
        "project": None,
        "location": None,
        "user_tier": None,
        "adc_type": None,
        "adc_path": None,
        "source": None,
        "error": None,
    }

    opt_in: bool | None = None
    for flag_name in ("CC_AGY_ENTERPRISE_ADC", "CLAUDE_PLUGIN_OPTION_ENTERPRISE_ADC", "CC_AGY_USERCFG_ENTERPRISE_ADC"):
        opt_in = _env_flag(flag_name, source)
        if opt_in is not None:
            seat["source"] = f"env:{flag_name}"
            break
    if opt_in is False:
        return seat

    adc = read_adc_metadata(source)
    seat["adc_type"] = adc.get("type")
    seat["adc_path"] = adc.get("path")
    if opt_in is None:
        if _env_flag("AGY_ADC_AUTH", source) is True:
            seat["source"] = "env:AGY_ADC_AUTH"
        elif seat["adc_type"] == _HUMAN_ADC_TYPE and _gemini_adc_setting_enabled(agy_cli_config_dir(source)):
            seat["source"] = "auto:userSettings.enableAdc"
        else:
            return seat
    seat["requested"] = True

    if seat["adc_type"] != _HUMAN_ADC_TYPE:
        found = f"type '{seat['adc_type']}'" if seat["adc_type"] else "no ADC file"
        seat["error"] = (
            f"Enterprise ADC seat mode needs a human `{_HUMAN_ADC_TYPE}` credential, but found {found}. "
            "Run `gcloud auth application-default login` as the licensed user."
        )
        return seat

    project = _plugin_option(source, "ENTERPRISE_PROJECT") or (adc.get("quota_project_id") or "")
    if not project:
        seat["error"] = (
            "Enterprise ADC seat mode needs a project. Set CC_AGY_ENTERPRISE_PROJECT or run "
            "`gcloud auth application-default set-quota-project <project>`."
        )
        return seat
    seat["project"] = project
    if project.lower() in {p.lower() for p in resolve_blocked_projects(source)}:
        seat["error"] = f"Enterprise project '{project}' is listed in CC_AGY_BLOCKED_PROJECTS."
        return seat
    allowed = resolve_allowed_projects(source)
    if allowed and project.lower() not in {p.lower() for p in allowed}:
        seat["error"] = f"Enterprise project '{project}' is not in CC_AGY_ALLOWED_PROJECTS ({', '.join(allowed)})."
        return seat

    location = (_plugin_option(source, "ENTERPRISE_LOCATION") or DEFAULT_ENTERPRISE_LOCATION).lower()
    if location not in ENTERPRISE_LOCATIONS:
        seat["error"] = (
            f"Unsupported CC_AGY_ENTERPRISE_LOCATION '{location}'. "
            f"Expected one of: {', '.join(sorted(ENTERPRISE_LOCATIONS))}."
        )
        return seat
    seat["location"] = location

    user_tier = (_plugin_option(source, "ENTERPRISE_USER_TIER") or _clean_env_str(source, "BAICODE_USER_TIER")).lower()
    if user_tier and user_tier not in ENTERPRISE_USER_TIERS:
        seat["error"] = (
            f"Unsupported CC_AGY_ENTERPRISE_USER_TIER '{user_tier}'. "
            f"Expected one of: {', '.join(sorted(ENTERPRISE_USER_TIERS))}."
        )
        return seat
    seat["user_tier"] = user_tier or None
    seat["active"] = True
    return seat


class EnterpriseSeatError(RuntimeError):
    """Raised when Gemini Enterprise ADC seat mode was requested but cannot be used."""


def enterprise_seat_failure(env: Mapping[str, str] | None = None) -> str | None:
    """Return why a requested ADC seat cannot be used, or None when there is nothing wrong."""
    seat = resolve_enterprise_adc_seat(env)
    if not (seat["requested"] and seat["error"]):
        return None
    return (
        f"Gemini Enterprise ADC seat mode was requested ({seat['source']}) but cannot be used: {seat['error']} "
        "Nothing was sent to Gemini. Fix the setting above, or set CC_AGY_ENTERPRISE_ADC=false to use "
        "your normal `agy` sign-in instead."
    )


def _auto_heal_enterprise_token(env: Mapping[str, str] | None = None) -> None:
    """Repair a saved GCP token that agy would reject, before spawning agy (no-op when complete)."""
    source = env if env is not None else os.environ
    token_file = agy_cli_config_dir(source) / "antigravity-oauth-token"
    if stored_token_onboarding_gap(token_file) is None:
        return
    try:
        from server.agy_login import heal_enterprise_token  # Lazy: agy_login imports this module.

        heal_enterprise_token(source)
    except Exception:  # Never block a call on the repair attempt; agy reports auth errors itself.
        pass


def ensure_enterprise_seat_ready(env: Mapping[str, str] | None = None) -> None:
    """Stop at 0 tokens when ADC seat mode was requested but is invalid, instead of falling back.

    Also repairs a saved Gemini Enterprise token that is missing its license tier and project,
    which agy would otherwise reject as "incomplete GCP onboarding".

    Raises:
        EnterpriseSeatError: With the reason and how to fix it.
    """
    failure = enterprise_seat_failure(env)
    if failure:
        raise EnterpriseSeatError(failure)
    _auto_heal_enterprise_token(env)


def stored_token_onboarding_gap(token_file: Path) -> str | None:
    """Return why `agy` would reject a saved GCP token for missing onboarding, else None.

    Matches `agy`'s keyring auth check: a token saved with
    `auth_method == "gcp"` whose `user_tier` AND `project_id` are both empty is treated as
    "incomplete GCP onboarding" and agy signs the user out. Only this case can be repaired
    without a new sign-in (see `server.agy_login.heal_enterprise_token`).
    """
    try:
        stored = json.loads(token_file.read_text(encoding="utf-8"))
    except (OSError, ValueError, UnicodeDecodeError):
        return None
    if not isinstance(stored, dict) or stored.get("auth_method") != "gcp":
        return None
    if str(stored.get("user_tier") or "").strip() or str(stored.get("project_id") or "").strip():
        return None
    return (
        "the saved Gemini Enterprise token has no license tier or project "
        "(agy rejects it as 'incomplete GCP onboarding')"
    )


def _token_expired_without_refresh(token_obj: Mapping[str, Any]) -> bool:
    """True when the access token has expired and there is no refresh token to renew it."""
    if str(token_obj.get("refresh_token") or "").strip():
        return False
    expiry_raw = str(token_obj.get("expiry") or "").strip()
    if not expiry_raw:
        return False
    try:
        from datetime import datetime, timezone

        expiry = datetime.fromisoformat(expiry_raw.replace("Z", "+00:00"))
    except ValueError:
        return False
    return expiry.tzinfo is not None and expiry < datetime.now(timezone.utc)


def stored_token_problem(token_file: Path) -> str | None:
    """Return why a saved `agy` token file cannot sign in, or None when it looks usable.

    Catches every state seen on real first-day machines: an empty or half-written file, a JSON
    file with no access or refresh token, an expired token that cannot be refreshed, and a GCP
    token missing its license (`stored_token_onboarding_gap`). Legacy plain-text tokens (not
    JSON) are accepted, because agy still reads them.
    """
    try:
        raw = token_file.read_bytes()
    except OSError:
        return "the saved sign-in token can't be read"
    text = raw.strip()
    if not text:
        return "the saved sign-in token file is empty"
    if not text.startswith(b"{"):
        return None  # Legacy plain-text token.
    try:
        stored = json.loads(text.decode("utf-8"))
    except (UnicodeDecodeError, ValueError):
        return "the saved sign-in token file is corrupt (half-written JSON)"
    if not isinstance(stored, dict):
        return "the saved sign-in token file is corrupt"
    token_obj = stored.get("token") if "token" in stored else stored
    if not isinstance(token_obj, Mapping):
        return "the saved sign-in token file has no token"
    if not str(token_obj.get("access_token") or "").strip() and not str(token_obj.get("refresh_token") or "").strip():
        return "the saved sign-in token file has no access or refresh token"
    if _token_expired_without_refresh(token_obj):
        return "the saved sign-in token has expired and can't be refreshed"
    return stored_token_onboarding_gap(token_file)


def _platform_keeps_token_in_keychain(source: Mapping[str, str]) -> bool:
    """True where agy stores its sign-in token in an OS keyring instead of a file.

    Matches `agy`'s own keyring bypass rule:
    agy uses the keyring unless it detects SSH, WSL, a container, or (on Linux) no D-Bus session
    bus. So a missing token file is normal on a macOS/Windows/Linux desktop, but over SSH or on a
    headless Linux server the token file is the only copy.
    """
    override = _env_flag("CC_AGY_TOKEN_IN_KEYCHAIN", source)
    if override is not None:
        return override
    if any(_clean_env_str(source, name) for name in ("SSH_TTY", "SSH_CLIENT", "SSH_CONNECTION")):
        return False
    if _clean_env_str(source, "WSL_DISTRO_NAME") or _clean_env_str(source, "WSL_INTEROP"):
        return False
    if sys.platform in ("darwin", "win32"):
        return True
    if sys.platform.startswith("linux"):
        if Path("/.dockerenv").exists() or Path("/run/.containerenv").exists():
            return False
        # systemd gives headless sessions (Cloudtop, tmux, remote tunnels) a D-Bus bus too, but
        # with no Secret Service there agy's keyring write fails and it falls back to the file.
        # Only a desktop session reliably has a keyring.
        if not (_clean_env_str(source, "DISPLAY") or _clean_env_str(source, "WAYLAND_DISPLAY")):
            return False
        bus = _clean_env_str(source, "DBUS_SESSION_BUS_ADDRESS")
        if bus and not bus.startswith("disabled:"):
            return True
        runtime_dir = _clean_env_str(source, "XDG_RUNTIME_DIR") or f"/run/user/{os.getuid()}"
        try:
            import stat as _stat

            return _stat.S_ISSOCK(os.stat(Path(runtime_dir) / "bus").st_mode)
        except OSError:
            return False
    return False


def auth_failure_marker_path(config_dir: Path) -> Path:
    """Return the path of the auth-failure marker under `<config_dir>/cache/`."""
    return config_dir / "cache" / _AUTH_FAILED_MARKER_NAME


def record_auth_failure_marker(
    config_dir: Path | None = None,
    *,
    env: Mapping[str, str] | None = None,
) -> Path | None:
    """Write `<config_dir>/cache/cc-agy-auth-failed` with the current timestamp (best-effort, never raises)."""
    try:
        cfg_dir = config_dir if config_dir is not None else agy_cli_config_dir(env)
        marker = auth_failure_marker_path(cfg_dir)
        if marker.is_symlink():
            return None
        marker.parent.mkdir(parents=True, exist_ok=True)
        now_ns = time.time_ns()
        payload = f"{now_ns / 1_000_000_000:.6f}\n".encode("utf-8")
        fd, tmp_name = tempfile.mkstemp(prefix=f".{marker.name}.", dir=str(marker.parent))
        tmp_path = Path(tmp_name)
        try:
            with contextlib.suppress(OSError):
                os.fchmod(fd, 0o600)
            with os.fdopen(fd, "wb") as handle:
                handle.write(payload)
            tmp_path.replace(marker)
        finally:
            if tmp_path.exists():
                with contextlib.suppress(OSError):
                    tmp_path.unlink(missing_ok=True)
        # Coarse filesystem timestamps (e.g. ~4ms Linux kernel ticks) can give the marker and a
        # just-written onboarding.json or token file identical mtime_ns; bump strictly past them.
        ref_mtime_ns = 0
        for ref in (cfg_dir / "cache" / "onboarding.json", cfg_dir / "antigravity-oauth-token"):
            with contextlib.suppress(OSError):
                st = ref.stat()
                if st.st_mtime_ns <= now_ns + 1_000_000_000:
                    ref_mtime_ns = max(ref_mtime_ns, st.st_mtime_ns)
        if ref_mtime_ns > 0:
            with contextlib.suppress(OSError):
                if marker.stat().st_mtime_ns <= ref_mtime_ns:
                    target_ns = max(now_ns, ref_mtime_ns + 1_000_000)
                    os.utime(marker, ns=(target_ns, target_ns))
        return marker
    except Exception:
        return None


def clear_auth_failure_marker(
    config_dir: Path | None = None,
    *,
    env: Mapping[str, str] | None = None,
) -> bool:
    """Remove `<config_dir>/cache/cc-agy-auth-failed` if present (best-effort, never raises)."""
    try:
        cfg_dir = config_dir if config_dir is not None else agy_cli_config_dir(env)
        marker = auth_failure_marker_path(cfg_dir)
        if marker.exists() or marker.is_symlink():
            marker.unlink(missing_ok=True)
            return True
    except Exception:
        pass
    return False


def _is_auth_failure_marker_active(
    config_dir: Path,
    reference_files: Sequence[Path] | None = None,
) -> bool:
    """Return True when `cc-agy-auth-failed` exists and is newer than all existing `reference_files`."""
    marker = auth_failure_marker_path(config_dir)
    try:
        marker_mtime_ns = marker.stat().st_mtime_ns
    except OSError:
        return False
    refs = reference_files if reference_files is not None else (config_dir / "cache" / "onboarding.json",)
    newest_ref_ns = 0
    for ref in refs:
        try:
            ref_ns = ref.stat().st_mtime_ns
            if ref_ns > newest_ref_ns:
                newest_ref_ns = ref_ns
        except OSError:
            continue
    if newest_ref_ns == 0:
        return True
    return marker_mtime_ns > newest_ref_ns


def _stat_sig(path: Path) -> tuple[int, int, int] | None:
    try:
        st = path.stat()
        return (st.st_ino, st.st_mtime_ns, st.st_size)
    except OSError:
        return None


def _auth_state_fingerprint(
    config_dir: Path,
) -> tuple[tuple[int, int, int] | None, tuple[int, int, int] | None, tuple[int, int, int] | None]:
    return (
        _stat_sig(config_dir / "cache" / "onboarding.json"),
        _stat_sig(config_dir / "antigravity-oauth-token"),
        _stat_sig(auth_failure_marker_path(config_dir)),
    )


def invalidate_agy_auth_caches(
    env: Mapping[str, str] | None = None,
    *,
    config_dir: Path | None = None,
    clear_disk_caches: bool = True,
    update_fingerprint: bool = True,
) -> dict[str, int]:
    """Invalidate in-process and on-disk `agy` model caches after auth changes.

    Clears `_MODEL_FALLBACK_CACHE`, `agy_state`'s in-memory model catalog (`_CATALOG_MEMORY`,
    which caches failed `agy models` lookups for 60s), and on-disk `agy_model_catalog.json`.
    Leaves active ACP sessions (`agy_acp._WARM_ACP_POOL`) and conversation state
    (`_CONVERSATION_USAGE_LEDGER`, `agy_conversations.json`) untouched so routine hourly
    token refreshes or an auth error in one call never disrupt parallel jobs or usage accounting.
    Best-effort; never raises.
    """
    cfg_dir = config_dir if config_dir is not None else (agy_cli_config_dir(env) if env is not None else None)
    cfg_key = str(cfg_dir) if cfg_dir is not None else None

    fallbacks_cleared = 0
    with _MODEL_FALLBACK_LOCK:
        if cfg_key is None:
            fallbacks_cleared = len(_MODEL_FALLBACK_CACHE)
            _MODEL_FALLBACK_CACHE.clear()
        else:
            drop_keys = [k for k in _MODEL_FALLBACK_CACHE if k[1] == cfg_key]
            for k in drop_keys:
                _MODEL_FALLBACK_CACHE.pop(k, None)
            fallbacks_cleared = len(drop_keys)

    try:
        from server import agy_state

        agy_state.clear_memory_caches()
        if clear_disk_caches:
            catalog_path = agy_state.state_dir(env) / "agy_model_catalog.json"
            with contextlib.suppress(OSError):
                if not catalog_path.is_symlink() and catalog_path.exists():
                    catalog_path.unlink(missing_ok=True)
    except Exception:
        pass

    if update_fingerprint:
        try:
            fp_dir = cfg_dir if cfg_dir is not None else agy_cli_config_dir(env)
            fp = _auth_state_fingerprint(fp_dir)
            with _AUTH_STATE_LOCK:
                _LAST_AUTH_FINGERPRINTS[str(fp_dir)] = fp
        except Exception:
            pass

    return {
        "model_fallbacks_cleared": fallbacks_cleared,
    }


def _sync_agy_auth_state(
    env: Mapping[str, str] | None = None,
    *,
    config_dir: Path | None = None,
) -> bool:
    """Invalidate stale model caches if auth files (`onboarding.json`, token, marker) changed on disk.

    Handles cross-process sign-ins where `agy_login.py` updates `onboarding.json` in a separate
    process while the MCP server keeps running. Returns True when a change triggered invalidation.
    """
    try:
        cfg_dir = config_dir if config_dir is not None else agy_cli_config_dir(env)
        cfg_key = str(cfg_dir)
        current = _auth_state_fingerprint(cfg_dir)
        with _AUTH_STATE_LOCK:
            prev = _LAST_AUTH_FINGERPRINTS.get(cfg_key)
            _LAST_AUTH_FINGERPRINTS[cfg_key] = current
        if prev is not None and prev != current:
            invalidate_agy_auth_caches(
                env=env,
                config_dir=cfg_dir,
                clear_disk_caches=True,
                update_fingerprint=False,
            )
            return True
    except Exception:
        pass
    return False


def _note_agy_auth_failure(env: Mapping[str, str] | None = None) -> None:
    """Record the auth-failure marker and invalidate stale model caches."""
    record_auth_failure_marker(env=env)
    invalidate_agy_auth_caches(env=env, clear_disk_caches=True, update_fingerprint=True)


def _note_agy_call_succeeded(env: Mapping[str, str] | None = None) -> None:
    """Clear any auth-failure marker after a real `agy` call succeeds."""
    if clear_auth_failure_marker(env=env):
        try:
            cfg_dir = agy_cli_config_dir(env)
            fp = _auth_state_fingerprint(cfg_dir)
            with _AUTH_STATE_LOCK:
                _LAST_AUTH_FINGERPRINTS[str(cfg_dir)] = fp
        except Exception:
            pass


def _inspect_auth_files(config_dir: Path, source: Mapping[str, str]) -> tuple[bool, str | None]:
    env_tok = _clean_env_str(source, "ANTIGRAVITY_OAUTH_TOKEN")
    if len(env_tok) >= 8:
        return True, "env:ANTIGRAVITY_OAUTH_TOKEN"

    onboarding_file = config_dir / "cache" / "onboarding.json"
    token_file = config_dir / "antigravity-oauth-token"
    token_file_present = token_file.exists()
    if token_file_present and stored_token_problem(token_file) is None:
        if not _is_auth_failure_marker_active(config_dir, (token_file, onboarding_file)):
            return True, f"token_file:{token_file}"

    seat = resolve_enterprise_adc_seat(source)
    if seat["active"]:
        return True, f"enterprise_adc:{seat['adc_path']}"

    # A token file that agy would reject must not be rescued by the onboarding cache:
    # agy reads the token file first, so the cache says nothing about a usable sign-in.
    if token_file_present:
        return False, None

    # No token file. Where agy keeps tokens in the OS keychain, the onboarding cache is the
    # only offline signal that sign-in finished. On Linux it is not: the cache outlives a
    # deleted token, so trusting it would report "signed in" with nothing to sign in with.
    if _platform_keeps_token_in_keychain(source):
        onboarding_ok, _comp_proj, _tier_id = _read_onboarding_metadata(config_dir)
        if onboarding_ok and not _is_auth_failure_marker_active(config_dir, (onboarding_file,)):
            return True, f"onboarding_cache:{onboarding_file}"

    return False, None


def inspect_agy_cli_offline(env: Mapping[str, str] | None = None) -> dict[str, Any]:
    """Inspect external `agy` binary and sign-in state without network calls or secret echoing."""
    source = env if env is not None else os.environ
    agy_bin, skipped_internal = resolve_agy_cli_binary(source)
    cfg_dir = agy_cli_config_dir(source)
    _sync_agy_auth_state(source, config_dir=cfg_dir)
    auth_ok, cred_source = _inspect_auth_files(cfg_dir, source)
    seat = resolve_enterprise_adc_seat(source)
    onboarding_ok, companion_project, tier_id, consumer_only = _read_onboarding_metadata_ext(cfg_dir)
    managed_bin = managed_agy_bin_dir(source) / MANAGED_CLI_BIN_NAME
    pinned_version = _clean_env_str(source, "CC_AGY_CLI_VERSION") or None
    detected_version = _read_installed_agy_version_offline(agy_bin, env=source) if agy_bin else None

    explicit_bin = _explicit_cli_bin_override(source)
    binary_found = agy_bin is not None
    seat_failure = enterprise_seat_failure(source)
    tier_verified_enterprise = bool(
        seat["active"]
        or is_enterprise_tier_id(tier_id)
        or bool(companion_project)
    )
    would_unverified_tier_block = bool(
        not tier_verified_enterprise
        and _env_flag("CC_AGY_REQUIRE_GE_TIER", source) is True
    )
    would_consumer_block = bool(
        consumer_only
        and not seat["active"]
        and _env_flag("CC_AGY_ALLOW_CONSUMER_AGY", source) is not True
    )
    unverified_tier_blocked = bool(auth_ok and would_unverified_tier_block)
    consumer_blocked = bool(auth_ok and would_consumer_block)
    version_mismatch = bool(
        binary_found
        and pinned_version
        and detected_version
        and detected_version != pinned_version
    )
    version_unsupported = bool(
        binary_found
        and is_agy_version_below_floor(detected_version)
    )
    token_file_path = cfg_dir / "antigravity-oauth-token"
    onboarding_file_path = cfg_dir / "cache" / "onboarding.json"
    token_file_present = token_file_path.exists()
    token_gap = stored_token_onboarding_gap(token_file_path) if token_file_present else None
    token_problem = stored_token_problem(token_file_path) if token_file_present else None
    token_file_usable = bool(token_file_present and token_problem is None)
    keychain_onboarding_usable = bool(
        not token_file_present and _platform_keeps_token_in_keychain(source) and onboarding_ok
    )
    marker_refs = (token_file_path, onboarding_file_path) if token_file_present else (onboarding_file_path,)
    auth_failure_marker_active = bool(
        not auth_ok
        and (token_file_usable or keychain_onboarding_usable)
        and _is_auth_failure_marker_active(cfg_dir, marker_refs)
    )
    recoverable_auto_agy = bool(
        binary_found
        and auth_failure_marker_active
        and (token_file_usable or (keychain_onboarding_usable and tier_verified_enterprise))
        and seat_failure is None
        and not would_consumer_block
        and not would_unverified_tier_block
        and not version_mismatch
        and not version_unsupported
    )
    ok = (
        binary_found
        and auth_ok
        and seat_failure is None
        and not consumer_blocked
        and not unverified_tier_blocked
        and not version_mismatch
        and not version_unsupported
    )

    error: str | None = None
    remediation: str | None = None
    if not binary_found:
        if explicit_bin and explicit_bin in skipped_internal:
            error = (
                f"Configured CC_AGY_CLI_BIN ({explicit_bin}) points to a Google-internal `jetski` binary "
                "rather than the external Antigravity CLI (`agy`)."
            )
        elif explicit_bin:
            error = f"Configured CC_AGY_CLI_BIN ({explicit_bin}) is missing or not a valid external `agy` binary."
        elif skipped_internal:
            error = (
                f"Skipped internal `jetski` binary on PATH ({skipped_internal[0]}); "
                "no external Antigravity CLI (`agy`) binary found."
            )
        else:
            error = "External Antigravity CLI (`agy`) is not installed yet."
        terminal_signin = _terminal_signin_fallback(source)
        remediation = (
            "Run the one-line quickstart again (it installs `agy`), or "
            f"`python3 -m server.install --auth gemini-enterprise` to install `agy` to `{managed_bin}`. "
            f"Then run `/cc-agy-plugin:login` in Claude Code {terminal_signin} to sign in."
        )
    elif version_mismatch:
        error = (
            f"Installed Antigravity CLI (`{agy_bin}`) has version {detected_version!r}, "
            f"which does not match pinned CC_AGY_CLI_VERSION={pinned_version!r}."
        )
        remediation = (
            f"Run `CC_AGY_CLI_VERSION={pinned_version} python3 -m server.install --install-agy-cli` "
            "or update `CC_AGY_CLI_VERSION`."
        )
    elif version_unsupported and agy_bin and detected_version:
        error, remediation = format_agy_version_floor_error(agy_bin, detected_version)
    elif not auth_ok:
        terminal_signin = _terminal_signin_fallback(source)
        if token_gap:
            error = f"Antigravity CLI is installed at `{agy_bin}`, but {token_gap}."
            remediation = (
                f"Run `/cc-agy-plugin:login` in Claude Code {terminal_signin}. "
                "It looks up your Gemini Enterprise license with "
                "the saved token and repairs it; if the token has expired it prints a fresh sign-in link instead."
            )
        elif token_problem:
            error = f"Antigravity CLI is installed at `{agy_bin}`, but {token_problem}."
            remediation = f"Run `/cc-agy-plugin:login` in Claude Code {terminal_signin} to sign in again."
        elif auth_failure_marker_active:
            error = f"Antigravity CLI at `{agy_bin}` rejected the saved sign-in on its last call."
            remediation = f"Run `/cc-agy-plugin:login` in Claude Code {terminal_signin} to sign in again."
        else:
            error = f"Antigravity CLI is installed at `{agy_bin}`, but no Google sign-in token was found in `{cfg_dir}`."
            remediation = (
                f"Run `/cc-agy-plugin:login` in Claude Code {terminal_signin} "
                "to get a Gemini Enterprise sign-in link, or set `ANTIGRAVITY_OAUTH_TOKEN`."
            )
        if seat["requested"] and seat["error"]:
            error = f"{error} {seat['error']}"
    elif consumer_blocked:
        error = (
            f"Antigravity CLI at `{agy_bin}` is signed in with a personal/consumer Google account "
            f"(tier={tier_id or 'consumer'}) rather than a licensed Gemini Enterprise seat."
        )
        remediation = (
            f"Run `/cc-agy-plugin:login --force` in Claude Code {_terminal_signin_fallback(source, force=True)} "
            "and sign in with your licensed Gemini Enterprise work account (not a personal Gmail account)."
        )
    elif unverified_tier_blocked:
        error = (
            f"Antigravity CLI at `{agy_bin}` does not report a verified Gemini Enterprise seat tier "
            f"(tier={tier_id or 'unknown'}) while CC_AGY_REQUIRE_GE_TIER=1 is set."
        )
        remediation = (
            f"Run `/cc-agy-plugin:login --force` in Claude Code {_terminal_signin_fallback(source, force=True)} "
            "so the plugin records your license tier, or unset `CC_AGY_REQUIRE_GE_TIER`."
        )
    elif seat_failure:
        error = seat_failure
        remediation = (
            "Run `gcloud auth application-default login` as the licensed user and check "
            "CC_AGY_ENTERPRISE_PROJECT / CC_AGY_ENTERPRISE_LOCATION / CC_AGY_ENTERPRISE_USER_TIER, "
            "or set CC_AGY_ENTERPRISE_ADC=false."
        )

    return {
        "ok": ok,
        "binary_found": binary_found,
        "agy_bin": agy_bin,
        "version": detected_version,
        "pinned_version": pinned_version,
        "min_supported_version": MIN_SUPPORTED_AGY_CLI_VERSION,
        "version_mismatch": version_mismatch,
        "version_unsupported": version_unsupported,
        "managed_bin_path": str(managed_bin),
        "auth_configured": auth_ok,
        "auth_failure_marker_active": auth_failure_marker_active,
        "recoverable_auto_agy": recoverable_auto_agy,
        "consumer_account_detected": consumer_blocked,
        "tier_verified_enterprise": tier_verified_enterprise,
        "credential_source": cred_source,
        "companion_project": companion_project,
        "tier_id": tier_id,
        "skipped_internal_binaries": skipped_internal,
        "config_dir": str(cfg_dir),
        "error": error,
        "remediation": remediation,
        "adc_seat_enabled": bool(seat["active"]),
        "adc_seat_error": seat["error"],
        "enterprise_project": seat["project"] if seat["active"] else None,
        "enterprise_location": seat["location"] if seat["active"] else None,
        "baicode_user_tier": seat["user_tier"] if seat["active"] else None,
    }


def _detect_cli_platform_python(source: Mapping[str, str]) -> str:
    import platform

    explicit = _clean_env_str(source, "CC_AGY_CLI_PLATFORM")
    if explicit:
        return explicit
    machine = platform.machine().strip().lower()
    if machine in ("x86_64", "amd64"):
        norm_arch = "amd64"
    elif machine in ("arm64", "aarch64"):
        norm_arch = "arm64"
    else:
        raise ValueError(f"Unsupported CPU architecture for Antigravity CLI: {machine!r}")
    sys_name = platform.system().strip().lower()
    if sys_name == "darwin":
        return f"darwin_{norm_arch}"
    if sys_name == "windows":
        return f"windows_{norm_arch}"
    if sys_name == "linux":
        if source.get("TERMUX_VERSION"):
            return "android_arm64"
        return f"linux_{norm_arch}"
    raise ValueError(f"Unsupported operating system for Antigravity CLI: {sys_name!r}")


def _install_agy_cli_pure_python(
    *,
    target_dir: Path,
    source: Mapping[str, str],
    manifest_url: str | None = None,
) -> dict[str, Any]:
    """Cross-platform pure-Python installer supporting Linux, macOS, and Windows + version/SHA-512 pinning."""
    import hashlib
    import stat
    import tarfile
    import urllib.request
    import zipfile

    updater_base = (
        _clean_env_str(source, "CC_AGY_UPDATER_BASE_URL")
        or "https://antigravity-cli-auto-updater-974169037036.us-central1.run.app"
    ).rstrip("/")
    plat = _detect_cli_platform_python(source)
    eff_manifest = (manifest_url or _clean_env_str(source, "CC_AGY_CLI_MANIFEST_URL") or f"{updater_base}/manifests/{plat}.json").strip()
    allow_http = _env_flag("CC_AGY_ALLOW_HTTP_MANIFEST", source) is True
    allowed_schemes = ("https://", "file://") + (("http://",) if allow_http else ())
    if not eff_manifest.startswith(allowed_schemes) or any(ord(c) <= 32 for c in eff_manifest):
        raise ValueError(f"Manifest URL {eff_manifest!r} must use https://")

    pinned_ver = _clean_env_str(source, "CC_AGY_CLI_VERSION")
    pinned_sha = _clean_env_str(source, "CC_AGY_CLI_SHA512").lower()
    if pinned_sha and not re.fullmatch(r"[0-9a-f]{128}", pinned_sha):
        raise ValueError("CC_AGY_CLI_SHA512 must be a 128-character hex SHA-512 digest.")

    with urllib.request.urlopen(eff_manifest, timeout=30) as resp:  # noqa: S310 - scheme validated above
        data = json.loads(resp.read().decode("utf-8"))
    if not isinstance(data, dict):
        raise ValueError("Manifest root must be a JSON object.")
    version = str(data.get("version") or "").strip()
    archive_url = str(data.get("url") or "").strip()
    expected_sha = str(data.get("sha512") or "").strip().lower()
    if pinned_ver and version != pinned_ver:
        raise ValueError(
            f"Manifest version {version!r} does not match pinned CC_AGY_CLI_VERSION={pinned_ver!r} "
            "(point CC_AGY_CLI_MANIFEST_URL at your pinned release manifest)."
        )
    if pinned_sha:
        if expected_sha and expected_sha != pinned_sha:
            raise ValueError("Manifest sha512 does not match pinned CC_AGY_CLI_SHA512.")
        expected_sha = pinned_sha
    if not archive_url.startswith(allowed_schemes) or not re.fullmatch(r"[0-9a-f]{128}", expected_sha):
        raise ValueError("Manifest contains invalid archive URL or SHA-512 digest.")

    target_dir.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="cc-agy-cli-py-") as tmp_str:
        tmp_dir = Path(tmp_str)
        archive_file = tmp_dir / ("agy.zip" if archive_url.lower().endswith(".zip") else "agy.tar.gz")
        hasher = hashlib.sha512()
        with urllib.request.urlopen(archive_url, timeout=180) as aresp, archive_file.open("wb") as out_fh:  # noqa: S310
            while True:
                chunk = aresp.read(1024 * 1024)
                if not chunk:
                    break
                hasher.update(chunk)
                out_fh.write(chunk)
        actual_sha = hasher.hexdigest().lower()
        if actual_sha != expected_sha:
            raise ValueError(
                f"SHA-512 mismatch for Antigravity CLI archive (expected {expected_sha[:16]}..., got {actual_sha[:16]}...)"
            )
        extract_dir = tmp_dir / "extract"
        extract_dir.mkdir(parents=True, exist_ok=True)
        extract_resolved = extract_dir.resolve()
        if archive_file.suffix == ".zip":
            with zipfile.ZipFile(archive_file, "r") as zf:
                for zinfo in zf.infolist():
                    dest = (extract_resolved / zinfo.filename).resolve()
                    if not dest.is_relative_to(extract_resolved):
                        raise ValueError(f"Archive path traversal blocked: {zinfo.filename!r}")
                zf.extractall(extract_resolved)
        else:
            with tarfile.open(archive_file, mode="r:gz") as tf:
                for member in tf.getmembers():
                    if not (member.isfile() or member.isdir()):
                        raise ValueError(f"Archive contains unsupported non-regular entry: {member.name!r}")
                    dest = (extract_resolved / member.name).resolve()
                    if not dest.is_relative_to(extract_resolved):
                        raise ValueError(f"Archive path traversal blocked: {member.name!r}")
                if hasattr(tarfile, "data_filter"):
                    tf.extractall(extract_resolved, filter="data")
                else:
                    tf.extractall(extract_resolved)
        bin_candidates = [
            p
            for p in extract_resolved.rglob("*")
            if p.is_file() and p.name.lower() in ("agy", "agy.exe")
        ]
        if not bin_candidates:
            raise ValueError("Extracted archive did not contain an `agy` or `agy.exe` executable.")
        extracted_bin = bin_candidates[0]
        final_bin = target_dir / MANAGED_CLI_BIN_NAME
        stage_bin = target_dir / f".{MANAGED_CLI_BIN_NAME}.stage-{secrets.token_hex(6)}"
        shutil.copy2(extracted_bin, stage_bin)
        if os.name != "nt":
            os.chmod(stage_bin, stat.S_IRWXU | stat.S_IRGRP | stat.S_IXGRP | stat.S_IROTH | stat.S_IXOTH)
        os.replace(stage_bin, final_bin)
        (target_dir / "agy.manifest.json").write_text(
            json.dumps({"version": version, "sha512": expected_sha}, indent=2) + "\n",
            encoding="utf-8",
        )
    return {"version": version, "agy_bin": str(final_bin)}


def ensure_agy_cli_installed(
    plugin_root: Path | None = None,
    *,
    env: Mapping[str, str] | None = None,
    manifest_url: str | None = None,
    configure_shell: bool = False,
    output_fn: Callable[[str], None] | None = None,
) -> dict[str, Any]:
    """Ensure the external `agy` binary is installed in `managed_agy_bin_dir`."""
    source = env if env is not None else os.environ
    pinned_ver = _clean_env_str(source, "CC_AGY_CLI_VERSION")
    if pinned_ver and is_agy_version_below_floor(pinned_ver):
        return {
            "ok": False,
            "bootstrapped": False,
            "agy_bin": None,
            "skipped_internal_binaries": [],
            "error": (
                f"Pinned CC_AGY_CLI_VERSION={pinned_ver!r} is below the minimum supported "
                f"version {MIN_SUPPORTED_AGY_CLI_VERSION!r}. Unset CC_AGY_CLI_VERSION or "
                f"pin {MIN_SUPPORTED_AGY_CLI_VERSION} or newer."
            ),
        }
    existing_bin, skipped_internal = resolve_agy_cli_binary(source)
    existing_ver: str | None = None
    if existing_bin is not None:
        existing_ver = probe_agy_cli_version(existing_bin, env=source)
        if (not pinned_ver or existing_ver == pinned_ver) and not is_agy_version_below_floor(existing_ver):
            return {
                "ok": True,
                "bootstrapped": False,
                "agy_bin": existing_bin,
                "version": existing_ver,
                "skipped_internal_binaries": skipped_internal,
            }

    explicit_override = _explicit_cli_bin_override(source)
    if explicit_override:
        override_err = (
            f"Explicit CC_AGY_CLI_BIN ({explicit_override}) is invalid or does not match pinned version; "
            "unset CC_AGY_CLI_BIN to allow automatic installation."
        )
        if existing_bin is not None and is_agy_version_below_floor(existing_ver):
            floor_err, floor_rem = format_agy_version_floor_error(existing_bin, str(existing_ver))
            override_err = f"{floor_err} {floor_rem}"
        return {
            "ok": False,
            "bootstrapped": False,
            "agy_bin": None,
            "skipped_internal_binaries": skipped_internal,
            "error": override_err,
        }

    root = Path(plugin_root).resolve() if plugin_root is not None else DEFAULT_PLUGIN_ROOT.resolve()
    installer = root / "scripts" / "install_agy_cli.sh"
    target_dir = managed_agy_bin_dir(source)

    if output_fn is not None:
        output_fn(f"  Installing standalone Antigravity CLI (`agy`) to {target_dir / MANAGED_CLI_BIN_NAME} ...")

    use_python_installer = bool(
        os.name == "nt"
        or not installer.is_file()
        or not shutil.which("bash")
        or not shutil.which("curl")
    )
    if use_python_installer:
        try:
            py_res = _install_agy_cli_pure_python(
                target_dir=target_dir,
                source=source,
                manifest_url=manifest_url,
            )
        except Exception as exc:  # noqa: BLE001
            return {
                "ok": False,
                "bootstrapped": False,
                "agy_bin": None,
                "skipped_internal_binaries": skipped_internal,
                "error": f"Pure-Python Antigravity CLI installer failed: {exc}",
            }
        with _BINARY_PROBE_LOCK:
            _BINARY_PROBE_CACHE.clear()
            _BINARY_CAPS_CACHE.clear()
            _VERSION_PROBE_CACHE.clear()
            _MINIMAL_AGENT_REJECTED_UNTIL.clear()
        resolved_py, skipped_py = resolve_agy_cli_binary(source)
        if resolved_py is None:
            return {
                "ok": False,
                "bootstrapped": False,
                "agy_bin": None,
                "skipped_internal_binaries": skipped_py,
                "error": f"Installed binary under {target_dir} did not pass external `agy` verification.",
            }
        installed_py_ver = probe_agy_cli_version(resolved_py, env=source) or py_res.get("version")
        if is_agy_version_below_floor(installed_py_ver):
            floor_err, floor_rem = format_agy_version_floor_error(resolved_py, str(installed_py_ver))
            return {
                "ok": False,
                "bootstrapped": True,
                "agy_bin": None,
                "version": installed_py_ver,
                "skipped_internal_binaries": skipped_py,
                "error": f"{floor_err} {floor_rem}",
            }
        return {
            "ok": True,
            "bootstrapped": True,
            "agy_bin": resolved_py,
            "version": installed_py_ver,
            "skipped_internal_binaries": skipped_py,
        }

    cmd = ["bash", str(installer), "--target-dir", str(target_dir), "--json"]
    effective_manifest = manifest_url or _clean_env_str(source, "CC_AGY_CLI_MANIFEST_URL")
    if effective_manifest:
        cmd.extend(["--manifest-url", effective_manifest])
    if pinned_ver:
        cmd.extend(["--version", pinned_ver])
    pinned_sha = _clean_env_str(source, "CC_AGY_CLI_SHA512")
    if pinned_sha:
        cmd.extend(["--sha512", pinned_sha])
    if configure_shell:
        cmd.append("--configure-shell")

    run_env = dict(os.environ)
    if env is not None:
        # Callers passing an explicit isolated `env` must not inherit ambient installer pins.
        for isolated_key in ("CC_AGY_CLI_MANIFEST_URL", "CC_AGY_CLI_VERSION", "CC_AGY_CLI_SHA512"):
            if source.get(isolated_key) is None:
                run_env.pop(isolated_key, None)
    run_env.update({k: str(v) for k, v in source.items() if v is not None})
    try:
        proc = subprocess.run(
            cmd,
            cwd=tempfile.gettempdir(),
            stdin=subprocess.DEVNULL,
            capture_output=True,
            text=True,
            check=False,
            timeout=180,
            env=run_env,
        )
    except (OSError, subprocess.SubprocessError) as exc:
        return {
            "ok": False,
            "bootstrapped": False,
            "agy_bin": None,
            "skipped_internal_binaries": skipped_internal,
            "error": f"Failed to execute install_agy_cli.sh: {exc}",
        }

    if proc.returncode != 0:
        detail = (proc.stderr or proc.stdout or "").strip()[-500:]
        return {
            "ok": False,
            "bootstrapped": False,
            "agy_bin": None,
            "skipped_internal_binaries": skipped_internal,
            "error": f"install_agy_cli.sh failed (exit {proc.returncode}): {detail}",
        }

    with _BINARY_PROBE_LOCK:
        _BINARY_PROBE_CACHE.clear()
        _BINARY_CAPS_CACHE.clear()
        _VERSION_PROBE_CACHE.clear()
        _MINIMAL_AGENT_REJECTED_UNTIL.clear()

    resolved_after, skipped_after = resolve_agy_cli_binary(source)
    if resolved_after is None:
        return {
            "ok": False,
            "bootstrapped": False,
            "agy_bin": None,
            "skipped_internal_binaries": skipped_after,
            "error": f"Installed binary under {target_dir} did not pass external `agy` verification.",
        }

    payload_ver: str | None = None
    for line in reversed((proc.stdout or "").splitlines()):
        line_s = line.strip()
        if line_s.startswith("{") and line_s.endswith("}"):
            try:
                parsed = json.loads(line_s)
                if isinstance(parsed, dict):
                    payload_ver = parsed.get("version")
                    break
            except ValueError:
                pass

    installed_sh_ver = probe_agy_cli_version(resolved_after, env=source) or payload_ver
    if is_agy_version_below_floor(installed_sh_ver):
        floor_err, floor_rem = format_agy_version_floor_error(resolved_after, str(installed_sh_ver))
        return {
            "ok": False,
            "bootstrapped": True,
            "agy_bin": None,
            "version": installed_sh_ver,
            "skipped_internal_binaries": skipped_after,
            "error": f"{floor_err} {floor_rem}",
        }

    return {
        "ok": True,
        "bootstrapped": True,
        "agy_bin": resolved_after,
        "version": payload_ver or installed_sh_ver,
        "skipped_internal_binaries": skipped_after,
    }


def _should_auto_install_on_call(env: Mapping[str, str] | None, source: Mapping[str, str]) -> bool:
    """Only download the 265 MB `agy` archive inside an MCP tool call when `CC_AGY_AUTO_INSTALL_CLI=1`."""
    flag = _env_flag("CC_AGY_AUTO_INSTALL_CLI", source)
    if flag is True:
        return not bool(_explicit_cli_bin_override(source))
    return False


def _resolve_or_bootstrap_agy_bin(env: Mapping[str, str] | None = None) -> str:
    source = env if env is not None else os.environ
    pinned_ver = _clean_env_str(source, "CC_AGY_CLI_VERSION")
    agy_bin, skipped_internal = resolve_agy_cli_binary(source)
    if agy_bin is not None:
        det_ver = probe_agy_cli_version(agy_bin, env=source)
        if pinned_ver and det_ver and det_ver != pinned_ver:
            raise RuntimeError(
                f"Installed Antigravity CLI (`{agy_bin}`) has version {det_ver!r}, "
                f"which does not match pinned CC_AGY_CLI_VERSION={pinned_ver!r}. "
                f"Run `CC_AGY_CLI_VERSION={pinned_ver} python3 -m server.install --install-agy-cli`."
            )
        if det_ver and is_agy_version_below_floor(det_ver):
            floor_err, floor_rem = format_agy_version_floor_error(agy_bin, det_ver)
            raise RuntimeError(f"{floor_err} {floor_rem}")
        status_check = inspect_agy_cli_offline(source)
        if status_check.get("consumer_account_detected"):
            raise RuntimeError(f"{status_check['error']} {status_check['remediation']}")
        return agy_bin

    if _should_auto_install_on_call(env, source):
        boot = ensure_agy_cli_installed(DEFAULT_PLUGIN_ROOT, env=source)
        if boot.get("ok") and boot.get("agy_bin"):
            return str(boot["agy_bin"])

    status = inspect_agy_cli_offline(source)
    err_msg = status.get("error") or "Antigravity CLI (`agy`) is not installed."
    rem = status.get("remediation") or "Run `python3 -m server.install --auth gemini-enterprise`."
    if skipped_internal and "internal" not in err_msg:
        err_msg = f"{err_msg} (skipped internal binary: {skipped_internal[0]})"
    raise RuntimeError(f"{err_msg} {rem}")


def convert_agy_usage_to_vertex(agy_usage: Mapping[str, Any] | None) -> dict[str, int]:
    """Convert `agy` `JSONUsage` into Vertex/GenAI `usage_metadata` without double-counting.

    In `agy` JSON output:
    - `input_tokens` = uncached prompt tokens
    - `cache_read_tokens` = cached prompt tokens
    - `output_tokens` = total generated tokens INCLUDING `thinking_tokens`
    - `thinking_tokens` = reasoning subset of `output_tokens`
    """
    if not isinstance(agy_usage, Mapping):
        return {
            "prompt_token_count": 0,
            "cached_content_token_count": 0,
            "candidates_token_count": 0,
            "thoughts_token_count": 0,
            "total_token_count": 0,
        }

    src_map: Mapping[str, Any] = agy_usage
    if isinstance(src_map.get("usage"), Mapping):
        src_map = src_map["usage"]

    def _first_nonneg(*keys: str) -> int:
        for key in keys:
            val = src_map.get(key)
            if val is None or isinstance(val, bool):
                continue
            try:
                return max(0, int(val))
            except (TypeError, ValueError):
                continue
        return 0

    if any(
        k in src_map
        for k in ("prompt_token_count", "candidates_token_count", "thoughts_token_count", "cached_content_token_count")
    ) and not any(k in src_map for k in ("input_tokens", "inputTokens", "output_tokens", "outputTokens")):
        p_tok = _first_nonneg("prompt_token_count", "promptTokenCount")
        c_tok = _first_nonneg("cached_content_token_count", "cachedContentTokenCount")
        o_tok = _first_nonneg("candidates_token_count", "candidatesTokenCount")
        t_tok = _first_nonneg("thoughts_token_count", "thoughtsTokenCount")
        return {
            "prompt_token_count": p_tok,
            "cached_content_token_count": c_tok,
            "candidates_token_count": o_tok,
            "thoughts_token_count": t_tok,
            "total_token_count": p_tok + o_tok + t_tok,
        }

    uncached_in = _first_nonneg("input_tokens", "inputTokens")
    cached_in = _first_nonneg("cache_read_tokens", "cacheReadTokens", "cached_read_tokens", "cachedReadTokens")
    cache_write_in = _first_nonneg(
        "cache_write_tokens",
        "cacheWriteTokens",
        "cached_write_tokens",
        "cachedWriteTokens",
    )
    raw_out = _first_nonneg("output_tokens", "outputTokens")
    think_out = _first_nonneg("thinking_tokens", "thinkingTokens", "thought_tokens", "thoughtTokens")

    prompt_tokens = uncached_in + cached_in + cache_write_in
    candidates_tokens = max(0, raw_out - think_out)
    thoughts_tokens = think_out
    total_tokens = prompt_tokens + candidates_tokens + thoughts_tokens
    return {
        "prompt_token_count": prompt_tokens,
        "cached_content_token_count": cached_in,
        "candidates_token_count": candidates_tokens,
        "thoughts_token_count": thoughts_tokens,
        "total_token_count": total_tokens,
    }


def _model_has_explicit_effort(model: str | None) -> bool:
    if not model:
        return False
    m = model.strip()
    lower = m.lower()
    if lower.endswith("-effort"):
        lower = lower[: -len("-effort")]
    if "-" in lower:
        suffix = lower.rsplit("-", 1)[-1]
        if suffix in _EFFORT_SUFFIXES:
            return True
    paren = re.search(r"\((low|medium|high|xhigh|max)\)\s*$", lower)
    return paren is not None


def map_thinking_level_to_effort(
    thinking_level: str | None,
    model: str | None = None,
) -> str | None:
    """Map plugin `thinking_level` (`MINIMAL`..`EXTRA_HIGH`) to `agy --effort`."""
    if _model_has_explicit_effort(model):
        return None
    if not thinking_level:
        return None
    norm = str(thinking_level).strip().upper().replace("-", "_")
    return _THINKING_TO_EFFORT.get(norm)


def build_agy_subprocess_env(
    env: Mapping[str, str] | None = None,
    *,
    workspace_dir: str | Path | None = None,
    cwd: str | Path | None = None,
    host_workspace_root: str | Path | None = None,
) -> dict[str, str]:
    """Build a scrubbed subprocess environment for `agy` preserving OAuth, keyring, and proxies.

    Project, quota-project, pay-as-you-go, gateway, and Bifrost variables are always removed.
    When Enterprise ADC seat mode is active (`resolve_enterprise_adc_seat`), the validated
    seat project, location, and optional tier are then set so `agy` signs in with the
    user's own ADC and reports to Gemini Enterprise Developer tools metrics.
    """
    source = env if env is not None else os.environ
    out: dict[str, str] = {}
    for k, v in source.items():
        if v is None:
            continue
        if k in _SCRUBBED_SUBPROCESS_ENV_KEYS or k in ("PWD", "OLDPWD"):
            continue
        if k.startswith(_SCRUBBED_SUBPROCESS_ENV_PREFIXES):
            continue
        if k not in _ALLOWED_SECRET_ENV_KEYS and _SCRUBBED_SECRET_ENV_RE.search(k):
            continue
        val_str = str(v)
        if k == "ANTIGRAVITY_OAUTH_TOKEN" and val_str.strip().startswith("${"):
            continue
        out[k] = val_str
    from server.worker_sandbox import git_guard_environment

    out.update(git_guard_environment())
    seat = resolve_enterprise_adc_seat(source)
    if seat["active"]:
        out["AGY_ADC_AUTH"] = "true"
        out["GOOGLE_CLOUD_PROJECT"] = seat["project"]
        out["GOOGLE_CLOUD_QUOTA_PROJECT"] = seat["project"]
        out["GOOGLE_CLOUD_LOCATION"] = seat["location"]
        if seat["user_tier"]:
            out["BAICODE_USER_TIER"] = seat["user_tier"]
    if not out.get("PATH"):
        out["PATH"] = os.environ.get("PATH") or os.defpath
    eff_ws = workspace_dir if workspace_dir is not None else cwd
    if eff_ws is not None:
        ws_path = Path(eff_ws)
        path_prefixes: list[str] = []
        nm_bin = ws_path / "node_modules" / ".bin"
        if nm_bin.is_dir():
            nm_bin_resolved = str(nm_bin.resolve())
            path_prefixes.append(nm_bin_resolved)
            if str(nm_bin) != nm_bin_resolved:
                path_prefixes.append(str(nm_bin))
        venv_bin = ws_path / ".venv" / ("Scripts" if os.name == "nt" else "bin")
        if venv_bin.is_dir():
            path_prefixes.append(str(venv_bin))
        elif host_workspace_root is not None:
            host_venv_bin = Path(host_workspace_root) / ".venv" / ("Scripts" if os.name == "nt" else "bin")
            if host_venv_bin.is_dir():
                path_prefixes.append(str(host_venv_bin.resolve()))
        if path_prefixes:
            cur_path = out.get("PATH") or ""
            prefix_joined = os.pathsep.join(path_prefixes)
            out["PATH"] = f"{prefix_joined}{os.pathsep}{cur_path}" if cur_path else prefix_joined
    out.pop("_AGY_SPAWN_COOKIE", None)
    # Lets scripts/hook_adapter.py skip the orchestrator's guards inside plugin-spawned workers.
    out[WORKER_ENV_MARKER] = "1"
    out["NO_COLOR"] = "1"
    out.setdefault("TERM", "dumb")
    return out


def _custom_config_dir_args(env: Mapping[str, str] | None = None) -> list[str]:
    source = env if env is not None else os.environ
    explicit_cfg = _clean_env_str(source, "CC_AGY_CLI_CONFIG_DIR")
    if not explicit_cfg:
        return []
    cfg_path = Path(explicit_cfg).expanduser().resolve()
    return ["--gemini_dir", str(cfg_path.parent), "--app_data_dir", cfg_path.name]


_DENIED_TOOL_KINDS: dict[str, str] = {
    "run_command": "command",
    "run_terminal_command": "command",
    "bash": "command",
    "shell": "command",
    "read_file": "read",
    "view_file": "read",
    "write_file": "write",
    "write_to_file": "write",
    "edit_file": "edit",
    "replace_in_file": "edit",
    "replace_file_content": "edit",
}
_DENIED_NAME_KEYS = ("tool_name", "tool", "name", "action")
_DENIED_ARG_CONTAINER_KEYS = ("parameters", "args", "arguments", "input")
_DENIED_COMMAND_KEYS = ("CommandLine", "command", "command_line", "cmd")
_DENIED_PATH_KEYS = ("Path", "path", "file_path", "AbsolutePath", "TargetFile", "target_file")
_DENIED_WORKDIR_KEYS = ("Cwd", "cwd", "workdir", "working_directory")
_DENIED_REASON_KEYS = ("reason", "message", "policy", "description")
_DENIED_FIELD_MAX_CHARS = 2000


def _first_text(mapping: Mapping[str, Any], keys: Sequence[str]) -> str:
    for key in keys:
        val = mapping.get(key)
        if isinstance(val, str) and val.strip():
            return val.strip()[:_DENIED_FIELD_MAX_CHARS]
    return ""


def normalize_denied_actions(
    raw_denied: Sequence[Any] | None,
    tool_calls: Sequence[Mapping[str, Any]],
    *,
    step_indexes: Sequence[int] | None = None,
    conversation_id: str | None = None,
) -> list[dict[str, Any]]:
    """Turn `agy`'s raw `denied_actions` into compact records a Lead agent can act on.

    Each denied entry is matched to at most one recorded tool call, and each tool call is
    claimed at most once, so a turn that denies several tools keeps them apart. Matching
    tries the entry's step index, then its tool name (latest unclaimed call first), then
    falls back to the latest unclaimed call. `correlation` records which rule matched
    (`step_index`, `tool_name`, `position`, or `none`) so callers can judge confidence.
    File contents are never copied into the record.

    Args:
        raw_denied: The `denied_actions` list from the `result` frame.
        tool_calls: Tool calls recorded for the turn, each with `name` and `args`.
        step_indexes: Step index of each tool call, aligned with `tool_calls`.
        conversation_id: The `agy` conversation to resume after the user decides.

    Returns:
        One dict per denied entry with `tool`, `kind`, `correlation`, and, when known,
        `command`, `path`, `workdir`, `reason`, and `agy_conversation_id`.
    """
    records: list[dict[str, Any]] = []
    claimed: set[int] = set()
    aligned_steps = list(step_indexes) if step_indexes is not None and len(step_indexes) == len(tool_calls) else None

    for entry in raw_denied or []:
        fields: Mapping[str, Any] = entry if isinstance(entry, Mapping) else {}
        entry_tool = _first_text(fields, _DENIED_NAME_KEYS)
        raw_step = fields.get("step_index", fields.get("step"))
        entry_step = raw_step if isinstance(raw_step, int) and not isinstance(raw_step, bool) else None

        match_idx: int | None = None
        correlation = "none"
        if entry_step is not None and aligned_steps is not None:
            for idx, step in enumerate(aligned_steps):
                if idx not in claimed and step == entry_step and (
                    not entry_tool or str(tool_calls[idx].get("name") or "") == entry_tool
                ):
                    match_idx, correlation = idx, "step_index"
                    break
        if match_idx is None and entry_tool:
            for idx in range(len(tool_calls) - 1, -1, -1):
                if idx not in claimed and str(tool_calls[idx].get("name") or "") == entry_tool:
                    match_idx, correlation = idx, "tool_name"
                    break
        if match_idx is None and not entry_tool and entry_step is None:
            for idx in range(len(tool_calls) - 1, -1, -1):
                if idx not in claimed:
                    match_idx, correlation = idx, "position"
                    break

        merged_args: dict[str, Any] = {}
        tool_name = entry_tool
        if match_idx is not None:
            claimed.add(match_idx)
            matched_call = tool_calls[match_idx]
            tool_name = tool_name or str(matched_call.get("name") or "")
            call_args = matched_call.get("args")
            if isinstance(call_args, Mapping):
                merged_args.update(call_args)
        for container_key in _DENIED_ARG_CONTAINER_KEYS:
            container = fields.get(container_key)
            if isinstance(container, Mapping):
                merged_args.update(container)
        for key, val in fields.items():
            if isinstance(val, str) and key not in _DENIED_NAME_KEYS:
                merged_args.setdefault(key, val)

        reason = _first_text(fields, _DENIED_REASON_KEYS)
        if not reason and isinstance(entry, str) and entry.strip():
            reason = entry.strip()[:_DENIED_FIELD_MAX_CHARS]

        record: dict[str, Any] = {
            "tool": tool_name or "unknown",
            "kind": _DENIED_TOOL_KINDS.get(tool_name, "other"),
            "correlation": correlation,
        }
        for out_key, arg_keys in (
            ("command", _DENIED_COMMAND_KEYS),
            ("path", _DENIED_PATH_KEYS),
            ("workdir", _DENIED_WORKDIR_KEYS),
        ):
            text = _first_text(merged_args, arg_keys)
            if text:
                record[out_key] = text
        if reason:
            record["reason"] = reason
        if conversation_id:
            record["agy_conversation_id"] = conversation_id
        records.append(record)
    return records


def _is_google_url_host(host: str) -> bool:
    cleaned = host.strip(".").lower()
    return any(cleaned == suffix or cleaned.endswith(f".{suffix}") for suffix in _GOOGLE_URL_HOST_SUFFIXES)


def _is_non_agy_tool_or_policy_error(lower: str) -> bool:
    """Return True for third-party tool 401/403s or GCP VPC-SC/IAM policy denials (not broken OAuth sign-in)."""
    if any(pat in lower for pat in _POLICY_OR_IAM_DENIAL_PATTERNS):
        return True
    if _GOOGLE_AUTH_HOST_OR_EXPLICIT_RE.search(lower):
        return False
    if _THIRD_PARTY_AUTH_HOST_RE.search(lower):
        return True
    url_hosts = _EXPLICIT_HTTP_URL_HOST_RE.findall(lower)
    if url_hosts and not any(_is_google_url_host(host) for host in url_hosts):
        return True
    return any(pat in lower for pat in _NON_AGY_TOOL_AUTH_PATTERNS)


def is_agy_auth_error(message: str) -> bool:
    """Return True if `message` indicates missing, expired, or unauthorized `agy` OAuth credentials."""
    lower = (message or "").lower()
    if any(qpat in lower for qpat in _QUOTA_OR_TRANSIENT_PATTERNS):
        return False
    if _is_non_agy_tool_or_policy_error(lower):
        return False
    if any(pat in lower for pat in _AUTH_ERROR_PATTERNS):
        return True
    return bool(_AUTH_CONTEXT_HTTP_RE.search(lower))


def is_agy_oauth_credential_rejected(message: str) -> bool:
    """Return True only when `message` specifically indicates rejected/missing/expired Google OAuth credentials.

    Stricter than `is_agy_auth_error`: never triggers on HTTP 403, IAM/VPC-SC `PermissionDenied`,
    `accessNotConfigured`, third-party tool errors, or bare `"unauthorized"` without Google/OAuth
    context, so recording `cc-agy-auth-failed` cannot invalidate a healthy sign-in.
    """
    lower = (message or "").lower()
    if any(qpat in lower for qpat in _QUOTA_OR_TRANSIENT_PATTERNS):
        return False
    if _is_non_agy_tool_or_policy_error(lower):
        return False
    if re.search(r"\b403\b", lower):
        return False
    if any(pat in lower for pat in _OAUTH_CREDENTIAL_REJECTED_PATTERNS):
        return True
    return bool(_OAUTH_REJECTED_HTTP_401_RE.search(lower))


def _extract_available_models(error_text: str) -> list[str]:
    if "Available models:" not in error_text:
        return []
    after = error_text.split("Available models:", 1)[1]
    entries: list[str] = []
    for raw_line in after.splitlines():
        if not raw_line.strip():
            if entries:
                break
            continue
        if raw_line.startswith((" ", "\t", "-", "*", "•")):
            item = re.sub(r"^(?:[-*•]|\d+[.)])\s+", "", raw_line.strip()).strip("`'\"")
            if item:
                entries.append(item)
        elif entries:
            break
    return entries


def select_fallback_agy_model(
    requested_model: str,
    requested_effort: str | None,
    available_models: Sequence[str],
) -> str | None:
    """Select the closest Gemini model from `agy`'s `Available models:` catalog."""
    from server.regions import is_fast_workhorse_model

    if not available_models:
        return None
    req_low = (requested_model or "").lower()
    want_fast = is_fast_workhorse_model(req_low)
    want_pro = ("carbon" in req_low) or ("neon" in req_low) or ("pro" in req_low) or not want_fast
    eff_low = (requested_effort or "").strip().lower()

    best_score: tuple[int, int, int, int, int] | None = None
    best_entry: str | None = None

    for entry in available_models:
        low = entry.lower()
        if "gemini" not in low:
            continue
        if "lite" in low and "lite" not in req_low:
            continue
        is_fast = is_fast_workhorse_model(low)
        is_frontier = ("carbon" in low) or ("neon" in low) or ("pro" in low)
        if want_fast and not is_fast:
            continue
        if want_pro and not want_fast and not is_frontier:
            continue

        ver_match = re.search(r"gemini[\s\-]*(\d+)(?:\.(\d+))?", low)
        major = int(ver_match.group(1)) if ver_match else 0
        minor = int(ver_match.group(2)) if (ver_match and ver_match.group(2)) else 0
        family_bonus = 1 if any(fam in req_low and fam in low for fam in ("carbon", "neon", "hydrogen")) else 0

        eff_bonus = 0
        if eff_low:
            if f"({eff_low})" in low or low.endswith(f"-{eff_low}"):
                eff_bonus = 2
        elif "(medium)" in low or low.endswith("-medium") or "(high)" in low or low.endswith("-high"):
            eff_bonus = 1

        base_clean_bonus = 0 if _model_has_explicit_effort(entry) else 1
        score = (family_bonus, major, minor, eff_bonus, base_clean_bonus)
        if best_score is None or score > best_score:
            best_score = score
            best_entry = entry

    return best_entry


def _close_proc_pipes_safely(
    proc: subprocess.Popen[Any],
    *,
    stdout_thread: threading.Thread | None = None,
    stderr_thread: threading.Thread | None = None,
) -> None:
    """Close subprocess pipes only when no reader thread is blocked in `.read()`/`.readline()`.

    Calling `BufferedReader.close()` from another thread while a reader thread holds the buffer's
    internal C lock deadlocks Python indefinitely if an unkilled child still holds the write fd.
    """
    if proc.stdin is not None:
        try:
            proc.stdin.close()
        except Exception:
            pass
    if proc.stdout is not None and (stdout_thread is None or not stdout_thread.is_alive()):
        try:
            proc.stdout.close()
        except Exception:
            pass
    if proc.stderr is not None and (stderr_thread is None or not stderr_thread.is_alive()):
        try:
            proc.stderr.close()
        except Exception:
            pass


def _snapshot_pipe_inodes(proc: subprocess.Popen[Any]) -> set[tuple[int, int]]:
    inodes: set[tuple[int, int]] = set()
    for pipe in (proc.stdout, proc.stderr):
        if pipe is None:
            continue
        try:
            st = os.fstat(pipe.fileno())
            inodes.add((st.st_dev, st.st_ino))
        except Exception:
            pass
    return inodes


def _find_pipe_or_cookie_survivors(
    *,
    pipe_inodes: set[tuple[int, int]] | None,
    spawn_cookie: str,
    exclude_pid: int,
) -> set[int]:
    """Locate detached (`setsid`) descendants that still hold our stdout/stderr pipes or spawn cookie."""
    found: set[int] = set()
    if os.name == "nt":
        return found
    from server.agy_runner import _proc_fs_available, _ps_pid_matches_save_dir, _ps_process_table

    cookie_token = f"_AGY_SPAWN_COOKIE={spawn_cookie}" if spawn_cookie else ""
    if _proc_fs_available():
        try:
            for entry in Path("/proc").iterdir():
                if not entry.name.isdigit():
                    continue
                pid = int(entry.name)
                if pid == exclude_pid:
                    continue
                if pipe_inodes:
                    matched_pipe = False
                    for fd_num in (1, 2):
                        try:
                            st = os.stat(f"/proc/{pid}/fd/{fd_num}")
                            if (st.st_dev, st.st_ino) in pipe_inodes:
                                found.add(pid)
                                matched_pipe = True
                                break
                        except OSError:
                            continue
                    if matched_pipe:
                        continue
                if cookie_token:
                    try:
                        raw_env = (entry / "environ").read_bytes()
                        if cookie_token.encode("utf-8") in raw_env:
                            found.add(pid)
                    except OSError:
                        continue
        except OSError:
            pass
        return found

    if cookie_token:
        for pid, (_ppid, state, args_s) in _ps_process_table(include_args=True).items():
            if pid == exclude_pid or state.upper().startswith("Z"):
                continue
            if _ps_pid_matches_save_dir(pid, cookie_token, args_s):
                found.add(pid)
    return found


def _scan_process_tree(
    root_pid: int,
    *,
    pipe_inodes: set[tuple[int, int]] | None,
    spawn_cookie: str,
    exclude_pid: int,
) -> set[int]:
    """Find `root_pid`'s descendants plus processes holding our pipes or spawn cookie.

    On Linux this reads `/proc` once. Elsewhere it falls back to the `ps`-based helpers.
    """
    from server.agy_runner import _collect_descendant_pids, _proc_fs_available, _read_proc_ppid_and_state

    if not _proc_fs_available():
        found = set(_collect_descendant_pids({root_pid}, exclude_pid=exclude_pid))
        found.update(
            _find_pipe_or_cookie_survivors(pipe_inodes=pipe_inodes, spawn_cookie=spawn_cookie, exclude_pid=exclude_pid)
        )
        return found

    cookie = f"_AGY_SPAWN_COOKIE={spawn_cookie}".encode("utf-8") if spawn_cookie else b""
    children: dict[int, list[int]] = {}
    found = set()
    try:
        entries = list(Path("/proc").iterdir())
    except OSError:
        return found
    for entry in entries:
        if not entry.name.isdigit():
            continue
        pid = int(entry.name)
        if pid == exclude_pid:
            continue
        ppid, state = _read_proc_ppid_and_state(pid)
        if ppid is None or state == "Z":
            continue
        children.setdefault(ppid, []).append(pid)
        if pipe_inodes:
            for fd_num in (1, 2):
                try:
                    st = os.stat(f"/proc/{pid}/fd/{fd_num}")
                except OSError:
                    continue
                if (st.st_dev, st.st_ino) in pipe_inodes:
                    found.add(pid)
                    break
        if cookie and pid not in found:
            try:
                if cookie in (entry / "environ").read_bytes():
                    found.add(pid)
            except OSError:
                pass
    frontier = [root_pid]
    while frontier:
        parent = frontier.pop()
        for child in children.get(parent, []):
            if child not in found:
                found.add(child)
                frontier.append(child)
    return found


def _terminate_process_tree(
    proc: subprocess.Popen[Any],
    *,
    spawn_cookie: str = "",
    pipe_inodes: set[tuple[int, int]] | None = None,
) -> None:
    """Terminate `proc`, its POSIX process group, and any detached `setsid` descendants.

    The process table is scanned once per call, and a tree that was already fully reaped
    is not scanned again on later calls for the same process.
    """
    if getattr(proc, "_cc_agy_tree_reaped", False) and proc.poll() is not None:
        return
    try:
        if os.name != "nt":
            from server.agy_runner import _pid_is_alive_non_zombie

            my_pid = os.getpid()
            extra_pids = _scan_process_tree(
                proc.pid, pipe_inodes=pipe_inodes, spawn_cookie=spawn_cookie, exclude_pid=my_pid
            )
            extra_pids.discard(proc.pid)
            extra_pids.discard(my_pid)

            pgid_alive = True
            try:
                os.killpg(proc.pid, signal.SIGTERM)
            except OSError:
                pgid_alive = False

            for ep in list(extra_pids):
                try:
                    os.killpg(ep, signal.SIGTERM)
                except OSError:
                    pass
                try:
                    os.kill(ep, signal.SIGTERM)
                except OSError:
                    pass

            if proc.poll() is None:
                try:
                    proc.wait(timeout=0.4)
                except subprocess.TimeoutExpired:
                    pass
            elif pgid_alive or extra_pids:
                deadline_term = time.monotonic() + 0.25
                while time.monotonic() < deadline_term:
                    if not any(_pid_is_alive_non_zombie(ep) for ep in extra_pids):
                        break
                    time.sleep(0.02)

            if pgid_alive or proc.poll() is None:
                try:
                    os.killpg(proc.pid, signal.SIGKILL)
                except OSError:
                    pass
            for ep in list(extra_pids):
                if _pid_is_alive_non_zombie(ep):
                    try:
                        os.killpg(ep, signal.SIGKILL)
                    except OSError:
                        pass
                    try:
                        os.kill(ep, signal.SIGKILL)
                    except OSError:
                        pass
            if proc.poll() is None:
                try:
                    proc.wait(timeout=1.0)
                except subprocess.TimeoutExpired:
                    pass
            if proc.poll() is not None and not any(_pid_is_alive_non_zombie(ep) for ep in extra_pids):
                try:
                    proc._cc_agy_tree_reaped = True  # type: ignore[attr-defined]
                except AttributeError:
                    pass
        else:
            if proc.poll() is None:
                proc.terminate()
                try:
                    proc.wait(timeout=0.5)
                except subprocess.TimeoutExpired:
                    proc.kill()
                    try:
                        proc.wait(timeout=1.0)
                    except subprocess.TimeoutExpired:
                        pass
    except OSError:
        pass


def _is_read_only_worker_request(request: Mapping[str, Any]) -> bool:
    from server.agy_runner import is_read_only_tool_set

    return is_read_only_tool_set(
        request.get("enabled_tools"),
        request.get("disabled_tools"),
    )


def _format_cli_worker_prompt(
    prompt: str,
    *,
    system_prompt: str | None,
    allowed_paths: Sequence[str] | None,
    read_only: bool,
    is_followup: bool,
) -> str:
    if is_followup:
        return prompt
    guard_lines = [
        "[Execution Guardrails]",
        "- Stay strictly inside the current workspace directory; never run `git commit`, `git reset`, `git checkout`, or `git push`.",
    ]
    if read_only:
        guard_lines.append("- Read-only task: do NOT create, modify, or delete any files.")
    elif allowed_paths:
        joined = ", ".join(str(p) for p in allowed_paths[:20])
        guard_lines.append(f"- Allowed file scope: {joined}. Do not modify files outside this scope.")
    guard_lines.append("- Keep your final summary concise (under 250 words) listing files changed and checks run.")
    header = "\n".join(guard_lines)
    if system_prompt and system_prompt.strip():
        return f"{system_prompt.strip()}\n\n{header}\n\n{prompt}"
    return f"{header}\n\n{prompt}"


def _format_auth_remediation(raw_err: str, agy_bin: str, env: Mapping[str, str] | None = None) -> str:
    cfg_dir = agy_cli_config_dir(env)
    return (
        f"Gemini Enterprise `agy` CLI authentication failed: {raw_err.strip()}. "
        f"Run `/cc-agy-plugin:login` in Claude Code {_terminal_signin_fallback(env)}: "
        "it repairs a saved token that agy rejects, or prints "
        "a one-click sign-in link (use `/cc-agy-plugin:login --force` or `agy_signin.sh --force` "
        "to always start a fresh sign-in). "
        f"Credentials are stored in `{cfg_dir}`. Do not use `{agy_bin} -p` to sign in: print mode gives "
        "up after 60 seconds on a headless machine."
    )


def _merge_usage(acc: dict[str, int], turn_usage: Mapping[str, int]) -> None:
    for k in _USAGE_KEYS:
        acc[k] = acc.get(k, 0) + int(turn_usage.get(k, 0) or 0)


def _sum_step_usages(step_usages: Mapping[int, dict[str, int]]) -> dict[str, int]:
    acc = convert_agy_usage_to_vertex(None)
    for u in step_usages.values():
        _merge_usage(acc, u)
    return acc


def _start_stdin_writer(proc: subprocess.Popen[bytes], prompt_text: str) -> threading.Thread:
    """Spawn a daemon thread that writes `prompt_text` (UTF-8) to `proc.stdin` and closes the pipe."""

    def _write_stdin() -> None:
        if proc.stdin is None:
            return
        try:
            proc.stdin.write(prompt_text.encode("utf-8"))
            proc.stdin.flush()
        except (OSError, ValueError):
            pass
        finally:
            try:
                proc.stdin.close()
            except Exception:
                pass

    thread = threading.Thread(target=_write_stdin, daemon=True)
    thread.start()
    return thread


_STDERR_MAX_CAPTURE_BYTES = 256 * 1024
_STDOUT_JSON_MAX_CAPTURE_BYTES = 64 * 1024 * 1024
_STREAM_NON_RESULT_LINE_MAX_BYTES = 2 * 1024 * 1024
_STREAM_LINE_QUEUE_SOFT_MAX = 10_000
_TERMINAL_RESULT_LINE_RE = re.compile(rb'(?<!\\)"(?:event|type)"\s*:\s*"result"', re.IGNORECASE)
_NON_RESULT_TOP_KIND_RE = re.compile(rb'^\s*\{\s*"(?:event|type)"\s*:\s*"(?!result")', re.IGNORECASE)
_NON_DELTA_STEP_HINT_RE = re.compile(rb'(?<!\\)"(?:usage|tool_info|tool_name|tool_use)"')


def _is_terminal_ndjson_line(raw_line: bytes, *, is_complete: bool = True) -> bool:
    """Return True only when the top-level JSON event/type is `result` (ignoring nested objects)."""
    if _TERMINAL_RESULT_LINE_RE.search(raw_line) is None:
        return False
    if _NON_RESULT_TOP_KIND_RE.match(raw_line) is not None:
        return False
    if is_complete and len(raw_line) <= _STDOUT_JSON_MAX_CAPTURE_BYTES:
        try:
            evt = json.loads(raw_line.decode("utf-8", errors="replace"))
        except ValueError:
            return False
        if not isinstance(evt, dict):
            return False
        return str(evt.get("event") or evt.get("type") or "").strip().lower() == "result"
    return True


def _compact_oversized_stream_line(raw_line: bytes) -> bytes | None:
    """Salvage lightweight `usage`, `tool_info.name`, and `step_index` from an oversized frame."""
    try:
        evt = json.loads(raw_line.decode("utf-8", errors="replace"))
    except ValueError:
        return None
    if not isinstance(evt, dict):
        return None
    kind = str(evt.get("event") or evt.get("type") or "").strip().lower()
    compact: dict[str, Any] = {}
    if isinstance(evt.get("conversation_id"), str) and evt["conversation_id"]:
        compact["conversation_id"] = evt["conversation_id"]
    if kind == "step_update" and isinstance(evt.get("step_update"), dict):
        su = evt["step_update"]
        su_out: dict[str, Any] = {}
        if isinstance(su.get("conversation_id"), str) and su["conversation_id"]:
            su_out["conversation_id"] = su["conversation_id"]
        if isinstance(su.get("step_index"), int) and not isinstance(su.get("step_index"), bool):
            su_out["step_index"] = su["step_index"]
        if isinstance(su.get("usage"), dict):
            su_out["usage"] = su["usage"]
        t_info = su.get("tool_info")
        if isinstance(t_info, dict) and isinstance(t_info.get("name"), str) and t_info["name"]:
            su_out["tool_info"] = {"name": t_info["name"]}
        elif isinstance(su.get("tool_name"), str) and su["tool_name"]:
            su_out["tool_name"] = su["tool_name"]
        if not su_out:
            return None
        compact["type"] = "step_update"
        compact["step_update"] = su_out
        return json.dumps(compact, separators=(",", ":")).encode("utf-8") + b"\n"
    if kind == "assistant" and isinstance(evt.get("message"), dict):
        content = evt["message"].get("content")
        if isinstance(content, list):
            blocks = [
                {"type": "tool_use", "name": b["name"]}
                for b in content
                if isinstance(b, dict) and b.get("type") == "tool_use" and isinstance(b.get("name"), str)
            ]
            if blocks:
                compact["type"] = "assistant"
                compact["message"] = {"content": blocks}
                return json.dumps(compact, separators=(",", ":")).encode("utf-8") + b"\n"
    return None


def _start_pipe_chunk_drainer(
    stream: Any,
    chunks: list[bytes],
    *,
    max_bytes: int | None = None,
    keep_tail: bool = True,
    truncated: threading.Event | None = None,
) -> threading.Thread:
    """Spawn a daemon thread that drains `stream` until EOF while keeping retained bytes bounded.

    Always reads until EOF so the child process never blocks on a full OS pipe. When `max_bytes`
    is exceeded and `keep_tail=True`, publishes the leading and trailing halves around a marker
    incrementally (and on EOF) so open pipes still surface recent trailing errors; when
    `keep_tail=False`, stops storing extra bytes and sets `truncated` so callers can fail
    explicitly instead of parsing spliced JSON.
    """
    head_limit = (max_bytes // 2) if (max_bytes is not None and max_bytes > 0) else 0
    tail_limit = (max_bytes - head_limit) if (max_bytes is not None and max_bytes > 0) else 0

    def _drain() -> None:
        assert stream is not None
        read_fn = getattr(stream, "read1", stream.read)
        stored = 0
        overflowed = False
        dropped = 0
        head_bytes = b""
        tail = bytearray()

        def _publish_overflow() -> None:
            marker = f"\n...[truncated {dropped} bytes]...\n".encode("ascii")
            chunks[:] = [head_bytes, marker, bytes(tail)]

        try:
            while True:
                chunk = read_fn(8192)
                if not chunk:
                    break
                if max_bytes is None:
                    chunks.append(chunk)
                    continue
                if not overflowed and stored + len(chunk) <= max_bytes:
                    chunks.append(chunk)
                    stored += len(chunk)
                    continue
                if not overflowed:
                    overflowed = True
                    if truncated is not None:
                        truncated.set()
                    if keep_tail and max_bytes > 0:
                        combined = b"".join(chunks) + chunk
                        head_bytes = combined[:head_limit]
                        tail_start = max(head_limit, len(combined) - tail_limit)
                        tail = bytearray(combined[tail_start:])
                        dropped = len(combined) - len(head_bytes) - len(tail)
                        _publish_overflow()
                    else:
                        dropped = len(chunk)
                    continue
                if keep_tail and tail_limit > 0:
                    tail.extend(chunk)
                    excess = len(tail) - tail_limit
                    if excess > 0:
                        del tail[:excess]
                        dropped += excess
                    _publish_overflow()
                else:
                    dropped += len(chunk)
        except (OSError, ValueError):
            pass
        finally:
            if overflowed and keep_tail and max_bytes is not None:
                _publish_overflow()

    thread = threading.Thread(target=_drain, daemon=True)
    thread.start()
    return thread


def _compute_conversation_turn_delta(
    *,
    turn_usage: Mapping[str, int],
    step_usage_sum: Mapping[str, int],
    cur_num_turns: int,
    base_usage: Mapping[str, int] | None,
    base_turns: int,
    had_resumed_conversation: bool,
) -> tuple[dict[str, int], dict[str, int], int, bool]:
    """Compute `(delta_usage, updated_cum_usage, updated_turns, unknown_cumulative_baseline)`.

    `agy --conversation` builds `JSONOutput` from `session.Snapshot()` across all trajectory steps
    (`num_turns > 1`), so `turn_usage` is cumulative when `cur_num_turns > base_turns` and every
    counter is `>= base_usage`. If any counter shrinks (e.g. a mock or CLI build reporting per-turn
    numbers despite `num_turns > 1`), treat `turn_usage` as already per-turn so Turn-1 tokens are
    never lost.
    """
    clean_turn = {k: max(0, int(turn_usage.get(k, 0) or 0)) for k in _USAGE_KEYS}
    eff_turns = max(cur_num_turns, base_turns + 1 if had_resumed_conversation else 1)

    if base_usage is not None:
        clean_base = {k: max(0, int(base_usage.get(k, 0) or 0)) for k in _USAGE_KEYS}
        is_monotonic_cumulative = (
            cur_num_turns > max(0, base_turns)
            and cur_num_turns > 1
            and all(clean_turn[k] >= clean_base[k] for k in _USAGE_KEYS)
        )
        if is_monotonic_cumulative:
            delta = {k: max(0, clean_turn[k] - clean_base[k]) for k in _USAGE_KEYS}
            delta["total_token_count"] = (
                delta["prompt_token_count"] + delta["candidates_token_count"] + delta["thoughts_token_count"]
            )
            return delta, dict(clean_turn), eff_turns, False

        cum = dict(clean_base)
        _merge_usage(cum, clean_turn)
        return dict(clean_turn), cum, eff_turns, False

    if had_resumed_conversation and cur_num_turns > 1:
        step_tot = int(step_usage_sum.get("total_token_count", 0) or 0)
        if step_tot > 0:
            delta_from_steps = {k: max(0, int(step_usage_sum.get(k, 0) or 0)) for k in _USAGE_KEYS}
            return delta_from_steps, dict(clean_turn), eff_turns, False
        return dict(clean_turn), dict(clean_turn), eff_turns, True

    return dict(clean_turn), dict(clean_turn), eff_turns, False


def _run_stream_json_turn(
    *,
    agy_bin: str,
    prompt_text: str,
    cwd: str,
    model: str,
    effort: str | None,
    mode: str,
    skip_permissions: bool,
    conversation_id: str | None,
    timeout_seconds: float,
    register_cancel: Callable[[Callable[[], None]], None] | None,
    max_tool_calls: int | None = None,
    max_total_tokens: int | None = None,
    prior_tool_calls_count: int = 0,
    prior_tokens_count: int = 0,
    env: Mapping[str, str] | None = None,
    sandbox_prefix: Sequence[str] = (),
    use_agy_sandbox: bool = False,
    progress_path: str | Path | None = None,
    host_workspace_root: str | Path | None = None,
) -> dict[str, Any]:
    if not prompt_text or not prompt_text.strip():
        raise ValueError("Worker prompt cannot be empty.")
    timeout_sec = max(0.05, float(timeout_seconds))
    print_timeout_arg, watchdog_sec = _compute_print_timeout_and_watchdog(timeout_sec)

    cmd: list[str] = [
        *sandbox_prefix,
        agy_bin,
        *_custom_config_dir_args(env),
        "--output-format",
        "stream-json",
        "--disable-slash-commands",
        "--mode",
        mode,
        "--print-timeout",
        print_timeout_arg,
    ]
    settings_enforced = mode == "plan" and supports_agy_settings_flag(agy_bin, env=env)
    if settings_enforced:
        cmd.extend(["--settings", _build_ephemeral_settings_json(allow_read_file=True)])
    if use_agy_sandbox:
        cmd.append("--sandbox")
    if skip_permissions:
        cmd.append("--dangerously-skip-permissions")
    if model:
        cmd.extend(["--model", model])
    if effort:
        cmd.extend(["--effort", effort])
    if conversation_id:
        cmd.extend(["--conversation", conversation_id])

    spawn_cookie = secrets.token_hex(16)
    sub_env = build_agy_subprocess_env(env, workspace_dir=cwd, host_workspace_root=host_workspace_root)
    sub_env["_AGY_SPAWN_COOKIE"] = spawn_cookie

    proc = subprocess.Popen(
        cmd,
        cwd=cwd,
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        start_new_session=(os.name != "nt"),
        env=sub_env,
    )
    pipe_inodes = _snapshot_pipe_inodes(proc)

    cancelled_or_timed_out = threading.Event()
    timed_out_flag = threading.Event()
    budget_stop_reason: list[str] = []

    def _cancel_proc() -> None:
        cancelled_or_timed_out.set()
        _terminate_process_tree(proc, spawn_cookie=spawn_cookie, pipe_inodes=pipe_inodes)

    if callable(register_cancel):
        register_cancel(_cancel_proc)

    def _on_timeout() -> None:
        timed_out_flag.set()
        _cancel_proc()

    timer = threading.Timer(watchdog_sec, _on_timeout)
    timer.daemon = True
    timer.start()

    stderr_chunks: list[bytes] = []
    line_q: queue.Queue[bytes | None] = queue.Queue()

    stream_result_truncated = threading.Event()

    def _drain_stdout_lines() -> None:
        assert proc.stdout is not None
        try:
            while True:
                ln = proc.stdout.readline(_STDOUT_JSON_MAX_CAPTURE_BYTES)
                if not ln:
                    break
                if len(ln) >= _STDOUT_JSON_MAX_CAPTURE_BYTES and not ln.endswith(b"\n"):
                    # Discard the remainder of a runaway line without blocking EOF; mark truncation
                    # so an oversized terminal `result` frame fails closed instead of returning ok=True.
                    non_result_top = _NON_RESULT_TOP_KIND_RE.match(ln) is not None
                    saw_result = False if non_result_top else _is_terminal_ndjson_line(ln, is_complete=False)
                    prev_tail = ln[-64:]
                    while True:
                        extra = proc.stdout.readline(65536)
                        if not extra:
                            break
                        if not non_result_top and not saw_result and _is_terminal_ndjson_line(prev_tail + extra, is_complete=False):
                            saw_result = True
                        prev_tail = extra[-64:]
                        if extra.endswith(b"\n"):
                            break
                    if saw_result:
                        stream_result_truncated.set()
                    continue
                is_terminal = _is_terminal_ndjson_line(ln)
                if not is_terminal:
                    over_size = len(ln) > _STREAM_NON_RESULT_LINE_MAX_BYTES
                    over_queue = line_q.qsize() >= _STREAM_LINE_QUEUE_SOFT_MAX
                    if over_size or over_queue:
                        if _NON_DELTA_STEP_HINT_RE.search(ln) is not None:
                            compacted = _compact_oversized_stream_line(ln)
                            if compacted is not None:
                                line_q.put(compacted)
                        continue
                line_q.put(ln)
        except (OSError, ValueError):
            pass
        finally:
            line_q.put(None)

    t_out = threading.Thread(target=_drain_stdout_lines, daemon=True)
    t_out.start()
    t_err = _start_pipe_chunk_drainer(
        proc.stderr, stderr_chunks, max_bytes=_STDERR_MAX_CAPTURE_BYTES, keep_tail=True
    )
    t_in = _start_stdin_writer(proc, prompt_text)

    resolved_conv_id = conversation_id or ""
    step_tool_calls: list[dict[str, Any]] = []
    step_tool_indexes: list[int] = []
    seen_step_tools: dict[tuple[int, str], int] = {}
    step_usages: dict[int, dict[str, int]] = {}
    fallback_tool_calls: list[dict[str, Any]] = []
    thoughts: list[str] = []
    delta_text_parts: list[str] = []
    assistant_text_parts: list[str] = []
    final_result_obj: dict[str, Any] | None = None
    final_result_event: dict[str, Any] | None = None
    got_result_frame = False
    auto_step_seq = -1
    deadline = time.monotonic() + watchdog_sec

    def _check_live_budgets() -> bool:
        if max_tool_calls is not None and max_tool_calls > 0:
            active_calls = len(step_tool_calls) if step_tool_calls else len(fallback_tool_calls)
            live_calls = prior_tool_calls_count + active_calls
            if live_calls > max_tool_calls:
                budget_stop_reason.append("MAX_TOOL_CALLS_EXCEEDED")
                _terminate_process_tree(proc, spawn_cookie=spawn_cookie, pipe_inodes=pipe_inodes)
                return True
        if max_total_tokens is not None and max_total_tokens > 0 and step_usages:
            live_toks = prior_tokens_count + _sum_step_usages(step_usages)["total_token_count"]
            if live_toks > max_total_tokens:
                budget_stop_reason.append("MAX_TOTAL_TOKENS_EXCEEDED")
                _terminate_process_tree(proc, spawn_cookie=spawn_cookie, pipe_inodes=pipe_inodes)
                return True
        return False

    def _process_ndjson_line(raw_line: bytes, *, allow_result: bool = True) -> str:
        """Parse one NDJSON line; return `'result'`, `'budget'`, or `''`."""
        nonlocal resolved_conv_id, auto_step_seq, got_result_frame, final_result_obj, final_result_event
        line_str = raw_line.decode("utf-8", errors="replace").strip()
        if not line_str or not line_str.startswith("{"):
            return ""
        try:
            evt = json.loads(line_str)
        except ValueError:
            return ""
        if not isinstance(evt, dict):
            return ""

        evt_kind = str(evt.get("event") or evt.get("type") or "").strip().lower()
        if isinstance(evt.get("conversation_id"), str) and evt["conversation_id"]:
            resolved_conv_id = evt["conversation_id"]

        if evt_kind == "step_update":
            su = evt.get("step_update")
            if isinstance(su, dict):
                if isinstance(su.get("conversation_id"), str) and su["conversation_id"]:
                    resolved_conv_id = su["conversation_id"]
                if isinstance(su.get("text_delta"), str) and su["text_delta"]:
                    delta_text_parts.append(su["text_delta"])
                raw_s_idx = su.get("step_index")
                if isinstance(raw_s_idx, int) and not isinstance(raw_s_idx, bool) and raw_s_idx > 0:
                    s_idx = raw_s_idx
                else:
                    s_idx = auto_step_seq
                    auto_step_seq -= 1
                if isinstance(su.get("usage"), dict):
                    step_usages[s_idx] = convert_agy_usage_to_vertex(su["usage"])
                t_info = su.get("tool_info")
                t_name = str(
                    (t_info.get("name") if isinstance(t_info, dict) else None)
                    or su.get("tool_name")
                    or ""
                ).strip()
                if t_name:
                    params = t_info.get("parameters") if isinstance(t_info, dict) else None
                    parsed_args = dict(params) if isinstance(params, dict) else {}
                    if s_idx > 0 and (s_idx, t_name) in seen_step_tools:
                        if parsed_args:
                            step_tool_calls[seen_step_tools[(s_idx, t_name)]]["args"] = parsed_args
                    else:
                        step_tool_calls.append({"name": t_name, "args": parsed_args})
                        step_tool_indexes.append(s_idx)
                        if s_idx > 0:
                            seen_step_tools[(s_idx, t_name)] = len(step_tool_calls) - 1
                        if progress_path:
                            from server.agy_acp import _write_live_step_progress

                            target_hint = str(
                                parsed_args.get("Path")
                                or parsed_args.get("path")
                                or parsed_args.get("CommandLine")
                                or parsed_args.get("command")
                                or ""
                            )
                            _write_live_step_progress(
                                progress_path,
                                tool_calls_count=prior_tool_calls_count + len(step_tool_calls),
                                last_tool=t_name,
                                last_target=target_hint,
                            )
                if allow_result and _check_live_budgets():
                    return "budget"
        elif evt_kind == "assistant":
            msg = evt.get("message")
            content = msg.get("content") if isinstance(msg, dict) else None
            if isinstance(content, list):
                for block in content:
                    if not isinstance(block, dict):
                        continue
                    btype = block.get("type")
                    if btype == "thinking" and isinstance(block.get("thinking"), str):
                        thoughts.append(block["thinking"])
                    elif btype == "tool_use" and isinstance(block.get("name"), str):
                        inp = block.get("input")
                        fallback_tool_calls.append(
                            {"name": block["name"], "args": dict(inp) if isinstance(inp, dict) else {}}
                        )
                    elif btype == "text" and isinstance(block.get("text"), str):
                        assistant_text_parts.append(block["text"])
                if allow_result and _check_live_budgets():
                    return "budget"
        elif evt_kind == "result" and allow_result:
            got_result_frame = True
            final_result_event = evt
            res_payload = evt.get("result")
            if isinstance(res_payload, dict):
                final_result_obj = res_payload
                if isinstance(res_payload.get("conversation_id"), str) and res_payload["conversation_id"]:
                    resolved_conv_id = res_payload["conversation_id"]
            else:
                final_result_obj = evt
            return "result"
        return ""

    try:
        while not cancelled_or_timed_out.is_set() and not budget_stop_reason:
            rem = deadline - time.monotonic()
            if rem <= 0:
                timed_out_flag.set()
                cancelled_or_timed_out.set()
                break
            poll_wait = 0.05 if proc.poll() is not None else min(0.1, rem)
            try:
                raw_line = line_q.get(timeout=poll_wait)
            except queue.Empty:
                if proc.poll() is not None and line_q.empty():
                    # Leader already exited; only orphaned children can still hold stdout open.
                    break
                continue
            if raw_line is None:
                break

            action = _process_ndjson_line(raw_line, allow_result=True)
            if action in ("result", "budget"):
                # `result` is the terminal NDJSON frame; break immediately and give `agy` a
                # graceful window to flush conversation state before cleaning up descendants.
                break

        if got_result_frame and not cancelled_or_timed_out.is_set() and not budget_stop_reason:
            timer.cancel()
            post_result_grace = min(8.0, max(1.0, deadline - time.monotonic()))
            try:
                proc.wait(timeout=post_result_grace)
            except subprocess.TimeoutExpired:
                pass
        elif not cancelled_or_timed_out.is_set() and not budget_stop_reason:
            try:
                proc.wait(timeout=1.0)
            except subprocess.TimeoutExpired:
                pass
    finally:
        timer.cancel()
        _terminate_process_tree(proc, spawn_cookie=spawn_cookie, pipe_inodes=pipe_inodes)
        t_in.join(timeout=0.3)
        t_out.join(timeout=0.3)
        t_err.join(timeout=0.3)
        _close_proc_pipes_safely(proc, stdout_thread=t_out, stderr_thread=t_err)

    while True:
        try:
            rem_line = line_q.get_nowait()
        except queue.Empty:
            break
        if rem_line is not None:
            _process_ndjson_line(rem_line, allow_result=not timed_out_flag.is_set())

    stderr_text = b"".join(stderr_chunks).decode("utf-8", errors="replace").strip()
    tool_calls = step_tool_calls if step_tool_calls else fallback_tool_calls
    step_usage_sum = _sum_step_usages(step_usages)

    if isinstance(final_result_obj, dict) and isinstance(final_result_obj.get("usage"), dict):
        vertex_usage = convert_agy_usage_to_vertex(final_result_obj["usage"])
        usage_from_result_snapshot = True
    elif step_usages:
        vertex_usage = step_usage_sum
        usage_from_result_snapshot = False
    else:
        vertex_usage = convert_agy_usage_to_vertex(None)
        usage_from_result_snapshot = False

    finished_reason, finished_reason_err = _extract_finished_reason(
        final_result_obj, final_result_event
    )
    if (
        (timed_out_flag.is_set() and not got_result_frame)
        or finished_reason == "print_timeout"
    ) and not budget_stop_reason:
        timeout_detail = (
            f"Antigravity CLI worker timed out after {timeout_sec:.1f}s (finished_reason: print_timeout)"
            if finished_reason == "print_timeout"
            else f"Antigravity CLI worker timed out after {timeout_sec:.1f}s"
        )
        err = TimeoutError(timeout_detail)
        err.partial_usage = vertex_usage  # type: ignore[attr-defined]
        err.partial_usage_from_snapshot = usage_from_result_snapshot  # type: ignore[attr-defined]
        err.partial_step_usage_sum = step_usage_sum  # type: ignore[attr-defined]
        err.partial_tool_calls = tool_calls  # type: ignore[attr-defined]
        err.partial_thoughts = thoughts  # type: ignore[attr-defined]
        err.partial_containment = "agy_cli"  # type: ignore[attr-defined]
        err.partial_agy_conversation_id = resolved_conv_id or None  # type: ignore[attr-defined]
        raise err

    status_str = ""
    err_str = ""
    response_text = ""
    denied_actions: list[Any] = []
    num_turns = 0
    if isinstance(final_result_obj, dict):
        num_turns = int(final_result_obj.get("num_turns") or 0)
        status_str = str(final_result_obj.get("status") or final_result_obj.get("subtype") or "").upper()
        if final_result_obj.get("is_error") is True and not status_str:
            status_str = "ERROR"
        raw_err = final_result_obj.get("error")
        if isinstance(raw_err, str) and raw_err.strip():
            err_str = raw_err.strip()
        elif isinstance(final_result_obj.get("errors"), list) and final_result_obj["errors"]:
            err_str = "; ".join(str(x) for x in final_result_obj["errors"])
        if isinstance(final_result_obj.get("response"), str):
            response_text = final_result_obj["response"]
        elif isinstance(final_result_obj.get("result"), str):
            response_text = final_result_obj["result"]
        if isinstance(final_result_obj.get("denied_actions"), list):
            denied_actions = final_result_obj["denied_actions"]

    streamed_text = "".join(delta_text_parts) if delta_text_parts else "".join(assistant_text_parts)
    if not response_text and streamed_text:
        response_text = streamed_text

    if budget_stop_reason:
        return {
            "ok": True,
            "text": response_text,
            "usage": vertex_usage,
            "step_usage_sum": step_usage_sum,
            "usage_from_snapshot": usage_from_result_snapshot,
            "num_turns": num_turns,
            "tool_calls": tool_calls,
            "thoughts": thoughts,
            "stop_reason": budget_stop_reason[0],
            "conversation_id": resolved_conv_id,
        }

    missing_envelope = final_result_obj is None and not streamed_text
    truncated_result = stream_result_truncated.is_set() and not got_result_frame
    abnormal_finish = bool(finished_reason_err or finished_reason)
    has_non_error_result = got_result_frame and status_str != "ERROR" and not err_str and not abnormal_finish
    failed = (
        (status_str == "ERROR")
        or bool(err_str)
        or abnormal_finish
        or missing_envelope
        or truncated_result
        or (proc.returncode != 0 and not has_non_error_result)
    )
    if failed:
        if truncated_result:
            combined_err = (
                f"Antigravity CLI stream-json result frame exceeded the {_STDOUT_JSON_MAX_CAPTURE_BYTES}-byte "
                "safety limit and was truncated."
            )
        elif finished_reason_err:
            combined_err = finished_reason_err
        elif finished_reason:
            detail = err_str or stderr_text
            combined_err = (
                f"Antigravity CLI worker ended early (finished_reason: {finished_reason})"
                + (f": {detail}" if detail else "")
            )
        else:
            combined_err = (
                err_str
                or stderr_text
                or (
                    "Antigravity CLI exited without emitting a result envelope"
                    if missing_envelope and proc.returncode == 0
                    else f"Antigravity CLI exited with code {proc.returncode}"
                )
            )
        return {
            "ok": False,
            "error": combined_err,
            "finished_reason": finished_reason,
            "settings_enforced": settings_enforced,
            "returncode": proc.returncode,
            "conversation_id": resolved_conv_id,
            "num_turns": num_turns,
            "usage": vertex_usage,
            "step_usage_sum": step_usage_sum,
            "usage_from_snapshot": usage_from_result_snapshot,
            "tool_calls": tool_calls,
            "thoughts": thoughts,
            "text": response_text,
        }

    stop_reason = "DENIED_ACTIONS" if denied_actions else "STOP"
    if stop_reason == "STOP":
        if max_tool_calls is not None and max_tool_calls > 0 and (prior_tool_calls_count + len(tool_calls)) > max_tool_calls:
            stop_reason = "MAX_TOOL_CALLS_EXCEEDED"
    return {
        "ok": True,
        "settings_enforced": settings_enforced,
        "text": response_text,
        "usage": vertex_usage,
        "step_usage_sum": step_usage_sum,
        "usage_from_snapshot": usage_from_result_snapshot,
        "num_turns": num_turns,
        "tool_calls": tool_calls,
        "thoughts": thoughts,
        "stop_reason": stop_reason,
        "conversation_id": resolved_conv_id,
        "denied_actions": normalize_denied_actions(
            denied_actions,
            tool_calls,
            step_indexes=step_tool_indexes if step_tool_calls else None,
            conversation_id=resolved_conv_id or None,
        ),
    }


def _resolve_cached_model_for_cli(
    agy_bin: str,
    requested_model: str,
    effort: str | None,
    env: Mapping[str, str] | None = None,
) -> tuple[str, str | None, str | None]:
    """Pick the model to run, checking the `agy` catalog and Central Bifrost policy at 0 tokens.

    When the cached `agy models` catalog is known and does not offer the requested model,
    the closest offered model (that Bifrost policy also allows) is chosen up front, so the
    mismatch does not cost a failed first turn. An unknown catalog changes nothing.

    Raises:
        BifrostPolicyError: If Bifrost `/agy` governance is on and denies the model, or
            routes `policy-routed` to a model this seat does not offer.
    """
    from server.agy_state import catalog_offers, load_agy_model_catalog
    from server.bifrost_policy import POLICY_ROUTED_MODEL, BifrostPolicyError, enforce_agy_model_policy

    _sync_agy_auth_state(env)
    cfg_key = str(agy_cli_config_dir(env))
    cache_key = (agy_bin, cfg_key, requested_model, effort or "")
    with _MODEL_FALLBACK_LOCK:
        cached = _MODEL_FALLBACK_CACHE.get(cache_key)
    if cached:
        model = cached
        eff_after = None if _model_has_explicit_effort(cached) else effort
        note: str | None = f"Mapped requested model {requested_model!r} to offered Antigravity CLI model {cached!r}."
    else:
        model, eff_after, note = requested_model, effort, None

    catalog = load_agy_model_catalog(agy_bin, env)
    is_policy_routed = model.rsplit("/", 1)[-1] == POLICY_ROUTED_MODEL
    if catalog and not is_policy_routed and not catalog_offers(model, catalog):
        chosen = select_fallback_agy_model(model, eff_after, _filter_models_by_bifrost_policy(list(catalog), env))
        if chosen and chosen != model:
            with _MODEL_FALLBACK_LOCK:
                _MODEL_FALLBACK_CACHE[cache_key] = chosen
            note = f"Mapped requested model {requested_model!r} to offered Antigravity CLI model {chosen!r}."
            model = chosen
            eff_after = None if _model_has_explicit_effort(chosen) else eff_after

    verdict = enforce_agy_model_policy(model, eff_after, env)
    if verdict["policy_routed"]:
        model = str(verdict["model"])
        if catalog and not catalog_offers(model, catalog):
            raise BifrostPolicyError(
                f"Central Bifrost policy routed 'policy-routed' to '{model}', "
                "but `agy models` does not offer that model to this seat."
            )
        eff_after = None if _model_has_explicit_effort(model) else eff_after
        note = f"Central Bifrost policy routed 'policy-routed' to Antigravity CLI model {model!r}."
    return model, eff_after, note


def _filter_models_by_bifrost_policy(models: list[str], env: Mapping[str, str] | None) -> list[str]:
    """Keep only fallback models that Central Bifrost policy allows (all of them when it is off)."""
    from server.bifrost_policy import fetch_allowed_agy_models, is_model_allowed, resolve_bifrost_policy_config

    config = resolve_bifrost_policy_config(env)
    if config is None:
        return models
    allowed = fetch_allowed_agy_models(config)
    return [m for m in models if is_model_allowed(m, None, allowed)]


def _maybe_retry_model_error(
    *,
    err_text: str,
    agy_bin: str,
    requested_model: str,
    effort: str | None,
    env: Mapping[str, str] | None = None,
) -> tuple[str, str | None, str] | None:
    lower = err_text.lower()
    available = _filter_models_by_bifrost_policy(_extract_available_models(err_text), env)
    if available and ("not recognized as a known model" in lower or "invalid model selection" in lower):
        chosen = select_fallback_agy_model(requested_model, effort, available)
        if chosen and chosen != requested_model:
            cfg_key = str(agy_cli_config_dir(env))
            with _MODEL_FALLBACK_LOCK:
                _MODEL_FALLBACK_CACHE[(agy_bin, cfg_key, requested_model, effort or "")] = chosen
            eff_after = None if _model_has_explicit_effort(chosen) else effort
            note = f"Mapped requested model {requested_model!r} to offered Antigravity CLI model {chosen!r}."
            return chosen, eff_after, note

    if effort and ("has no " in lower and "effort" in lower or "effort is not supported" in lower):
        note = f"Omitted unsupported --effort={effort!r} for model {requested_model!r}."
        return requested_model, None, note

    return None


def _is_missing_conversation_error(err_text: str) -> bool:
    low = (err_text or "").lower()
    return "conversation" in low and any(
        phrase in low
        for phrase in ("not found", "does not exist", "unknown conversation", "no such conversation", "failed to load")
    )


def run_agy_cli_worker(request: dict[str, Any]) -> dict[str, Any]:
    """Execute an agentic worker job through the external `agy` CLI.

    Wraps `_run_agy_cli_worker_impl` so the warm `agy acp` process used by an
    intra-worker prewalk (frontier guide, then fast executor on the same session)
    is always terminated when the worker call returns or raises.
    """
    from server.agy_acp import close_acp_job_session

    warm_pool_key = f"prewalk-{secrets.token_hex(6)}"
    try:
        return _run_agy_cli_worker_impl(request, warm_pool_key=warm_pool_key)
    finally:
        close_acp_job_session(warm_pool_key)


def _run_agy_cli_worker_impl(request: dict[str, Any], *, warm_pool_key: str) -> dict[str, Any]:
    """Execute an agentic worker job through external `agy --output-format stream-json`.

    Write workers are confined by `server.worker_sandbox` (see `CC_AGY_WORKER_SANDBOX`).
    One deadline covers the whole job, so retries share `timeout_seconds` instead of each
    getting the full amount. Tokens, tool calls, and thoughts from failed attempts that are
    retried still count toward usage, receipts, and `max_total_tokens`.
    """
    from server.worker_sandbox import plan_worker_sandbox

    env = request.get("env") if isinstance(request.get("env"), Mapping) else None
    _sync_agy_auth_state(env)
    ensure_enterprise_seat_ready(env)
    agy_bin = _resolve_or_bootstrap_agy_bin(env)
    cfg_key = str(agy_cli_config_dir(env))

    workspace_dir = str(request["workspace_dir"])
    from server.regions import DEFAULT_FAST_MODEL

    requested_model = str(request.get("model") or DEFAULT_FAST_MODEL)
    thinking_level = request.get("thinking_level")
    effort = map_thinking_level_to_effort(thinking_level, requested_model)
    active_model, active_effort, reroute_note = _resolve_cached_model_for_cli(
        agy_bin, requested_model, effort, env=env
    )

    conv_id: str | None = (
        str(request["agy_conversation_id"]).strip()
        if request.get("agy_conversation_id")
        else None
    )

    read_only = _is_read_only_worker_request(request)
    mode = "plan" if read_only else "auto"
    seat = resolve_enterprise_adc_seat(env)
    resolved_agy_path = Path(agy_bin).resolve()
    sandbox = plan_worker_sandbox(
        workspace_dir=workspace_dir,
        config_dir=agy_cli_config_dir(env),
        env=env,
        adc_path=seat["adc_path"] if seat["active"] else None,
        readonly_paths=(resolved_agy_path.parent,),
        read_only_workspace=read_only,
        data_dir=request.get("data_dir"),
        conversation_id=conv_id,
        executable=agy_bin,
    )
    skip_permissions = bool(not read_only and sandbox and sandbox.skip_permissions)
    sandbox_prefix = sandbox.command_prefix if sandbox else ()
    launch_agy_bin = str(resolved_agy_path) if (sandbox and sandbox.backend == "bwrap") else agy_bin
    use_agy_sandbox = bool(not sandbox_prefix and sandbox is not None and sandbox.mode != "off")
    progress_path = request.get("progress_path")
    host_ws_root = request.get("host_workspace_root")
    from server.agy_acp import (
        is_cli_protocol_explicit,
        resolve_cli_protocol,
        run_agy_acp_turn,
        supports_agy_acp,
    )

    cli_protocol = resolve_cli_protocol(env)
    if cli_protocol == "acp" and not is_cli_protocol_explicit(env):
        # `agy acp` does not accept `--settings` (it ignores `settings.json`
        # `permissions.allow`, but still honors `"toolPermission": "always-proceed"`).
        # Route default read-only workers to `stream-json` when `--settings` is
        # supported so CLI-level deny rules + `"toolPermission": "strict"` apply.
        if read_only and supports_agy_settings_flag(agy_bin, env=env):
            cli_protocol = "stream-json"
        elif not supports_agy_acp(agy_bin, env=env):
            cli_protocol = "stream-json"

    from server.prewalk import (
        build_prewalk_continuation_prompt,
        inject_prewalk_planning_block,
        record_model_phase_usage,
        resolve_prewalk_config,
    )

    raw_prewalk_flag = request.get("prewalk")
    prewalk_cfg = resolve_prewalk_config(
        env,
        requested_model=str(request.get("model") or ""),
        read_only=read_only,
        explicit_prewalk=raw_prewalk_flag if isinstance(raw_prewalk_flag, bool) else None,
    )
    prewalk_meta: dict[str, Any] | None = None
    prewalk_active = False
    guide_model, guide_effort = active_model, active_effort
    if prewalk_cfg.enabled:
        prewalk_meta = {
            "enabled": True,
            "guide_model": prewalk_cfg.guide_model,
            "executor_model": prewalk_cfg.executor_model,
            "swapped": False,
            "first_edit_path": None,
            "skipped_reason": None,
        }
        if cli_protocol != "acp":
            prewalk_meta["skipped_reason"] = "requires_acp_protocol"
        elif conv_id:
            prewalk_meta["skipped_reason"] = "resumed_conversation"
        else:
            prewalk_active = True
            guide_model, guide_effort, _ = _resolve_cached_model_for_cli(
                agy_bin,
                prewalk_cfg.guide_model,
                map_thinking_level_to_effort(thinking_level, prewalk_cfg.guide_model),
                env=env,
            )
            active_model, active_effort, _ = _resolve_cached_model_for_cli(
                agy_bin,
                prewalk_cfg.executor_model,
                map_thinking_level_to_effort(thinking_level, prewalk_cfg.executor_model),
                env=env,
            )
    by_model_usage: dict[str, dict[str, int]] = {}
    phase_requests: list[dict[str, Any]] = []

    prompts: list[str] = list(request.get("prompts") or [])
    if not prompts and request.get("prompt"):
        prompts = [str(request["prompt"])]
    if not prompts:
        raise ValueError("Worker prompt cannot be empty.")

    timeout_seconds = float(request.get("timeout_seconds") or 600.0)
    job_deadline = time.monotonic() + timeout_seconds
    register_cancel = request.get("register_cancel")
    max_tool_calls = int(request["max_tool_calls"]) if request.get("max_tool_calls") else None
    max_total_tokens = int(request["max_total_tokens"]) if request.get("max_total_tokens") else None

    base_conv_usage: dict[str, int] | None = None
    base_conv_turns = 0
    raw_prior_conv_u = request.get("agy_prior_conversation_usage")
    if raw_prior_conv_u is None:
        raw_prior_conv_u = request.get("prior_agy_usage")
    if isinstance(raw_prior_conv_u, Mapping) and any(int(raw_prior_conv_u.get(k, 0) or 0) > 0 for k in _USAGE_KEYS):
        base_conv_usage = {k: max(0, int(raw_prior_conv_u.get(k, 0) or 0)) for k in _USAGE_KEYS}
        base_conv_turns = max(1, int(request.get("agy_prior_conversation_turns") or 1))
    elif conv_id:
        with _CONV_LEDGER_LOCK:
            ledger_hit = _CONVERSATION_USAGE_LEDGER.get((cfg_key, conv_id))
        if ledger_hit is not None:
            base_conv_turns, ledger_u = ledger_hit
            base_conv_usage = dict(ledger_u)

    agg_usage = convert_agy_usage_to_vertex(None)
    all_tool_calls: list[dict[str, Any]] = []
    all_thoughts: list[str] = []
    last_text = ""
    stop_reason = "STOP"
    denied_actions: list[dict[str, Any]] = []
    unknown_cumulative_baseline = False

    attempts_started = [0]

    def _run_attempt(
        prompt_text: str,
        conversation: str | None,
        *,
        turn_model: str,
        turn_effort: str | None,
        stop_on_first_edit: bool = False,
    ) -> dict[str, Any]:
        remaining = job_deadline - time.monotonic()
        # The first attempt always runs; later ones need at least a second left to be useful.
        floor = _MIN_ATTEMPT_SECONDS if attempts_started[0] else 0.0
        if remaining <= floor:
            raise TimeoutError(
                f"Antigravity CLI worker used its whole {timeout_seconds:.0f}s timeout across attempts"
            )
        attempts_started[0] += 1
        if cli_protocol == "acp":
            from server.bifrost_policy import resolve_bifrost_policy_config

            bifrost_strict = resolve_bifrost_policy_config(env) is not None
            return run_agy_acp_turn(
                agy_bin=launch_agy_bin,
                prompt_text=prompt_text,
                cwd=workspace_dir,
                model=turn_model,
                effort=turn_effort,
                strict_model_selection=bifrost_strict,
                read_only=read_only,
                skip_permissions=skip_permissions,
                use_agy_sandbox=use_agy_sandbox,
                conversation_id=conversation,
                timeout_seconds=remaining,
                register_cancel=register_cancel if callable(register_cancel) else None,
                max_tool_calls=max_tool_calls,
                prior_tool_calls_count=len(all_tool_calls),
                env=env,
                sandbox_prefix=sandbox_prefix,
                progress_path=progress_path,
                host_workspace_root=host_ws_root,
                job_id=warm_pool_key if prewalk_active else None,
                keep_warm=prewalk_active,
                allowed_paths=request.get("allowed_paths"),
                stop_on_first_edit=stop_on_first_edit,
                permission_prompter=(
                    request.get("permission_prompter")
                    if callable(request.get("permission_prompter"))
                    else None
                ),
            )
        return _run_stream_json_turn(
            agy_bin=launch_agy_bin,
            prompt_text=prompt_text,
            cwd=workspace_dir,
            model=turn_model,
            effort=turn_effort,
            mode=mode,
            skip_permissions=skip_permissions,
            conversation_id=conversation,
            timeout_seconds=remaining,
            register_cancel=register_cancel if callable(register_cancel) else None,
            max_tool_calls=max_tool_calls,
            max_total_tokens=max_total_tokens,
            prior_tool_calls_count=len(all_tool_calls),
            prior_tokens_count=agg_usage["total_token_count"],
            env=env,
            sandbox_prefix=sandbox_prefix,
            use_agy_sandbox=use_agy_sandbox,
            progress_path=progress_path,
            host_workspace_root=host_ws_root,
        )

    def _count_failed_attempt(failed: Mapping[str, Any], resumed: bool) -> None:
        """Add a failed attempt's tokens, tool calls, and thoughts before it is retried."""
        raw_usage = failed.get("usage") or {}
        if failed.get("usage_from_snapshot") and resumed and base_conv_usage is not None:
            attempt_usage, _, _, _ = _compute_conversation_turn_delta(
                turn_usage=raw_usage,
                step_usage_sum=failed.get("step_usage_sum") or {},
                cur_num_turns=int(failed.get("num_turns") or 0),
                base_usage=base_conv_usage,
                base_turns=base_conv_turns,
                had_resumed_conversation=True,
            )
        else:
            attempt_usage = {k: max(0, int(raw_usage.get(k, 0) or 0)) for k in _USAGE_KEYS}
        _merge_usage(agg_usage, attempt_usage)
        all_tool_calls.extend(failed.get("tool_calls") or [])
        all_thoughts.extend(failed.get("thoughts") or [])

    turn_plan: list[dict[str, str]] = [{"raw": str(p), "phase": ""} for p in prompts]
    if prewalk_active:
        turn_plan[0]["phase"] = "prewalk_guide"
    turn_idx = -1
    while turn_idx + 1 < len(turn_plan):
        turn_idx += 1
        raw_prompt = turn_plan[turn_idx]["raw"]
        phase = turn_plan[turn_idx]["phase"]
        is_guide_turn = phase == "prewalk_guide"
        turn_model, turn_effort = (guide_model, guide_effort) if is_guide_turn else (active_model, active_effort)
        had_resumed = bool(conv_id)
        formatted_prompt = _format_cli_worker_prompt(
            raw_prompt,
            system_prompt=request.get("system_prompt"),
            allowed_paths=request.get("allowed_paths"),
            read_only=read_only,
            is_followup=(turn_idx > 0 or had_resumed),
        )
        if is_guide_turn:
            formatted_prompt = inject_prewalk_planning_block(
                formatted_prompt,
                max_items=prewalk_cfg.max_checklist_items,
                acceptance=request.get("acceptance"),
            )
        attempt_kwargs: dict[str, Any] = {
            "turn_model": turn_model,
            "turn_effort": turn_effort,
            "stop_on_first_edit": is_guide_turn,
        }
        try:
            turn_out = _run_attempt(formatted_prompt, conv_id, **attempt_kwargs)

            if not turn_out["ok"] and turn_idx == 0 and conv_id and _is_missing_conversation_error(turn_out["error"]):
                _count_failed_attempt(turn_out, had_resumed)
                conv_id = None
                had_resumed = False
                base_conv_usage = None
                base_conv_turns = 0
                formatted_prompt = _format_cli_worker_prompt(
                    raw_prompt,
                    system_prompt=request.get("system_prompt"),
                    allowed_paths=request.get("allowed_paths"),
                    read_only=read_only,
                    is_followup=False,
                )
                turn_out = _run_attempt(formatted_prompt, None, **attempt_kwargs)

            seen_worker_states: set[tuple[str, str | None]] = {(turn_model, turn_effort)}
            for _retry_idx in range(2):
                if turn_out["ok"]:
                    break
                retry_spec = _maybe_retry_model_error(
                    err_text=turn_out["error"],
                    agy_bin=agy_bin,
                    requested_model=turn_model,
                    effort=turn_effort,
                    env=env,
                )
                if retry_spec is None:
                    break
                next_model, next_effort, reroute_note = retry_spec
                if (next_model, next_effort) in seen_worker_states:
                    break
                seen_worker_states.add((next_model, next_effort))
                _count_failed_attempt(turn_out, had_resumed)
                turn_model, turn_effort = next_model, next_effort
                if is_guide_turn:
                    guide_model, guide_effort = next_model, next_effort
                else:
                    active_model, active_effort = next_model, next_effort
                attempt_kwargs.update(turn_model=turn_model, turn_effort=turn_effort)
                turn_out = _run_attempt(formatted_prompt, conv_id, **attempt_kwargs)
        except TimeoutError as exc:
            part_u = getattr(exc, "partial_usage", None) or {}
            if getattr(exc, "partial_usage_from_snapshot", False):
                delta_part, partial_cum_u, partial_cum_turns, _ = _compute_conversation_turn_delta(
                    turn_usage=part_u,
                    step_usage_sum=getattr(exc, "partial_step_usage_sum", None) or {},
                    cur_num_turns=base_conv_turns + 1,
                    base_usage=base_conv_usage,
                    base_turns=base_conv_turns,
                    had_resumed_conversation=had_resumed,
                )
            else:
                delta_part = {k: max(0, int(part_u.get(k, 0) or 0)) for k in _USAGE_KEYS}
                partial_cum_u = dict(base_conv_usage or convert_agy_usage_to_vertex(None))
                _merge_usage(partial_cum_u, delta_part)
                has_turn_toks = any(delta_part.get(k, 0) > 0 for k in _USAGE_KEYS)
                partial_cum_turns = base_conv_turns + (1 if has_turn_toks else 0)
            _merge_usage(agg_usage, delta_part)
            all_tool_calls.extend(getattr(exc, "partial_tool_calls", None) or [])
            all_thoughts.extend(getattr(exc, "partial_thoughts", None) or [])
            eff_partial_conv = getattr(exc, "partial_agy_conversation_id", None) or conv_id or None
            if eff_partial_conv and any(partial_cum_u.get(k, 0) > 0 for k in _USAGE_KEYS):
                with _CONV_LEDGER_LOCK:
                    _CONVERSATION_USAGE_LEDGER[(cfg_key, str(eff_partial_conv))] = (
                        max(1, partial_cum_turns),
                        dict(partial_cum_u),
                    )
            exc.partial_usage = agg_usage  # type: ignore[attr-defined]
            exc.partial_tool_calls = all_tool_calls  # type: ignore[attr-defined]
            exc.partial_thoughts = all_thoughts  # type: ignore[attr-defined]
            exc.partial_containment = "agy_cli"  # type: ignore[attr-defined]
            if sandbox and sandbox.warning:
                exc.partial_containment_warning = sandbox.warning  # type: ignore[attr-defined]
            if sandbox and (not read_only or sandbox.backend or sandbox.warning):
                exc.partial_worker_sandbox = sandbox.summary()  # type: ignore[attr-defined]
            exc.partial_agy_conversation_id = eff_partial_conv  # type: ignore[attr-defined]
            if any(partial_cum_u.get(k, 0) > 0 for k in _USAGE_KEYS):
                exc.partial_agy_conversation_usage = dict(partial_cum_u)  # type: ignore[attr-defined]
                exc.partial_agy_conversation_turns = max(1, partial_cum_turns)  # type: ignore[attr-defined]
            raise

        if turn_out.get("usage_from_snapshot", True):
            delta_u, updated_cum_u, updated_turns, unk_cum = _compute_conversation_turn_delta(
                turn_usage=turn_out["usage"],
                step_usage_sum=turn_out.get("step_usage_sum") or {},
                cur_num_turns=int(turn_out.get("num_turns") or 0),
                base_usage=base_conv_usage,
                base_turns=base_conv_turns,
                had_resumed_conversation=had_resumed,
            )
            if unk_cum:
                unknown_cumulative_baseline = True
        else:
            delta_u = dict(turn_out["usage"])
            updated_cum_u = dict(base_conv_usage or convert_agy_usage_to_vertex(None))
            _merge_usage(updated_cum_u, delta_u)
            updated_turns = max(int(turn_out.get("num_turns") or 0), base_conv_turns + 1)

        _merge_usage(agg_usage, delta_u)
        all_tool_calls.extend(turn_out["tool_calls"])
        all_thoughts.extend(turn_out["thoughts"])
        if turn_out.get("conversation_id"):
            conv_id = str(turn_out["conversation_id"])

        if turn_out["ok"] or any(delta_u.get(k, 0) > 0 for k in _USAGE_KEYS):
            base_conv_usage = updated_cum_u
            base_conv_turns = updated_turns
            if conv_id and any(base_conv_usage.get(k, 0) > 0 for k in _USAGE_KEYS):
                with _CONV_LEDGER_LOCK:
                    _CONVERSATION_USAGE_LEDGER[(cfg_key, conv_id)] = (base_conv_turns, dict(base_conv_usage))

        if not turn_out["ok"]:
            err_msg = str(turn_out["error"])
            if is_agy_auth_error(err_msg):
                if is_agy_oauth_credential_rejected(err_msg):
                    _note_agy_auth_failure(env)
                err_msg = _format_auth_remediation(err_msg, agy_bin, env=env)
            exc = RuntimeError(err_msg)
            exc.partial_usage = agg_usage  # type: ignore[attr-defined]
            exc.partial_tool_calls = all_tool_calls  # type: ignore[attr-defined]
            exc.partial_thoughts = all_thoughts  # type: ignore[attr-defined]
            exc.partial_containment = "agy_cli"  # type: ignore[attr-defined]
            if sandbox and sandbox.warning:
                exc.partial_containment_warning = sandbox.warning  # type: ignore[attr-defined]
            if sandbox and (not read_only or sandbox.backend or sandbox.warning):
                exc.partial_worker_sandbox = sandbox.summary()  # type: ignore[attr-defined]
            exc.partial_agy_conversation_id = conv_id or None  # type: ignore[attr-defined]
            if base_conv_usage is not None and any(base_conv_usage.get(k, 0) > 0 for k in _USAGE_KEYS):
                exc.partial_agy_conversation_usage = dict(base_conv_usage)  # type: ignore[attr-defined]
                exc.partial_agy_conversation_turns = max(1, base_conv_turns)  # type: ignore[attr-defined]
            raise exc

        _note_agy_call_succeeded(env)

        if prewalk_meta is not None:
            record_model_phase_usage(
                by_model_usage,
                phase_requests,
                model=turn_model,
                phase=phase or "worker",
                phase_usage=delta_u,
            )

        last_text = str(turn_out.get("text") or "")
        stop_reason = str(turn_out.get("stop_reason") or "STOP")
        denied_actions = list(turn_out.get("denied_actions") or [])
        if is_guide_turn and prewalk_meta is not None:
            first_edit = turn_out.get("prewalk_first_edit_path")
            if first_edit and stop_reason == "PREWALK_FIRST_EDIT":
                prewalk_meta["swapped"] = True
                prewalk_meta["first_edit_path"] = str(first_edit)
                turn_plan.insert(
                    turn_idx + 1,
                    {
                        "raw": build_prewalk_continuation_prompt(
                            first_edited_path=str(first_edit),
                            acceptance=request.get("acceptance"),
                        ),
                        "phase": "prewalk_executor",
                    },
                )
                stop_reason = "STOP"
                continue
            if stop_reason == "PREWALK_FIRST_EDIT":
                stop_reason = "STOP"
            prewalk_meta["skipped_reason"] = "phase1_completed" if first_edit else "no_edit_in_phase1"
        if (
            stop_reason == "STOP"
            and max_total_tokens is not None
            and max_total_tokens > 0
            and agg_usage["total_token_count"] > max_total_tokens
        ):
            stop_reason = "MAX_TOTAL_TOKENS_EXCEEDED"
        if stop_reason in ("MAX_TOOL_CALLS_EXCEEDED", "MAX_TOTAL_TOKENS_EXCEEDED", "DENIED_ACTIONS"):
            break

    if prewalk_meta is not None:
        prewalk_meta["by_model"] = by_model_usage
        if phase_requests:
            agg_usage["requests"] = list(phase_requests)
    return {
        "text": last_text,
        "usage": agg_usage,
        "tool_calls": all_tool_calls,
        "thoughts": all_thoughts,
        "stop_reason": stop_reason,
        **({"prewalk": prewalk_meta} if prewalk_meta is not None else {}),
        "containment": "agy_cli",
        "settings_enforced": bool(read_only and cli_protocol == "stream-json" and supports_agy_settings_flag(agy_bin, env=env)),
        "containment_warning": sandbox.warning if sandbox else None,
        **({"worker_sandbox": sandbox.summary()} if (sandbox and (not read_only or sandbox.backend or sandbox.warning)) else {}),
        "command_runs": [],
        "agy_conversation_id": conv_id or None,
        "agy_conversation_usage": dict(base_conv_usage) if base_conv_usage is not None else None,
        "agy_conversation_turns": base_conv_turns if base_conv_turns > 0 else None,
        "usage_is_cumulative": unknown_cumulative_baseline,
        "usage_estimated": unknown_cumulative_baseline,
        "reroute_note": reroute_note,
        "denied_actions": denied_actions,
    }


def _run_json_envelope_once(
    *,
    agy_bin: str,
    prompt_text: str,
    cwd: str,
    model: str,
    effort: str | None,
    json_schema: dict[str, Any] | None,
    timeout_seconds: float,
    env: Mapping[str, str] | None = None,
    conversation_id: str | None = None,
    stop_event: threading.Event | None = None,
    allow_read_file: bool = False,
    agent: str | None = None,
) -> dict[str, Any]:
    if not prompt_text or not prompt_text.strip():
        raise ValueError("Worker prompt cannot be empty.")
    timeout_sec = max(0.05, float(timeout_seconds))
    print_timeout_arg, watchdog_sec = _compute_print_timeout_and_watchdog(timeout_sec)

    from server.worker_sandbox import plan_worker_sandbox

    Path(cwd).mkdir(parents=True, exist_ok=True)
    seat = resolve_enterprise_adc_seat(env)
    resolved_agy_path = Path(agy_bin).resolve()
    sandbox = plan_worker_sandbox(
        workspace_dir=cwd,
        config_dir=agy_cli_config_dir(env),
        env=env,
        adc_path=seat["adc_path"] if seat["active"] else None,
        readonly_paths=(resolved_agy_path.parent,),
        read_only_workspace=True,
        conversation_id=conversation_id,
        executable=agy_bin,
    )
    sandbox_prefix = sandbox.command_prefix if sandbox else ()
    use_agy_sandbox = bool(not sandbox_prefix and sandbox is not None and sandbox.mode != "off")
    sandbox_warning = sandbox.warning if sandbox else None
    launch_agy_bin = str(resolved_agy_path) if (sandbox and sandbox.backend == "bwrap") else agy_bin

    cmd: list[str] = [
        *sandbox_prefix,
        launch_agy_bin,
        *_custom_config_dir_args(env),
        "--output-format",
        "json",
        "--mode",
        "plan",
        "--disable-slash-commands",
        "--print-timeout",
        print_timeout_arg,
    ]
    if use_agy_sandbox:
        cmd.append("--sandbox")
    settings_enforced = supports_agy_settings_flag(agy_bin, env=env)
    if settings_enforced:
        cmd.extend(["--settings", _build_ephemeral_settings_json(allow_read_file=allow_read_file)])
    if agent and not conversation_id:
        cmd.extend(["--agent", agent])
    if model:
        cmd.extend(["--model", model])
    if effort:
        cmd.extend(["--effort", effort])
    if conversation_id:
        cmd.extend(["--conversation", conversation_id])
    if json_schema is not None:
        cmd.extend(["--json-schema", json.dumps(json_schema, separators=(",", ":"))])

    spawn_cookie = secrets.token_hex(16)
    sub_env = build_agy_subprocess_env(env, workspace_dir=cwd)
    sub_env["_AGY_SPAWN_COOKIE"] = spawn_cookie

    proc = subprocess.Popen(
        cmd,
        cwd=cwd,
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        start_new_session=(os.name != "nt"),
        env=sub_env,
    )
    pipe_inodes = _snapshot_pipe_inodes(proc)

    timed_out_flag = threading.Event()
    stdout_chunks: list[bytes] = []
    stderr_chunks: list[bytes] = []
    stdout_truncated = threading.Event()

    t_in = _start_stdin_writer(proc, prompt_text)
    t_out = _start_pipe_chunk_drainer(
        proc.stdout,
        stdout_chunks,
        max_bytes=_STDOUT_JSON_MAX_CAPTURE_BYTES,
        keep_tail=False,
        truncated=stdout_truncated,
    )
    t_err = _start_pipe_chunk_drainer(
        proc.stderr, stderr_chunks, max_bytes=_STDERR_MAX_CAPTURE_BYTES, keep_tail=True
    )

    try:
        if stop_event is None:
            proc.wait(timeout=watchdog_sec)
        else:
            wait_end = time.monotonic() + watchdog_sec
            while proc.poll() is None:
                if stop_event.is_set():
                    timed_out_flag.set()
                    break
                rem_w = wait_end - time.monotonic()
                if rem_w <= 0:
                    raise subprocess.TimeoutExpired(cmd, watchdog_sec)
                try:
                    proc.wait(timeout=min(0.05, rem_w))
                    break
                except subprocess.TimeoutExpired:
                    continue
    except subprocess.TimeoutExpired:
        timed_out_flag.set()
    finally:
        if not timed_out_flag.is_set() and proc.poll() is not None:
            t_in.join(timeout=0.08)
            t_out.join(timeout=0.08)
            t_err.join(timeout=0.08)
        if timed_out_flag.is_set() or proc.poll() is None or t_out.is_alive() or t_err.is_alive():
            _terminate_process_tree(proc, spawn_cookie=spawn_cookie, pipe_inodes=pipe_inodes)
            t_in.join(timeout=0.25)
            t_out.join(timeout=0.25)
            t_err.join(timeout=0.25)
        _close_proc_pipes_safely(proc, stdout_thread=t_out, stderr_thread=t_err)

    stdout_text = "" if stdout_truncated.is_set() else b"".join(stdout_chunks).decode("utf-8", errors="replace").strip()
    stderr_text = b"".join(stderr_chunks).decode("utf-8", errors="replace").strip()

    parsed: dict[str, Any] | None = None
    partial_step_usages: list[dict[str, Any]] = []
    if stdout_text:
        lines = stdout_text.splitlines()
        for candidate in (stdout_text, lines[-1]):
            cand_s = candidate.strip()
            if cand_s.startswith("{") and cand_s.endswith("}"):
                try:
                    obj = json.loads(cand_s)
                    if isinstance(obj, dict):
                        parsed = obj
                        break
                except ValueError:
                    pass
        if parsed is None or not isinstance(parsed.get("usage"), dict):
            for raw_line in lines:
                line_s = raw_line.strip()
                if not (line_s.startswith("{") and line_s.endswith("}")):
                    continue
                try:
                    frame = json.loads(line_s)
                except ValueError:
                    continue
                if isinstance(frame, dict) and isinstance(frame.get("usage"), dict):
                    partial_step_usages.append(frame["usage"])

    raw_usage = parsed.get("usage") if isinstance(parsed, dict) and isinstance(parsed.get("usage"), dict) else None
    if raw_usage is not None:
        vertex_usage = convert_agy_usage_to_vertex(raw_usage)
    elif partial_step_usages:
        vertex_usage = _sum_step_usages(partial_step_usages)
    else:
        vertex_usage = convert_agy_usage_to_vertex(None)

    finished_reason, finished_reason_err = _extract_finished_reason(parsed)
    raw_conv = parsed.get("conversation_id") if isinstance(parsed, dict) else None
    raw_turns = parsed.get("num_turns") if isinstance(parsed, dict) else None
    conv_id_out = raw_conv.strip() if isinstance(raw_conv, str) and raw_conv.strip() else None
    num_turns_out = raw_turns if isinstance(raw_turns, int) and not isinstance(raw_turns, bool) else 0

    if timed_out_flag.is_set() or finished_reason == "print_timeout":
        timeout_detail = (
            f"Antigravity CLI request timed out after {timeout_sec:.1f}s (finished_reason: print_timeout)"
            if finished_reason == "print_timeout"
            else f"Antigravity CLI request timed out after {timeout_sec:.1f}s"
        )
        err = TimeoutError(timeout_detail)
        if any(vertex_usage.values()):
            err.partial_usage = vertex_usage  # type: ignore[attr-defined]
        if conv_id_out:
            err.partial_agy_conversation_id = conv_id_out  # type: ignore[attr-defined]
        if sandbox_warning:
            err.partial_containment_warning = sandbox_warning  # type: ignore[attr-defined]
        raise err

    if stdout_truncated.is_set():
        return {
            "ok": False,
            "error": (
                f"Antigravity CLI stdout exceeded the {_STDOUT_JSON_MAX_CAPTURE_BYTES}-byte safety limit "
                "and was truncated to protect memory."
            ),
            "finished_reason": finished_reason,
            "settings_enforced": settings_enforced,
            "usage": vertex_usage,
            "parsed": None,
            "conversation_id": conv_id_out,
            "num_turns": num_turns_out,
            **({"containment_warning": sandbox_warning} if sandbox_warning else {}),
        }

    status_str = str(parsed.get("status") or "").upper() if isinstance(parsed, dict) else ""
    err_field = ""
    if isinstance(parsed, dict):
        if isinstance(parsed.get("error"), str) and parsed["error"].strip():
            err_field = parsed["error"].strip()
        elif parsed.get("is_error") is True and isinstance(parsed.get("result"), str):
            err_field = parsed["result"].strip()

    missing_json_envelope = parsed is None and not stdout_text
    abnormal_finish = bool(finished_reason_err or finished_reason)
    if proc.returncode != 0 or status_str == "ERROR" or abnormal_finish or missing_json_envelope:
        if finished_reason_err:
            err_msg = finished_reason_err
        elif finished_reason:
            detail = err_field or stderr_text
            err_msg = (
                f"Antigravity CLI request ended early (finished_reason: {finished_reason})"
                + (f": {detail}" if detail else "")
            )
        else:
            err_msg = (
                err_field
                or stderr_text
                or stdout_text
                or (
                    "Antigravity CLI exited without emitting a JSON result envelope"
                    if missing_json_envelope and proc.returncode == 0
                    else f"Antigravity CLI exited with code {proc.returncode}"
                )
            )
        return {
            "ok": False,
            "error": err_msg,
            "finished_reason": finished_reason,
            "settings_enforced": settings_enforced,
            "usage": vertex_usage,
            "parsed": parsed,
            "conversation_id": conv_id_out,
            "num_turns": num_turns_out,
            **({"containment_warning": sandbox_warning} if sandbox_warning else {}),
        }

    text_out = ""
    if isinstance(parsed, dict):
        if "structured_output" in parsed and parsed["structured_output"] is not None:
            so = parsed["structured_output"]
            text_out = so if isinstance(so, str) else json.dumps(so)
        elif isinstance(parsed.get("response"), str):
            text_out = parsed["response"]
        elif isinstance(parsed.get("result"), str):
            text_out = parsed["result"]
    elif stdout_text:
        text_out = stdout_text

    return {
        "ok": True,
        "settings_enforced": settings_enforced,
        "text": text_out,
        "usage": vertex_usage,
        "parsed": parsed,
        "conversation_id": conv_id_out,
        "num_turns": num_turns_out,
        **({"containment_warning": sandbox_warning} if sandbox_warning else {}),
    }


def _ask_resume_key(
    request: Mapping[str, Any],
    model: str,
    effort: str | None,
    system_instruction: str,
    env: Mapping[str, str] | None,
    *,
    agent_name: str | None = None,
) -> str | None:
    """Return the conversation lookup key for a resumable ask, or None when it cannot resume."""
    if request.get("stateless"):
        return None
    from server.agy_state import conversation_key, conversation_ttl_seconds

    prefix = str(request.get("prompt_prefix") or "")
    session_id = str(request.get("session_id") or "").strip()
    if not prefix.strip() or not str(request.get("prompt_delta") or "").strip() or not session_id:
        return None
    if conversation_ttl_seconds(env) <= 0:
        return None
    conv_tag = str(request.get("conversation_tag") or "").strip()
    effective_session = f"{session_id}:{conv_tag}" if conv_tag else session_id
    key_prefix = f"{system_instruction}\x00{prefix}"
    if agent_name:
        key_prefix = f"{key_prefix}\x00agent={agent_name}"
    return conversation_key(
        session_id=effective_session,
        model=model,
        effort=effort,
        workspace=str(request.get("workspace_root") or ""),
        prefix=key_prefix,
        config_dir=str(agy_cli_config_dir(env)),
    )


def _build_ask_agent_markdown(*, allow_read_file: bool, read_tool: str = "read_file") -> tuple[str, str]:
    """Return `(agent_name, markdown)` for a minimal single-shot `agy` agent."""
    if allow_read_file:
        name = _ASK_MINIMAL_MEDIA_AGENT_NAME
        desc = "Minimal single-shot Q&A agent with file reading for attached media."
        tools_yaml = f"tools:\n  - {read_tool}"
        body = "You are a concise, accurate assistant. Answer directly from the prompt context and attached files provided."
    else:
        name = _ASK_MINIMAL_AGENT_NAME
        desc = "Minimal single-shot Q&A agent without default tools or prompt sections."
        tools_yaml = "tools: []"
        body = "You are a concise, accurate assistant. Answer directly from the prompt context provided."
    markdown = (
        "---\n"
        f"name: {name}\n"
        f"description: {desc}\n"
        "mainAgent: true\n"
        "subagent: false\n"
        "hidden: true\n"
        "excludeDefaultComponents: true\n"
        f"{tools_yaml}\n"
        "inheritCustomizations: false\n"
        "inheritMcp: false\n"
        "---\n"
        f"{body}\n"
    )
    return name, markdown


def _stage_ask_minimal_agent(
    target_dir: str | Path,
    *,
    allow_read_file: bool,
    read_tool: str = "read_file",
) -> str | None:
    """Atomically write the static minimal agent Markdown into `target_dir/.agents/agents/`.

    Returns the agent name on success, or None if staging is refused (symlinked
    path) or fails with an `OSError`, so callers can fall back to the default
    agent under the existing permission deny rules.
    """
    name, markdown = _build_ask_agent_markdown(allow_read_file=allow_read_file, read_tool=read_tool)
    base = Path(target_dir)
    dot_agents = base / ".agents"
    agents_dir = dot_agents / "agents"
    tmp_name: str | None = None
    try:
        for candidate in (dot_agents, agents_dir):
            if candidate.is_symlink() or (candidate.exists() and not candidate.is_dir()):
                return None
            candidate.mkdir(mode=0o700, exist_ok=True)
        dest = agents_dir / f"{name}.md"
        if dest.is_symlink() or (dest.exists() and not dest.is_file()):
            return None
        fd, tmp_name = tempfile.mkstemp(prefix=f".{name}.", dir=str(agents_dir))
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            handle.write(markdown)
        os.chmod(tmp_name, 0o600)
        os.replace(tmp_name, dest)
        tmp_name = None
        return name
    except OSError:
        if tmp_name is not None:
            with contextlib.suppress(OSError):
                os.unlink(tmp_name)
        return None


def _is_unknown_agent_error(err_text: str, agent_name: str | None) -> bool:
    """Return True when `agy` rejected `agent_name` as unknown or unavailable."""
    if not agent_name or not err_text:
        return False
    escaped = re.escape(agent_name)
    pattern = (
        rf'unknown agent\s+(?:'
        rf'(?P<quote>\\?["\']){escaped}(?P=quote)'
        rf'|{escaped}(?=$|[^A-Za-z0-9_.\-\'"/])'
        rf')'
    )
    return re.search(pattern, err_text, re.IGNORECASE) is not None


def _decode_ask_media_parts(media_parts: Sequence[Any] | None) -> list[tuple[str, bytes]]:
    """Validate and base64-decode inline `media_parts` into `(filename, data)` pairs."""
    if not media_parts or isinstance(media_parts, (str, bytes, bytearray)):
        return []
    import base64

    ext_by_mime = {
        "image/png": ".png",
        "image/jpeg": ".jpg",
        "image/webp": ".webp",
        "image/gif": ".gif",
        "image/heic": ".heic",
        "image/heif": ".heif",
        "application/pdf": ".pdf",
        "audio/wav": ".wav",
        "audio/mpeg": ".mp3",
        "audio/ogg": ".ogg",
        "audio/flac": ".flac",
        "video/mp4": ".mp4",
        "video/quicktime": ".mov",
        "video/webm": ".webm",
        "video/mpeg": ".mpeg",
    }
    decoded: list[tuple[str, bytes]] = []
    for idx, part in enumerate(media_parts, start=1):
        if not isinstance(part, Mapping):
            continue
        inline = part.get("inlineData") or part.get("inline_data")
        if not isinstance(inline, Mapping):
            continue
        raw_b64 = inline.get("data")
        if not isinstance(raw_b64, str) or not raw_b64:
            continue
        compact_b64 = re.sub(r"\s+", "", raw_b64)
        if not compact_b64:
            continue
        mime = str(inline.get("mimeType") or inline.get("mime_type") or "").lower()
        try:
            payload = base64.b64decode(compact_b64, validate=True)
        except (ValueError, TypeError):
            continue
        if not payload:
            continue
        ext = ext_by_mime.get(mime, ".bin")
        decoded.append((f"attachment_{idx}{ext}", payload))
    return decoded


def _write_decoded_ask_media_parts(
    target_dir: str | Path,
    decoded_parts: Sequence[tuple[str, bytes]],
) -> str:
    """Write pre-decoded `(filename, data)` media items into `target_dir/.agy_media`."""
    if not decoded_parts:
        return ""
    media_dir = Path(target_dir) / ".agy_media"
    media_dir.mkdir(parents=True, exist_ok=True, mode=0o700)
    with contextlib.suppress(OSError):
        os.chmod(media_dir, 0o700)
    staged_rels: list[str] = []
    for fname, payload in decoded_parts:
        try:
            dest_file = media_dir / fname
            dest_file.write_bytes(payload)
            with contextlib.suppress(OSError):
                os.chmod(dest_file, 0o600)
            staged_rels.append(f".agy_media/{fname}")
        except OSError:
            continue
    if not staged_rels:
        return ""
    return f"\n\n[Attached media files in workspace: {', '.join(staged_rels)}]"


def _stage_ask_media_parts(target_dir: str | Path, media_parts: Sequence[Any] | None) -> str:
    """Write inline `media_parts` into `target_dir/.agy_media` so `agy` can inspect them locally."""
    return _write_decoded_ask_media_parts(target_dir, _decode_ask_media_parts(media_parts))


def run_agy_cli_ask(request: dict[str, Any]) -> dict[str, Any]:
    """Execute an `ask_gemini` / QA audit call via `agy --output-format json --mode plan`.

    Delta resume: when the request splits its prompt into `prompt_prefix` (the stable
    context) and `prompt_delta` (the new question) and names a `session_id`, a follow-up
    on the same context resumes the earlier `agy` conversation and sends only the question.
    A conversation is reused only for the same session, model, effort, workspace, and
    context, and only while it is fresh. If the resume fails for any reason, the stored
    entry is dropped and the full prompt is sent in a new conversation. The prompt always
    goes over stdin. Usage on a resumed turn is reported as that turn's delta.
    """
    from server.agy_state import (
        conversation_workspace_dir,
        forget_conversation,
        lookup_conversation,
        release_conversation_lease,
        remember_conversation,
    )

    env = request.get("env") if isinstance(request.get("env"), Mapping) else None
    _sync_agy_auth_state(env)
    ensure_enterprise_seat_ready(env)
    agy_bin = _resolve_or_bootstrap_agy_bin(env)

    from server.regions import DEFAULT_FAST_MODEL

    requested_model = str(request.get("model") or DEFAULT_FAST_MODEL)
    effort = map_thinking_level_to_effort(request.get("thinking_level"), requested_model)
    active_model, active_effort, reroute_note = _resolve_cached_model_for_cli(
        agy_bin, requested_model, effort, env=env
    )

    prompt = str(request.get("prompt") or "")
    sys_inst = str(request.get("system_instruction") or "").strip()
    raw_media = request.get("media_parts")
    media_parts = (
        raw_media
        if isinstance(raw_media, Sequence) and not isinstance(raw_media, (str, bytes, bytearray))
        else None
    )
    decoded_media = _decode_ask_media_parts(media_parts)
    has_media = bool(decoded_media)
    no_tools_note = (
        "[Single-Shot Query Mode: Inspect the attached media files and prompt context below without modifying workspace files.]"
        if has_media
        else "[Single-Shot Query Mode: Answer directly from the prompt context below without invoking workspace tools.]"
    )
    if sys_inst:
        full_prompt = f"{sys_inst}\n\n{no_tools_note}\n\n{prompt}"
    else:
        full_prompt = f"{no_tools_note}\n\n{prompt}"

    if request.get("timeout_seconds") is not None:
        timeout_seconds = float(request["timeout_seconds"])
    elif request.get("timeout_ms") is not None:
        timeout_seconds = float(request["timeout_ms"]) / 1000.0
    else:
        timeout_seconds = 180.0
    ask_deadline = time.monotonic() + timeout_seconds
    attempts_started = [0]

    def _next_attempt_timeout() -> float:
        remaining = ask_deadline - time.monotonic()
        floor = _MIN_ATTEMPT_SECONDS if attempts_started[0] else 0.0
        if remaining <= floor:
            raise TimeoutError(
                f"Antigravity CLI request timed out after {timeout_seconds:.1f}s"
            )
        attempts_started[0] += 1
        return max(0.05, remaining)

    minimal_agent_supported = supports_agy_minimal_agent(agy_bin, env=env) and not _is_minimal_agent_rejected(
        agy_bin, env=env
    )
    parsed_cli_ver = parse_agy_version_tuple(probe_agy_cli_version(agy_bin, env=env)) if minimal_agent_supported else None
    media_read_tool = (
        "read_file"
        if parsed_cli_ver is not None and parsed_cli_ver >= _READ_FILE_TOOL_VERSION_TUPLE
        else "view_file"
    )
    requested_agent = (
        (_ASK_MINIMAL_MEDIA_AGENT_NAME if has_media else _ASK_MINIMAL_AGENT_NAME)
        if minimal_agent_supported
        else None
    )
    lookup_key = _ask_resume_key(
        request, active_model, active_effort, sys_inst, env, agent_name=requested_agent
    )
    resumed = lookup_conversation(lookup_key, env) if lookup_key else None
    lease_held = resumed is not None and bool(lookup_key)
    failed_attempts_usage = convert_agy_usage_to_vertex(None)
    stop_evt = request.get("stop_event") if isinstance(request.get("stop_event"), threading.Event) else None
    active_agent: str | None = None
    fallback_triggered = False

    try:
        with tempfile.TemporaryDirectory(prefix="cc-agy-ask-") as temp_cwd:
            ask_cwd = str(conversation_workspace_dir(lookup_key, env)) if lookup_key else temp_cwd
            media_note = _write_decoded_ask_media_parts(ask_cwd, decoded_media)
            active_cwd = ask_cwd
            active_media_note = media_note
            staged_media_cwds: set[str] = {ask_cwd} if media_note else set()
            try:
                effective_full_prompt = f"{full_prompt}{active_media_note}" if active_media_note else full_prompt
                out: dict[str, Any] | None = None
                def _try_resume_ask(
                    conv_key: str,
                    conv_entry: Mapping[str, Any],
                    cwd: str,
                    cur_media_note: str,
                ) -> dict[str, Any] | None:
                    nonlocal lease_held
                    delta_prompt = f"{no_tools_note}\n\n{request['prompt_delta']}{cur_media_note}"
                    resume_budget = _next_attempt_timeout()
                    if resume_budget >= _MIN_ATTEMPT_SECONDS * 2.5:
                        resume_budget = min(resume_budget, max(_MIN_ATTEMPT_SECONDS, resume_budget * 0.6))
                    try:
                        attempt = _run_json_envelope_once(
                            agy_bin=agy_bin,
                            prompt_text=delta_prompt,
                            cwd=cwd,
                            model=active_model,
                            effort=active_effort,
                            json_schema=None,
                            timeout_seconds=resume_budget,
                            env=env,
                            conversation_id=conv_entry["conversation_id"],
                            stop_event=stop_evt,
                            allow_read_file=bool(cur_media_note),
                        )
                    except TimeoutError as exc:
                        forget_conversation(conv_key, env)
                        lease_held = False
                        raw_partial = getattr(exc, "partial_usage", None)
                        if isinstance(raw_partial, Mapping) and any(raw_partial.values()):
                            timed_out_delta, _, _, _ = _compute_conversation_turn_delta(
                                turn_usage=dict(raw_partial),
                                step_usage_sum={},
                                cur_num_turns=int(conv_entry["turns"]) + 1,
                                base_usage=conv_entry["usage"],
                                base_turns=conv_entry["turns"],
                                had_resumed_conversation=True,
                            )
                            _merge_usage(failed_attempts_usage, timed_out_delta)
                            exc.partial_usage = {}  # type: ignore[attr-defined]
                        if ask_deadline - time.monotonic() <= _MIN_ATTEMPT_SECONDS:
                            raise
                        return None
                    if not attempt["ok"]:
                        forget_conversation(conv_key, env)
                        lease_held = False
                        failed_delta, _, _, _ = _compute_conversation_turn_delta(
                            turn_usage=attempt["usage"],
                            step_usage_sum={},
                            cur_num_turns=int(attempt.get("num_turns") or 0),
                            base_usage=conv_entry["usage"],
                            base_turns=conv_entry["turns"],
                            had_resumed_conversation=True,
                        )
                        _merge_usage(failed_attempts_usage, failed_delta)
                        return None
                    return attempt

                if resumed is not None and lookup_key:
                    out = _try_resume_ask(lookup_key, resumed, ask_cwd, media_note)
                    if out is None:
                        resumed = None
                if out is None:
                    if minimal_agent_supported:
                        active_agent = _stage_ask_minimal_agent(
                            active_cwd, allow_read_file=bool(active_media_note), read_tool=media_read_tool
                        )
                    out = _run_json_envelope_once(
                        agy_bin=agy_bin,
                        prompt_text=effective_full_prompt,
                        cwd=active_cwd,
                        model=active_model,
                        effort=active_effort,
                        json_schema=None,
                        timeout_seconds=_next_attempt_timeout(),
                        env=env,
                        stop_event=stop_evt,
                        allow_read_file=bool(active_media_note),
                        agent=active_agent,
                    )
                    if (
                        not out["ok"]
                        and active_agent
                        and int(out.get("num_turns") or 0) == 0
                        and _is_unknown_agent_error(str(out.get("error") or ""), active_agent)
                    ):
                        _note_minimal_agent_rejected(agy_bin, env=env)
                        if ask_deadline - time.monotonic() > _MIN_ATTEMPT_SECONDS:
                            _merge_usage(failed_attempts_usage, out["usage"])
                            active_agent = None
                            fallback_triggered = True
                            fallback_key = _ask_resume_key(
                                request, active_model, active_effort, sys_inst, env, agent_name=None
                            )
                            fallback_cwd = (
                                str(conversation_workspace_dir(fallback_key, env)) if fallback_key else temp_cwd
                            )
                            if fallback_cwd != active_cwd:
                                active_cwd = fallback_cwd
                                active_media_note = _write_decoded_ask_media_parts(active_cwd, decoded_media)
                                if active_media_note:
                                    staged_media_cwds.add(active_cwd)
                                effective_full_prompt = (
                                    f"{full_prompt}{active_media_note}" if active_media_note else full_prompt
                                )
                            fallback_out: dict[str, Any] | None = None
                            fallback_resumed = lookup_conversation(fallback_key, env) if fallback_key else None
                            if fallback_resumed is not None and fallback_key:
                                lookup_key = fallback_key
                                lease_held = True
                                requested_agent = None
                                fallback_out = _try_resume_ask(
                                    fallback_key, fallback_resumed, active_cwd, active_media_note
                                )
                                if fallback_out is not None:
                                    resumed = fallback_resumed
                            if fallback_out is not None:
                                out = fallback_out
                            else:
                                out = _run_json_envelope_once(
                                    agy_bin=agy_bin,
                                    prompt_text=effective_full_prompt,
                                    cwd=active_cwd,
                                    model=active_model,
                                    effort=active_effort,
                                    json_schema=None,
                                    timeout_seconds=_next_attempt_timeout(),
                                    env=env,
                                    stop_event=stop_evt,
                                    allow_read_file=bool(active_media_note),
                                )
                seen_ask_states: set[tuple[str, str | None]] = {(active_model, active_effort)}
                for _retry_idx in range(2):
                    if out["ok"] or resumed is not None:
                        break
                    retry_spec = _maybe_retry_model_error(
                        err_text=out["error"],
                        agy_bin=agy_bin,
                        requested_model=active_model,
                        effort=active_effort,
                        env=env,
                    )
                    if retry_spec is None:
                        break
                    next_model, next_effort, reroute_note = retry_spec
                    if (next_model, next_effort) in seen_ask_states:
                        break
                    if ask_deadline - time.monotonic() <= _MIN_ATTEMPT_SECONDS:
                        break
                    seen_ask_states.add((next_model, next_effort))
                    _merge_usage(failed_attempts_usage, out["usage"])
                    active_model, active_effort = next_model, next_effort
                    out = _run_json_envelope_once(
                        agy_bin=agy_bin,
                        prompt_text=effective_full_prompt,
                        cwd=active_cwd,
                        model=active_model,
                        effort=active_effort,
                        json_schema=None,
                        timeout_seconds=_next_attempt_timeout(),
                        env=env,
                        stop_event=stop_evt,
                        allow_read_file=bool(active_media_note),
                        agent=active_agent,
                    )
            finally:
                for staged_cwd in staged_media_cwds:
                    shutil.rmtree(Path(staged_cwd) / ".agy_media", ignore_errors=True)

        if not out["ok"]:
            err_msg = str(out["error"])
            if is_agy_auth_error(err_msg):
                if is_agy_oauth_credential_rejected(err_msg):
                    _note_agy_auth_failure(env)
                err_msg = _format_auth_remediation(err_msg, agy_bin, env=env)
            exc = RuntimeError(err_msg)
            partial = dict(out["usage"])
            _merge_usage(partial, failed_attempts_usage)
            exc.partial_usage = partial  # type: ignore[attr-defined]
            if out.get("containment_warning"):
                exc.partial_containment_warning = str(out["containment_warning"])  # type: ignore[attr-defined]
            raise exc

        _note_agy_call_succeeded(env)

        turn_usage: dict[str, int] = dict(out["usage"])
        cumulative_usage = dict(out["usage"])
        cumulative_turns = max(1, int(out.get("num_turns") or 0))
        if resumed is not None:
            turn_usage, cumulative_usage, cumulative_turns, _ = _compute_conversation_turn_delta(
                turn_usage=out["usage"],
                step_usage_sum={},
                cur_num_turns=int(out.get("num_turns") or 0),
                base_usage=resumed["usage"],
                base_turns=resumed["turns"],
                had_resumed_conversation=True,
            )
        _merge_usage(turn_usage, failed_attempts_usage)

        effective_conv_agent = requested_agent if resumed is not None else active_agent
        conversation_id = out.get("conversation_id") or (resumed["conversation_id"] if resumed else None)
        store_key = _ask_resume_key(
            request, active_model, active_effort, sys_inst, env, agent_name=effective_conv_agent
        )
        should_remember = effective_conv_agent == requested_agent or (
            fallback_triggered and effective_conv_agent is None
        )
        if store_key and conversation_id and should_remember:
            remember_conversation(
                store_key, str(conversation_id), turns=cumulative_turns, usage=cumulative_usage, env=env
            )
            if store_key == lookup_key:
                lease_held = False

        return {
            "text": str(out.get("text") or ""),
            "usage": turn_usage,
            "reroute_note": reroute_note,
            "agy_conversation_id": conversation_id,
            "resumed_conversation": resumed is not None,
            "settings_enforced": bool(out.get("settings_enforced")),
            "minimal_agent": effective_conv_agent,
            **({"containment_warning": str(out["containment_warning"])} if out.get("containment_warning") else {}),
        }
    except TimeoutError as exc:
        merged_partial = convert_agy_usage_to_vertex(None)
        raw_exc_partial = getattr(exc, "partial_usage", None)
        if isinstance(raw_exc_partial, Mapping):
            _merge_usage(merged_partial, dict(raw_exc_partial))
        _merge_usage(merged_partial, failed_attempts_usage)
        if any(merged_partial.values()):
            exc.partial_usage = merged_partial  # type: ignore[attr-defined]
        raise
    finally:
        if lease_held and lookup_key:
            release_conversation_lease(lookup_key, env)


def run_agy_cli_structured_writer(
    *,
    prompt: str,
    system_instruction: str,
    model: str,
    thinking_level: str | None,
    json_schema: dict[str, Any],
    timeout_seconds: float = 300.0,
    read_budget: int = 0,
    workspace_dir: str | Path | None = None,
    env: Mapping[str, str] | None = None,
) -> tuple[str, dict[str, int]]:
    """Run a structured JSON-schema batch writer turn via `agy --output-format json`."""
    _sync_agy_auth_state(env)
    ensure_enterprise_seat_ready(env)
    agy_bin = _resolve_or_bootstrap_agy_bin(env)
    effort = map_thinking_level_to_effort(thinking_level, model)
    active_model, active_effort, _note = _resolve_cached_model_for_cli(
        agy_bin, model, effort, env=env
    )

    if read_budget > 0 and workspace_dir and Path(workspace_dir).is_dir():
        budget_rule = (
            f"[Read-Only Batch Writer Mode: You may read at most {int(read_budget)} workspace file(s) "
            "if needed, must NOT edit files or run commands, and must return valid JSON matching the schema.]"
        )
        full_prompt = f"{system_instruction.strip()}\n\n{budget_rule}\n\n{prompt}"
        out = _consume_writer_envelope(
            agy_bin=agy_bin,
            full_prompt=full_prompt,
            cwd=str(workspace_dir),
            active_model=active_model,
            active_effort=active_effort,
            json_schema=json_schema,
            timeout_seconds=timeout_seconds,
            env=env,
            allow_read_file=True,
        )
    else:
        budget_rule = (
            "[Pure Generation Batch Writer Mode: Do NOT call any tools; generate the JSON object "
            "matching the schema directly from the provided prompt context.]"
        )
        full_prompt = f"{system_instruction.strip()}\n\n{budget_rule}\n\n{prompt}"
        with tempfile.TemporaryDirectory(prefix="cc-agy-writer-") as empty_cwd:
            out = _consume_writer_envelope(
                agy_bin=agy_bin,
                full_prompt=full_prompt,
                cwd=empty_cwd,
                active_model=active_model,
                active_effort=active_effort,
                json_schema=json_schema,
                timeout_seconds=timeout_seconds,
                env=env,
                allow_read_file=False,
            )

    if not out["ok"]:
        err_msg = str(out["error"])
        if is_agy_auth_error(err_msg):
            if is_agy_oauth_credential_rejected(err_msg):
                _note_agy_auth_failure(env)
            err_msg = _format_auth_remediation(err_msg, agy_bin, env=env)
        exc = RuntimeError(err_msg)
        exc.partial_usage = out["usage"]  # type: ignore[attr-defined]
        raise exc

    _note_agy_call_succeeded(env)
    return str(out.get("text") or ""), out["usage"]


def _consume_writer_envelope(
    *,
    agy_bin: str,
    full_prompt: str,
    cwd: str,
    active_model: str,
    active_effort: str | None,
    json_schema: dict[str, Any],
    timeout_seconds: float,
    env: Mapping[str, str] | None,
    allow_read_file: bool = False,
) -> dict[str, Any]:
    cur_model = active_model
    cur_effort = active_effort
    cur_schema: dict[str, Any] | None = json_schema
    seen_model_states: set[tuple[str, str | None]] = {(cur_model, cur_effort)}
    out: dict[str, Any] = {"ok": False, "error": "Writer did not execute", "usage": convert_agy_usage_to_vertex(None)}
    failed_attempts_usage = convert_agy_usage_to_vertex(None)

    def _with_failed_usage(result: dict[str, Any]) -> dict[str, Any]:
        total = dict(result.get("usage") or convert_agy_usage_to_vertex(None))
        _merge_usage(total, failed_attempts_usage)
        return {**result, "usage": total}

    for _attempt in range(4):
        if _attempt:
            _merge_usage(failed_attempts_usage, out["usage"])
        out = _run_json_envelope_once(
            agy_bin=agy_bin,
            prompt_text=full_prompt,
            cwd=cwd,
            model=cur_model,
            effort=cur_effort,
            json_schema=cur_schema,
            timeout_seconds=timeout_seconds,
            env=env,
            allow_read_file=allow_read_file,
        )
        if out["ok"]:
            return _with_failed_usage(out)
        err_str = str(out.get("error") or "")
        err_low = err_str.lower()
        if cur_schema is not None and "--json-schema" in err_str and (
            "not supported" in err_low
            or "unknown" in err_low
            or "unrecognized" in err_low
            or "flag provided but not defined" in err_low
        ):
            cur_schema = None
            continue
        retry_spec = _maybe_retry_model_error(
            err_text=err_str,
            agy_bin=agy_bin,
            requested_model=cur_model,
            effort=cur_effort,
            env=env,
        )
        if retry_spec is not None:
            next_model, next_effort, _ = retry_spec
            if (next_model, next_effort) not in seen_model_states:
                seen_model_states.add((next_model, next_effort))
                cur_model, cur_effort = next_model, next_effort
                continue
        return _with_failed_usage(out)
    return _with_failed_usage(out)

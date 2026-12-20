---
name: doctor
description: Run offline environment, authentication, SDK, workspace, and test-runner diagnostics for cc-agy-plugin
---

Call `doctor` on the `vertex` (Claude Code) or `agy` (Cursor, OpenCode, Codex, Antigravity) MCP server.

If the `vertex` MCP server is not loaded (for example `/mcp` shows no MCP servers or the `doctor` MCP tool is unavailable), run the offline CLI doctor via Bash instead of asking the user to reload or restart:

```bash
ROOT="${CLAUDE_PLUGIN_ROOT:-}"
DATA="${XDG_DATA_HOME:-$HOME/.local/share}"
for candidate in "$ROOT" "$DATA/cc-agy-plugin/current" "$DATA/cc-agy-plugin/repo"; do
  [ -f "$candidate/scripts/py.sh" ] && ROOT="$candidate" && break
done
if [ -f "$ROOT/scripts/py.sh" ]; then
  sh "$ROOT/scripts/py.sh" "$ROOT/server/install.py" --doctor --human
else
  echo "cc-agy-plugin install not found (set CLAUDE_PLUGIN_ROOT or check \$XDG_DATA_HOME/cc-agy-plugin)" >&2
fi
```

Report:
1. Overall `status` (`ok`, `degraded`, or `error`), active `cost_profile` (`economy`, `balanced`, or `quality`), `default_delegate_model`, and `default_ask_model`.
2. Any Claude Code `managed-settings.json` policy block (`claude_managed_policy.blocks_plugin_mcp` / `allowManagedMcpServersOnly: true`). If blocked, explain immediately that Claude Code is silently filtering out the local `vertex` MCP server and **do not** tell the user to run `/reload-plugins` or restart Claude Code; show the exact `serverCommand` remediation from `doctor` instead.
3. Authentication mode (`gemini_enterprise` via `agy` CLI, `api_key`, or `vertex`), `agy` CLI binary/sign-in readiness or project/region if configured, and whether a custom Vertex gateway is active (never echo raw API keys or OAuth tokens).
4. Installed SDKs (`google-genai`, `google-antigravity`, `ctx-harness` Straitjacket), git workspace file count, detected language test runner, and receipt store writability.
5. Any `issues`, `warnings`, and exact `remediations`.

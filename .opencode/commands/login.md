---
description: Sign in to Gemini Enterprise for cc-agy-plugin, repair a saved sign-in, or check active auth mode (--status / --status --live, --force for a fresh sign-in)
---

Before running the command below, tell the user:
- If `--status` is in `$ARGUMENTS`: "Checking your active cc-agy-plugin auth mode and Antigravity CLI sign-in status (read-only)."
- Otherwise: "Checking your Gemini Enterprise sign-in. On a local desktop, a browser window may open for Google sign-in (waits up to 90 seconds); over SSH or headless Linux, a sign-in link will appear next."

Then run the sign-in helper (keep `--force` if the user asked for a fresh sign-in):

```bash
ROOT="${CC_AGY_INSTALL_REPO_DIR:-}"
DATA="${XDG_DATA_HOME:-$HOME/.local/share}"
for candidate in "$ROOT" "$DATA/cc-agy-plugin/current" "$DATA/cc-agy-plugin/repo"; do
  [ -f "$candidate/scripts/py.sh" ] && ROOT="$candidate" && break
done
sh "$ROOT/scripts/py.sh" "$ROOT/server/agy_login.py" --start --json $ARGUMENTS
```

1. If `--status` was passed: report `active_auth_mode`, `configured_auth_mode`, `signed_in`,
   `tier_id`, `tier_verified_enterprise`, `project`, `agy_version`, and any `agy_live_status`
   output, then stop.
2. `"already_signed_in": true` or `"signed_in": true`: done. Call `agy_doctor` on the `agy` MCP server.
3. `"auth_url"` present: show `short_url` on its own line if set, then the full `auth_url` on its own
   line, unindented. Only if `clipboard_requested` is true, add "it may also be on your clipboard".
   `"reused": true` means the earlier link is still valid. Show any `note` first (why the browser
   step was skipped). Ask the user to sign in with their Gemini
   Enterprise work account, click **Copy to Clipboard** on the Antigravity page, and paste the code.
   Then run the `complete_command` from the JSON with the code in place of `<PASTE_CODE>`, show its
   `[OK]`, `[NOTE]` or `[FAIL]` line as written, and call `agy_doctor`.
4. `"ok": false`: show the `error` and stop.

Never echo raw tokens. Never tell the user to sign in with `agy -p`.

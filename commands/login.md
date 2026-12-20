---
name: login
description: Sign in to Gemini Enterprise, repair a saved sign-in, or check active auth mode (--status / --status --live). Pass --force to always start a fresh sign-in.
---

Before running the command below, tell the user:
- If `--status` is in `$ARGUMENTS`: "Checking your active cc-agy-plugin auth mode and Antigravity CLI sign-in status (read-only)."
- Otherwise: "Checking your Gemini Enterprise sign-in. On a local desktop, a browser window may open for Google sign-in (waits up to 90 seconds); over SSH or headless Linux, a sign-in link will appear next."

Then run the sign-in helper. Pass through what the user typed after the command (`--status` or
`--status --live` to inspect the active auth mode/tier/project without signing in, `--force` for a
fresh sign-in, `--project <ID>` to pick the seat project):

```bash
ROOT="${CLAUDE_PLUGIN_ROOT:-}"
DATA="${XDG_DATA_HOME:-$HOME/.local/share}"
for candidate in "$ROOT" "$DATA/cc-agy-plugin/current" "$DATA/cc-agy-plugin/repo"; do
  [ -f "$candidate/scripts/py.sh" ] && ROOT="$candidate" && break
done
sh "$ROOT/scripts/py.sh" "$ROOT/server/agy_login.py" --start --json $ARGUMENTS
```

Handle the JSON:

1. If `--status` was passed: report `active_auth_mode`, `configured_auth_mode`, `signed_in`,
   `tier_id`, `tier_verified_enterprise`, `project`, `agy_version`, and any `agy_live_status`
   output, then stop (never echo raw tokens).
2. `"already_signed_in": true` or `"signed_in": true`: the sign-in works (the helper repairs a saved
   sign-in that was missing its license). Go to step 4.
3. `"auth_url"` is present:
   - If `short_url` is set, show it on its own line first.
   - Show the full `auth_url` on its own line, unindented, then `[Sign in with Google](<auth_url>)`.
   - Only if `clipboard_requested` is true, add "it may also be on your clipboard" (some terminals,
     such as macOS Terminal.app, ignore clipboard requests).
   - `"reused": true` means the link from earlier is still valid; show it again.
   - If there is a `note`, show it first: it says why the browser sign-in was skipped.
   - Ask the user to sign in with their Gemini Enterprise work account, click **Copy to Clipboard**
     on the Antigravity page, and paste the code here.
   - When they paste it, run the `complete_command` from the JSON with the code in place of
     `<PASTE_CODE>`. It looks up the user's license and project, so the first `agy` call works.
   - `[OK]` lines report the tier and project. Show any `[NOTE]` (other seat projects). A `[FAIL]`
     line says exactly what to do next; show it as written.
4. Verify:
   ```bash
   ROOT="${CLAUDE_PLUGIN_ROOT:-}"
DATA="${XDG_DATA_HOME:-$HOME/.local/share}"
for candidate in "$ROOT" "$DATA/cc-agy-plugin/current" "$DATA/cc-agy-plugin/repo"; do
  [ -f "$candidate/scripts/py.sh" ] && ROOT="$candidate" && break
done
   sh "$ROOT/scripts/py.sh" "$ROOT/server/install.py" --doctor --human --auth gemini-enterprise
   ```
5. `"ok": false`: show the `error` and stop.

Never echo raw tokens. Never tell the user to sign in with `agy -p`: print mode gives up after
60 seconds on a headless machine.

<p align="center">
  <img src="assets/overview.svg" alt="The Lead agent sends a brief to cc-agy-plugin, which runs a Gemini worker in an isolated copy, tests the result, and returns a signed, costed diff" width="100%">
</p>

# cc-agy-plugin

<p align="center">
  <a href="https://github.com/manishkjs/cc-agy-plugin/actions/workflows/validate.yml"><img src="https://github.com/manishkjs/cc-agy-plugin/actions/workflows/validate.yml/badge.svg" alt="Validate"></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/license-Apache%202.0-blue" alt="License: Apache 2.0"></a>
  <a href=".claude-plugin/plugin.json"><img src="https://img.shields.io/badge/version-0.4.4-1a73e8" alt="Version"></a>
  <a href="pyproject.toml"><img src="https://img.shields.io/badge/python-3.10%2B-3776ab" alt="Python 3.10+"></a>
</p>

**Your coding agent plans and reviews. Gemini workers do the typing.** cc-agy-plugin works inside Claude Code, Cursor, OpenCode, Codex, and Antigravity. When files need to be written, refactored, or debugged, your agent hands a short brief to a Gemini worker that runs in a separate git copy of your repo. The plugin runs your tests on the result, merges only what passes, and writes a signed receipt with the cost in cents.

You keep typing prompts and reviewing diffs the way you do today. See [benchmarks](#benchmarks) for the 26-task evaluation suite status on the current Gemini 4 lineup.

<table>
<tr><td><b>Lower cost per task</b></td><td>Everyday reads, edits, and test retries run on <code>gemini-4-hydrogen</code>. A stronger Gemini model steps in only when a check fails or a retry is needed.</td></tr>
<tr><td><b>A working tree that stays clean</b></td><td>Workers edit a disposable git copy. Nothing reaches your repo until the checks pass and the diff is applied.</td></tr>
<tr><td><b>Checks on every job</b></td><td>The plugin runs your tests when it finds them. With no tests, it falls back to syntax and compile checks for Python, TypeScript/JS, Go, Rust, Bash, and JSON.</td></tr>
<tr><td><b>Receipts you can audit</b></td><td>Every run writes an HMAC-SHA256 signed receipt with token counts and cost in cents. Set a daily spend cap with <code>--max-daily-cents</code>.</td></tr>
<tr><td><b>One-call undo</b></td><td>Each applied job keeps backups of the files it touched, so you can revert that job alone.</td></tr>
<tr><td><b>Four ways to connect</b></td><td>A Gemini Enterprise seat, a Google AI Studio API key, a Vertex AI project, or an AI gateway such as LiteLLM or Bifrost.</td></tr>
<tr><td><b>A free preflight</b></td><td><code>doctor</code> checks credentials, SDKs, git state, and your test runner offline, at 0 tokens.</td></tr>
</table>

---

## Install

You need `git` and Python 3.10 or newer. On a Mac, Homebrew's Python works (`brew install python@3.13`); the system `python3` is too old.

### One command

Paste this into a terminal (or into Claude Code):

```bash
curl -fsSL https://raw.githubusercontent.com/manishkjs/cc-agy-plugin/main/scripts/quickstart.sh | bash
```

It asks which tool you use and how you connect, signs you in to Gemini Enterprise if you picked a seat, and runs a free `doctor` check. To skip the questions, pass the answers yourself:

```bash
curl -fsSL https://raw.githubusercontent.com/manishkjs/cc-agy-plugin/main/scripts/quickstart.sh | bash -s -- --host claude --auth gemini-enterprise
```

`--host` takes `claude`, `cursor`, `opencode`, `codex`, `agy`, or `all`. `--auth` takes `gemini-enterprise`, `api-key`, `vertex`, or `gateway`.

When it finishes, quit and reopen your tool (in Claude Code, `/reload-plugins` also works for the session you installed from).

### Step by step

The same install, one step at a time, if you want to see each part.

1. **Get the code.**
   ```bash
   git clone https://github.com/manishkjs/cc-agy-plugin ~/.local/share/cc-agy-plugin/repo
   cd ~/.local/share/cc-agy-plugin/repo
   ```
2. **Preview what the installer will change** (writes nothing):
   ```bash
   sh scripts/py.sh server/install.py --host claude --auth gemini-enterprise --dry-run
   ```
   `scripts/py.sh` picks a Python 3.10+ for you. Swap `claude` for your tool.
3. **Install.**
   ```bash
   sh scripts/py.sh server/install.py --host claude --auth gemini-enterprise
   ```
   For an AI Studio key, run `export GEMINI_API_KEY="your-key"` first and use `--auth api-key`. For Vertex AI, run `gcloud auth application-default login` and `export GOOGLE_CLOUD_PROJECT="your-project"`, then use `--auth vertex`.
4. **Sign in** (Gemini Enterprise only):
   ```bash
   bash scripts/agy_signin.sh
   ```
   On a desktop your browser opens for Google sign-in. Over SSH you get a link: open it, sign in with your work account, click **Copy to Clipboard**, and paste the code back. Add `--force` to sign in again, or `--project <ID>` to pick the seat project.
5. **Check the setup** (free, no model calls):
   ```bash
   sh scripts/py.sh server/install.py --doctor --human --auth gemini-enterprise
   ```
6. **Restart your tool and confirm it loaded.** Quit and reopen it from a project folder, then:

   | Tool | Check |
   |:--|:--|
   | Claude Code | `/mcp` lists `vertex` as connected, then run `/cc-agy-plugin:doctor` |
   | OpenCode | `opencode mcp list` shows `agy`, then type `/doctor` |
   | Cursor | **Cursor Settings → Tools & MCP** shows `agy` |
   | Codex | Ask: "Run doctor to verify my Gemini setup." |
   | Antigravity | `agy mcp list` shows `agy` |

Version pinning, gateways (LiteLLM, Bifrost), and sign-in fixes are in the [setup guide](guides/setup.md).

---

## Getting started

Open your project and work normally. All five hosts load the plugin's routing skill, so you do not need to learn tool names. These prompts work as written:

```text
Run doctor to verify my Gemini setup.
Delegate adding input validation to api/orders.py with unit tests, review the diff, and apply it.
Ask Gemini to review my current git diff for edge cases and race conditions.
Revert worker job <job_id>.
```

Claude Code and OpenCode also get slash commands:

| Claude Code | OpenCode | What it does |
|:--|:--|:--|
| `/cc-agy-plugin:setup` | n/a | Pick your connection and model preset, then sign in |
| `/cc-agy-plugin:login` | `/login` | Sign in to Gemini Enterprise, or repair a saved sign-in |
| `/cc-agy-plugin:doctor` | `/doctor` | Readiness check at 0 tokens |
| `/cc-agy-plugin:agy <task>` | `/agy <task>` | Ask Gemini a question or hand it a code edit |
| `/cc-agy-plugin:delegate <task>` | `/delegate <task>` | Run a worker, check the result, apply clean diffs |
| `/cc-agy-plugin:jobs` | `/jobs` | Running and recent jobs with token counts and cost |
| `/cc-agy-plugin:cost` | `/cost` | Gemini spend for this workspace, in cents (add `--true-total` to include lead transcripts) |

### Common workflows

| Goal | What to type | What happens |
|:--|:--|:--|
| **Quick question or second opinion** | `/cc-agy-plugin:agy Review my git diff for edge cases.` | Runs one `ask_gemini` turn with no repo copy and no file edits. |
| **Follow-up on the same files** | `/cc-agy-plugin:agy Using server/jobs.py, what happens on timeout?` then ask again with the same file | On Gemini Enterprise (`agy`), reuses the open conversation (15-minute TTL) and sends only the new question. |
| **Inspect an image, PDF, or clip** | `Ask Gemini to inspect docs/mock.png and list layout bugs.` | Sends the file via `ask_gemini` `media` (on `agy` `1.3.4+`, uses the media agent with file reading enabled). |
| **Build a feature or fix a bug** | `/cc-agy-plugin:delegate Add input validation to api/orders.py and run pytest.` | Runs `gemini-4-hydrogen` in a disposable git copy, runs tests, steps up to `gemini-4-neon` on failure under `balanced`, and applies passing diffs. |
| **Review diffs before applying** | Install with `--no-auto-apply`, or ask to "show the diff before applying" | Holds edits in the isolated copy until you inspect `get_diff` and approve `delegate_apply`. |
| **Edit 6+ files from one plan** | `Plan the webhook handlers across these 8 files and run delegate_file_batch.` | Checks the plan locally, writes files in parallel with per-file verification, and returns one combined diff. |
| **Focused one-shot helpers** | Ask for `write_tests_from_cases`, `draft_document`, or `replicate_edit` | Creates one test file, one fact-checked doc, or repeats one hand-made edit across files, then runs checks. |
| **Check spend or undo a job** | `/cc-agy-plugin:cost --true-total` or `Revert worker job <job_id>.` | Compares dispatched Gemini spend against your lead session, or restores pre-apply backups with `delegate_revert`. |

More prompts, and what happens in a project with no tests, are in the [usage guide](guides/usage.md).

---

## How it works

### Delegated edits (`delegate_start` / `/delegate`)

1. You ask for a change the usual way. Your lead agent writes a short brief with plan steps and read-only checks such as `pytest` or `go test`.
2. The plugin copies your tracked and non-ignored files into a standalone git repository. A failed run leaves your working tree untouched.
3. A Gemini worker reads, edits, and runs commands inside that copy.
4. The plugin runs the checks and returns pass and fail counts with a diff.
5. Your lead agent reviews the diff and applies it, or sends follow-up instructions. A receipt records what was applied, and one call undoes it.

### Quick questions (`ask_gemini` / `/agy`)

Questions and read-only reviews skip the repo copy and run in one turn:

- **AI Studio, Vertex AI, or gateway:** calls `google-genai` directly, with no coding-agent prompt or tools.
- **Gemini Enterprise (`agy` CLI):** Enterprise sign-in requires the standalone `agy` CLI instead of the direct SDK, so the plugin runs `agy` locally inside an empty temporary folder (or a private per-conversation folder when resuming with `context_files`), sandboxed read-only where supported.
- **Minimal prompt on `agy` `1.3.4+`:** On a new question, the plugin writes a tiny static custom agent into that folder (never touching `~/.gemini`) and passes `--agent`:
  - Plain text: `.agents/agents/cc-agy-plugin-ask.md` with `tools: []`.
  - Valid media attached: `.agents/agents/cc-agy-plugin-ask-media.md` with `read_file` on `agy` `1.5.31+` (or `view_file` on `1.3.4` to `1.5.30`).
  - Both set `excludeDefaultComponents: true`, `inheritCustomizations: false`, and `inheritMcp: false` so `agy` skips its default coding-agent prompt, default tools, personal rules/skills/plugins, and MCP servers.
- **Resume and fallback:** Follow-up questions with the same `context_files` pass `--conversation` without `--agent` (plain and media asks use separate conversation keys so a toolless chat is not reused for an attachment). On `agy` older than `1.3.4`, or if `agy` rejects the custom agent on turn 0 (cached for 15 minutes per binary and config folder, e.g. under an org policy), the plugin falls back to the default `agy` agent and resumes any saved default-agent conversation. Ephemeral `--settings` permission deny rules stay enabled whenever `agy` supports them (`1.5.8+`).

Gemini Enterprise seats run through the standalone Antigravity CLI (`agy`). AI Studio keys, Vertex AI projects, and gateways run through the Google Antigravity Python SDK (and `google-genai` for `ask_gemini`). The plugin picks the right one for you.

---

## When to delegate

The routing skill follows this table, so you rarely need to think about it.

<!-- SHARED:ROUTING_TABLE:BEGIN -->
| Change | Route |
|---|---|
| 1 to 5 files with a known local fix | Edit directly on the Lead outside strict mode; delegate with `delegate_start` when repo exploration, test debugging, or strict mode is active. |
| 6+ files with a clear per-file plan | Read at most 1 to 2 interface files, write `/tmp/<task>-plan.json`, and call `delegate_file_batch`. |
| Open-ended investigation, unknown files, or failing test suite | Delegate on Turn 1 or Turn 2 with `delegate_start` (or `ask_gemini` for a fast single-shot review without a worker copy). |
| One new doc, tests from named cases, or one edit repeated across files | Call `draft_document`, `write_tests_from_cases`, or `replicate_edit`. |
<!-- SHARED:ROUTING_TABLE:END -->

A `gemini-4-hydrogen` worker turn is capped at `55` tool calls under `balanced` and `100` under `economy`. Change it with `CC_AGY_FLASH_MAX_TOOL_CALLS`.

---

## Connecting and choosing a profile

| How you connect | Billing | Best fit |
|:--|:--|:--|
| Gemini Enterprise (`--auth gemini-enterprise`) | Included in your monthly Enterprise seat | Work accounts with assigned seats |
| AI Studio key (`GEMINI_API_KEY`) | Pay-as-you-go on AI Studio | Individual developers |
| Vertex AI (`GOOGLE_CLOUD_PROJECT`) | Pay-as-you-go on GCP | Cloud teams and CI/CD pipelines |
| AI gateway (`--base-url`) | Managed by your gateway | Enterprises with a central proxy |

| Profile | How models are chosen | Best when |
|:--|:--|:--|
| `balanced` (default) | Starts on `gemini-4-hydrogen` and moves to `gemini-4-neon` if a check fails or a retry is needed | Everyday engineering |
| `economy` | Keeps every call on `gemini-4-hydrogen` | Tight budgets and well-scoped tasks |
| `quality` | Starts on `gemini-4-carbon` | Hard multi-file bugs and tricky logic |

Set the profile with `--profile` or `CC_AGY_COST_PROFILE`, or pick any model directly (for example `gemini-4-hydrogen`, `gemini-4-neon`, or `gemini-4-carbon`). When running through the standalone `agy` CLI, the plugin automatically discovers the models offered to your signed-in seat via `agy models` (cached in `agy_model_catalog.json`) and maps an unavailable default to the closest offered model. Run `agy update` to stay on `1.5.31+` or `1.6.1+` (minimum supported is `1.1.12`; `1.3.4+` enables minimal `ask_gemini` prompts; `1.5.8+` adds ephemeral `--settings` deny rules; `1.6.1+` unifies browser Google sign-in under `oauth-personal` (which `/cc-agy-plugin:login` negotiates automatically from `agy acp` `authMethods`, alongside `/cc-agy-plugin:login --status --live` and `agy login --status`); recent builds, verified on `1.5.31`, skip rewriting an already-valid `agentapi` shim so sandboxed worker shell commands work on macOS Seatbelt without making `bin/` writable, though a concurrent interactive `agy` run launched via a different path string can rewrite that shared shim; Linux `bwrap` uses a disposable `tmpfs` for `bin/` when `bin/` is a real, unaliased directory). A few flags keep you in charge:

- `--no-auto-apply` holds every diff until you approve it.
- `--max-daily-cents 500` sets a UTC daily spend cap.
- `--allowed-projects` and `--blocked-projects` decide which GCP projects may be billed.
- `--strict` blocks direct edits in Claude Code so every changed line traces to a signed worker receipt.

Every flag and environment variable is in the [configuration guide](guides/configuration.md).

---

## Benchmarks

We evaluate changes on a 26-task cross-language suite (10 Python, 10 Go, 6 TypeScript). The previous benchmark table (measured on earlier pre-Gemini-4 models) has been retired while fresh runs on the current `gemini-4-hydrogen`, `gemini-4-neon`, and `gemini-4-carbon` lineup are collected. See [guides/benchmarks.md](guides/benchmarks.md) for the suite breakdown.

Prefer video? Watch the [4m 30s walkthrough](assets/walkthrough.mp4).

---

## Documentation

| Guide | What it covers |
|:--|:--|
| [Setup](guides/setup.md) | One-command install, manual flags for each host, sign-in fixes, verifying the install |
| [Usage](guides/usage.md) | Example prompts, slash commands, projects without tests |
| [Configuration](guides/configuration.md) | Connection modes, profiles, spend and project controls, Gemini Enterprise options, every flag and env var |
| [Benchmarks](guides/benchmarks.md) | All 8 setups, the Antigravity before and after, pricing and routing notes |
| [FAQ](guides/faq.md) | Sandboxing, undo, spend caps, quota errors, where receipts live |
| [Technical reference](guides/reference.md) | Architecture, rate card, the 18 MCP tools, batch file writing, guard hooks, repository layout, running tests |

---

## Status

| Item | Detail |
|:--|:--|
| **Version** | 0.4.4, Apache 2.0 |
| **Quality** | Automated unit, integration, portability, and guardrail suite (`pytest tests/ -q`; `scripts/validate.sh` checks manifests and synced docs) |
| **Known gap** | If another process force-kills the plugin server (`SIGKILL`), unapplied worker edits in temporary copies are not auto-applied |

## License

Licensed under the Apache License 2.0. See [LICENSE](LICENSE).

## Acknowledgments

Special thanks to Vamsi Ramakrishnan ([github.com/vamsiramakrishnan/straitjacket](https://github.com/vamsiramakrishnan/straitjacket)) for building Straitjacket, whose bounded command execution and addressable evidence retrieval architecture inspired and powers our worker containment pipeline.

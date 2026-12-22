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

**Your coding agent plans and reviews. Gemini workers do the typing.** cc-agy-plugin adds Gemini workers to Claude Code, Cursor, OpenCode, Codex, and Antigravity. Your agent hands over a short brief, a worker edits a separate copy of your repo, and the plugin runs your tests before anything is applied.

- **Your files stay safe.** Workers edit a disposable copy, and any applied job can be undone on its own.
- **You see the cost.** Every job writes a signed receipt with token counts and cents. You can set a daily cap.
- **It uses the access you have.** Connect a Gemini Enterprise seat, an AI Studio key, a Vertex AI project, or a LiteLLM or Bifrost gateway.

**New here?** [Install](#install), then follow [Your first task](guides/first-task.md) on a throwaway project.

---

## Install

You need:

- `git`
- Python 3.10 or newer. On a Mac the system `python3` may be too old; `brew install python@3.13` fixes that.
- One of the five tools above, already installed
- One way to reach Gemini:

| You have | Pick | You pay |
|:--|:--|:--|
| A work account with a Gemini Enterprise license | `gemini-enterprise` | Nothing extra; it uses your seat |
| A personal account | `api-key` ([get a key](https://aistudio.google.com/apikey)) | Per token, on AI Studio |
| A Google Cloud project | `vertex` | Per token, on Google Cloud |
| A LiteLLM or Bifrost gateway | `gateway` | Whatever your gateway bills |

Run this in a terminal, or paste it into Claude Code:

```bash
curl -fsSL https://raw.githubusercontent.com/manishkjs/cc-agy-plugin/main/scripts/quickstart.sh | bash
```

It asks which tool you use and how you connect, signs you in if you picked Gemini Enterprise, and finishes with a free `doctor` check. Then:

1. Restart your tool. In Claude Code, `/reload-plugins` also works.
2. Open a project folder and run `/cc-agy-plugin:doctor`, or ask "Run doctor to verify my Gemini setup."
3. Try [your first task](guides/first-task.md).

To read the script first, skip the questions, install from a clone, or pin a version, see the [setup guide](guides/setup.md). To remove the plugin, see [Uninstall](guides/setup.md#4-uninstall).

---

## Use it

Work the way you do today. These prompts work as written:

```text
Ask Gemini to review my current git diff for edge cases and race conditions.
Delegate adding input validation to api/orders.py with unit tests, review the diff, and apply it.
Revert worker job <job_id>.
```

Claude Code and OpenCode also get slash commands:

| Claude Code | OpenCode | What it does |
|:--|:--|:--|
| `/cc-agy-plugin:agy <task>` | `/agy <task>` | Ask Gemini a question or hand it a code edit |
| `/cc-agy-plugin:delegate <task>` | `/delegate <task>` | Run a worker, check the result, apply it if it passes |
| `/cc-agy-plugin:jobs` | `/jobs` | List running and recent jobs |
| `/cc-agy-plugin:cost` | `/cost` | Show Gemini spend for this workspace |
| `/cc-agy-plugin:doctor` | `/doctor` | Check the setup, with no model calls |
| `/cc-agy-plugin:login` | `/login` | Sign in to Gemini Enterprise, or repair a sign-in |
| `/cc-agy-plugin:setup` | n/a | Change how you connect or which preset you use |

The [usage guide](guides/usage.md) has more workflows, including images and PDFs, large multi-file changes, and projects without tests.

### Common problems

Run `/cc-agy-plugin:doctor` first. It prints the fix for most of these.

| What you see | What to do |
|:--|:--|
| `personal/consumer Google account (tier=free-tier)` | Run `/cc-agy-plugin:login --force` and pick your work account and its Gemini Enterprise plan. If it comes back, ask your admin whether a license is assigned to you. |
| `Unsupported auth method: "oauth-business"` or `EINVAL: invalid argument, kqueue` | Both came from older plugin versions. Run the install command again to update. |
| `/mcp` shows no servers, but the plugin is installed | Your company's Claude Code policy may block local MCP servers. `doctor` says so and prints the entry your admin needs to allow. |
| `Claude Code: failed` during install | The line under it shows which `claude` command failed and why. |
| Python is missing or too old | Install Python 3.10 or newer, then run the install command again. |

Still stuck? [Open an issue](https://github.com/manishkjs/cc-agy-plugin/issues/new) with the `doctor` output. The repo is public, so remove emails, project IDs, tokens, and keys first.

---

## How it works

### Delegated edits (`delegate_start` / `/delegate`)

1. You ask for a change the usual way. Your lead agent writes a short brief with plan steps and read-only checks such as `pytest` or `go test`.
2. The plugin copies your tracked and non-ignored files into a standalone git repository. A failed run leaves your working tree untouched.
3. A Gemini worker reads, edits, and runs commands inside that copy.
4. The plugin runs the checks and returns pass and fail counts with a diff.
5. Your lead agent reviews the diff and applies it, or sends follow-up instructions. A receipt records what was applied, and one call undoes it.

### Quick questions (`ask_gemini` / `/agy`)

Questions and read-only reviews skip the repo copy and finish in one turn. On an API key, Vertex AI, or a gateway, the plugin calls the Gemini API directly. On a Gemini Enterprise seat it goes through the Antigravity CLI (`agy`), which that sign-in requires. The [technical reference](guides/reference.md#how-ask_gemini-runs-on-a-gemini-enterprise-seat) has the details.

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

## Choosing a profile

| Profile | How models are chosen | Best when |
|:--|:--|:--|
| `balanced` (default) | Starts on `gemini-4-hydrogen` and moves to `gemini-4-neon` if a check fails or a retry is needed | Everyday engineering |
| `economy` | Keeps every call on `gemini-4-hydrogen` | Tight budgets and well-scoped tasks |
| `quality` | Starts on `gemini-4-carbon` | Hard multi-file bugs and tricky logic |

Set the profile with `--profile` or `CC_AGY_COST_PROFILE`, or name a model directly. On a Gemini Enterprise seat, the plugin only uses models your seat offers. The [configuration guide](guides/configuration.md#antigravity-cli-versions) lists supported `agy` versions.

A few flags keep you in charge:

- `--no-auto-apply` holds every diff until you approve it.
- `--max-daily-cents 500` sets a UTC daily spend cap.
- `--allowed-projects` and `--blocked-projects` decide which GCP projects may be billed.
- `--strict` blocks direct edits in Claude Code so every changed line traces to a signed worker receipt.

Every flag and environment variable is in the [configuration guide](guides/configuration.md).

---

## Benchmarks

We evaluate changes on a 26-task cross-language suite (10 Python, 10 Go, 6 TypeScript). The previous benchmark table (measured on earlier pre-Gemini-4 models) has been retired while fresh runs on the current `gemini-4-hydrogen`, `gemini-4-neon`, and `gemini-4-carbon` lineup are collected. See [guides/benchmarks.md](guides/benchmarks.md) for the suite breakdown.

Prefer video? Watch the [4m 30s walkthrough](https://github.com/manishkjs/cc-agy-plugin/releases/download/v0.4.4/walkthrough.mp4).

---

## Documentation

| Guide | What it covers |
|:--|:--|
| [Your first task](guides/first-task.md) | A short walkthrough on a throwaway project: ask, fix, check cost, undo |
| [Setup](guides/setup.md) | One-command install, manual flags for each host, sign-in fixes, uninstalling |
| [Usage](guides/usage.md) | Common workflows, slash commands, projects without tests |
| [Configuration](guides/configuration.md) | Connection modes, profiles, spend and project controls, Gemini Enterprise options, every flag and env var |
| [Benchmarks](guides/benchmarks.md) | The 26-task evaluation suite and its current status |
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

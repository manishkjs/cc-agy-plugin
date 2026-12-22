# Your first task

Try the plugin on a throwaway project before you use it on real code. You will ask a question, have Gemini fix a failing test, check the cost, and undo the change.

You need the plugin installed ([Setup](setup.md)) and `python3` on your PATH. The slash commands below are for Claude Code. In OpenCode, drop the `cc-agy-plugin:` part (`/doctor`, `/agy`, `/delegate`, `/cost`). In Cursor, Codex, and Antigravity, ask in plain English instead.

## 1. Make a small project with a bug

```bash
DEMO_DIR="$(mktemp -d "$HOME/agy-demo-XXXXXX")" && cd "$DEMO_DIR" && git init && {
cat > prices.py <<'EOF'
def total(prices, discount=0):
    """Return the sum of prices after a percentage discount."""
    return sum(prices) - discount
EOF

cat > test_prices.py <<'EOF'
import unittest

from prices import total


class TotalTest(unittest.TestCase):
    def test_no_discount(self):
        self.assertEqual(total([120, 80]), 200)

    def test_ten_percent_discount(self):
        self.assertEqual(total([120, 80], discount=10), 180)
EOF

git add prices.py test_prices.py && git -c user.name=Demo -c user.email=demo@example.invalid commit -m "Demo with one failing test" && python3 -m unittest
}
```

The last command should fail with `AssertionError: 190 != 180`. The code subtracts 10 instead of taking 10% off.

## 2. Check that the plugin is ready

Start `claude` in the demo folder you just created (`"$DEMO_DIR"`) and run:

```text
/cc-agy-plugin:doctor
```

You want an overall status of `ok`, or `degraded` with only warnings. This makes no model calls, so it costs nothing. If it reports an error, it also prints the fix. See [Common problems](../README.md#common-problems).

## 3. Ask a question

```text
/cc-agy-plugin:agy In prices.py, why does total([120, 80], discount=10) return 190?
```

Gemini answers in one turn. No files change.

## 4. Have Gemini fix it

```text
/cc-agy-plugin:delegate Fix total() in prices.py so discount is a percentage. Only change prices.py. Check it with python3 -m unittest.
```

The worker edits a separate copy of the project. The plugin runs the check there, and your agent applies the change if it passes. The reply includes a `job_id`, the files changed, and the cost.

Naming the test command matters here: this demo has no `pyproject.toml` or test config for the plugin to detect.

See the result for yourself:

```bash
git diff
python3 -m unittest
```

Both tests should pass now.

## 5. See the cost, then undo it

```text
/cc-agy-plugin:cost
Revert worker job <job_id>.
```

After the revert, `git diff` is empty again. A revert only touches the files that job changed, and it refuses if you have edited the same lines since.

## 6. Clean up

```bash
cd ~ && [ -n "$DEMO_DIR" ] && rm -rf -- "$DEMO_DIR"
```

(If you switched terminals, delete the `~/agy-demo-*` folder created in step 1.)

## Next: your own project

- Start with a small task that has a test, and name the files you expect to change.
- To approve every change yourself, reinstall with `--no-auto-apply`.
- To cap spend, reinstall with `--max-daily-cents 500` (500¢, or $5, per UTC day).

More prompts are in the [usage guide](usage.md).

[Back to the README](../README.md)

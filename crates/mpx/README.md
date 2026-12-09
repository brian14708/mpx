# MPX CLI

Use MPX to run a coding agent, inspect its model traffic, and export traces.

## Run an agent

Install the agent and set its API key before launching it.

| Agent | Launch | API key |
| --- | --- | --- |
| Codex | `mpx run codex` | `OPENAI_API_KEY` |
| Claude Code | `mpx run claude` | `ANTHROPIC_API_KEY` |
| Google Antigravity CLI | `mpx run agy` | `GEMINI_API_KEY` |

Pass agent arguments after `--`. To run against a different model, put
`--model SELECTOR/MODEL` before `--` and set the selected provider's API key.
See `mpx run --help` for selectors and provider options. From the repository
root, use `nix run . --` or `cargo run --locked -p mpx --` in place of `mpx`.

Run with your usual agent setup. `mpx run claude` requests Claude Code gateway
hints by default. Set `CLAUDE_CODE_GATEWAY_HINT_HEADERS=0` to opt out. Claude
settings can also set this value.

## Inspect traces

Run `mpx trace serve` and open the printed URL. The default database is
`~/.local/state/mpx/trace.sqlite3`, or `$XDG_STATE_HOME/mpx/trace.sqlite3` if
`XDG_STATE_HOME` is absolute. To use a custom database, pass `--trace-db FILE`
to `mpx run` and `--path FILE` to `mpx trace serve`.

Open **Requests** to inspect an exchange or download its HAR file. Open
**Transcript** from a session or follow **View conversation** from a request.
Reload to see new requests. Traces and exports can contain prompts, replies,
and tool content.

## Export traces

```sh
mpx trace export all > sessions.atif.jsonl
mpx trace export session-a,session-b -o trajectories
mpx trace export all --format parquet -o trace-parquet
```

Find session IDs with `mpx trace list`. Export `all` sessions or a
comma-separated list of IDs. ATIF exports include the selected main branch and
its linked subagent trajectories. Standard output uses JSONL. **Download session ATIF** uses JSON for one document and JSONL for multiple documents. Use `-o` with a new directory for individual ATIF JSON files or a [Parquet archive](../mpx-store/README.md#parquet-archive).
To export from a custom database, pass its path after the session selection.

For exports with embedded media, disable Harbor's local media-file check.

## Pricing

The viewer estimates token costs in USD using provider list rates. Run
`mpx pricing refresh` to force-download and validate the rate catalog. The command
logs the download start and prints the refreshed catalog path. Running agents check
the catalog at startup and refresh it weekly for the lifetime of the process.

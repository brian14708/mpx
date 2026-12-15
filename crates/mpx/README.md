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

By default, `mpx run` captures the child agent's OTLP logs and traces alongside
model traffic. Pass `--no-otel` to leave the agent's telemetry exporters
untouched.

## Inspect traces

Run `mpx trace serve` and open the printed URL. The default database is
`~/.local/state/mpx/trace.sqlite3`, or `$XDG_STATE_HOME/mpx/trace.sqlite3` if
`XDG_STATE_HOME` is absolute. To use a custom database, pass `--trace-db FILE`
to `mpx run` and `--path FILE` to `mpx trace serve`.

This version requires a fresh database. If the default file uses the previous
schema, keep it for use with the previous MPX version and pass a new path with
`--trace-db`. Traces and exports can contain prompts, replies, and tool content.

Search **Sessions** by ID, switch **Branches**, follow delegated subagents,
inspect **Calls**, and download exports from the **Export** menu.

## Export traces

```sh
mpx trace export session-a > session-a.atif.jsonl
mpx trace export session-a -o session-a.atif.tar.zst
mpx trace export session-a --format v2-events > session-a.atif-e.jsonl
mpx trace export session-a --format v1 > session-a.v1.jsonl
```

Find a session ID with `mpx trace list`. Export as ATIF v2 trajectories JSONL
(default), a `.tar.zst` archive (`-o`), ATIF v2 events (`--format v2-events`),
or ATIF v1.8 JSONL (`--format v1`). Pass a database path after the session ID
to export from a custom file.

Matched events appear in `extra["mpx.events"]` on ATIF v1.8 steps and
tool calls, and in `extensions["mpx.events"]` on ATIF v2 steps and actions.
Each entry includes an RFC 3339 UTC `timestamp` and any source-defined attributes.
When known, `duration_ms` gives elapsed milliseconds, including fractional milliseconds.
The optional `kind` is `instant` for a point in time or `interval` for a span of time.
Each entry retains its `id` and `sequence`. The export includes `source` and `trace`
when present and omits `trace.flags` when it is zero.

## Pricing

The viewer estimates token costs in USD using provider list rates. Run
`mpx pricing refresh` to refresh the rate catalog on demand.

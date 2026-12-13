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

For translated requests, MPX looks up model metadata for the standard provider
endpoints and OpenRouter. Other upstreams use protocol defaults.

Run with your usual agent setup. `mpx run claude` requests Claude Code gateway
hints by default. Set `CLAUDE_CODE_GATEWAY_HINT_HEADERS=0` to opt out. Claude
settings can also set this value.

## Inspect traces

Run `mpx trace serve` and open the printed URL. The default database is
`~/.local/state/mpx/trace.sqlite3`, or `$XDG_STATE_HOME/mpx/trace.sqlite3` if
`XDG_STATE_HOME` is absolute. To use a custom database, pass `--trace-db FILE`
to `mpx run` and `--path FILE` to `mpx trace serve`.

Search **Sessions** by ID and select a session to explore its steps.
In **Branches**, choose a conversation by its prompt or search
long lists by name, preview, or ID. Follow a child from its starting step
and use the parent link to return. Select a step or action to inspect its source, or use **Calls**
to browse model calls in sequence. **Tool request** and **Tool result** can
point to different calls. **Raw** shows the selected item as JSON.
Expand **Messages** inside a **Model call** to review its input history.
Use **Chart** to explore the filtered trace and **Export** for session downloads.
Sessions without normalized calls list available boundary requests. Reload the
page to see newly captured requests.
Traces and exports can contain prompts, replies,
and tool content.

## Export traces

```sh
mpx trace export session-a > session-a.atif.jsonl
mpx trace export session-a -o session-a.atif.tar.zst
mpx trace export session-a --format v2-events > session-a.atif-e.jsonl
mpx trace export session-a --format v1 > session-a.v1.jsonl
```

Find a session ID with `mpx trace list`. Export one session as ATIF v2
trajectories JSONL on standard output (default), use `-o` to write a new
`.tar.zst` archive, pass `--format v2-events` for ATIF v2 events
(`.atif-e.jsonl`), or pass `--format v1` for ATIF v1.8 JSONL. To export from
a custom database, pass its path after the session ID.

For exports with embedded media, disable Harbor's local media-file check.

## Pricing

The viewer estimates token costs in USD using provider list rates. Run
`mpx pricing refresh` to force-download and validate the rate catalog. The command
logs the download start and prints the refreshed catalog path. Running agents check
the catalog at startup and refresh it weekly for the lifetime of the process.

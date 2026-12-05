# MPX CLI

## Record and view traces

MPX launches Codex, Claude Code, or Google Antigravity CLI through a local gateway
and records API traffic to SQLite. With your agent installed, set `OPENAI_API_KEY`
for `mpx run codex`, `ANTHROPIC_API_KEY` for `mpx run claude`, or `GEMINI_API_KEY`
for `mpx run agy`. MPX selects Antigravity's Gemini API provider for the launched
session. Pass agent options after `--`, for example `mpx run agy -- --print "Hello"`.

MPX can route Antigravity to another model using `--model`. For Gemini 3 clients
that send `thinkingBudget`, MPX converts it to an approximate reasoning effort
when translating:

```sh
mpx run agy --model gemini-content/gemini-4-argon
```

In another terminal, run `mpx trace serve` and open the printed URL. The default
database is `~/.local/state/mpx/trace.sqlite3`, or
`$XDG_STATE_HOME/mpx/trace.sqlite3` when `XDG_STATE_HOME` is set. To use a
specific database, pass `--trace-db FILE` to `mpx run` and `--path FILE` to
`mpx trace serve`. Choose a new file if MPX reports a schema version mismatch.
The viewer binds to `127.0.0.1` by default. Use `--port` to choose a fixed port.
To listen on all IPv6 interfaces, pass `--host ::` and open
`http://[<server-ipv6>]:<port>/`.

The Requests page lists requests by start time. Reload it to see new requests.
Its Model / Protocol column describes the final upstream attempt. The Sessions page
groups requests by client session ID, including `labels.session_id` in Gemini
requests. For native Gemini passthrough, MPX reads the label only when the raw
exchange is retained with a complete upload. Each launch uses a proxy base URL
of the form `http://127.0.0.1:<port>/<session>/`. When no client session ID is
available, MPX groups requests by the ID in that URL. Request details show each
HTTP exchange and link to the session and transcript when available.
**Download HAR** exports one exchange with its headers, bodies, and MPX metadata.
MPX redacts credential values and omits query strings and user information from
captured URLs.
The Requests page flags translation warnings that may affect behavior. Request
details also show a collapsed **Translation notes** section for informational
changes, such as loss of provider-specific usage breakdowns. Older diagnostics
without a recorded severity are shown as warnings.
Timestamps use the browser's local timezone.

## Export traces

```sh
mpx trace export all > sessions.jsonl
mpx trace export all --format parquet -o trace-parquet
mpx trace export first-session,second-session > selected-sessions.jsonl
```

Use `all` or a comma-separated list of session IDs with any format. ATIF is
the default and writes JSONL to stdout, with one document per top-level branch.
Resolved subagent branches are embedded in their parent trajectory. In the
conversation transcript, **Download session ATIF** exports the same JSONL for
that session. Captured images and audio use base64 `data:` URIs in `source.path`.
Remote media keeps its original URL. Omitted media is counted by content type and
reason in `extra.mpx.omitted_media`. Harbor's local media-file check treats `data:`
URIs as paths, so validate these exports with the media-file check disabled.

Use `--format parquet` to write a [directory of tables](../mpx-store/README.md#parquet-archive).

## Build the trace viewer

Run from the repository root.

```sh
cargo run --locked --package mpx -- trace serve
```

## Estimated token costs

MPX shows estimated costs in USD and displays the rates used for each estimate.
Request totals include retries and continuations, and HTTP 4xx attempts count
as zero. Session totals cover all recorded requests in the session. **Partial**
means the estimate covers only part of the usage. **Unavailable** means MPX
could not calculate an estimate from the reported usage and available rates.

Estimates use model makers' list rates from models.dev and documented tariffs
for supported context lengths, service tiers, and cache lifetimes. Ambiguous
model names or tariffs can leave an estimate unavailable. Estimates exclude
relay markups, separately billed tools, and subscription allowances.

Run `mpx pricing refresh` to update rates on demand.

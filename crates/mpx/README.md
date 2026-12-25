# MPX CLI

Run a coding agent through a local gateway, browse recorded prompts and
tool calls, and export a session for analysis.

## Record a session

Install your agent and set its API key. From the repository root, you can
replace `mpx` with `cargo run --locked -p mpx --` or `nix run . --`.

| Agent | Command | API key |
| --- | --- | --- |
| Codex | `mpx run codex` | `OPENAI_API_KEY` |
| Claude Code | `mpx run claude` | `ANTHROPIC_API_KEY` |
| Google Antigravity CLI | `mpx run agy` | `GEMINI_API_KEY` |

To route requests to another model, use `--model SELECTOR/MODEL`.
Pass agent arguments after `--`. See `mpx run --help` for options.

In model mode, Responses and Gemini Interactions can continue a previous
response on the same protocol, gateway, account and client session. The
gateway remembers the last 4,096 completed IDs in memory. IDs or session
labels over 4,096 bytes are ineligible. A new gateway cannot authorize a
previous run's IDs. Unknown, expired or mismatched IDs fail before dispatch.

For custom endpoints, MPX looks up the model in the OpenRouter listings
in its local models.dev catalog. With `--model`, a unique match supplies
reasoning efforts, sampling support, and the output token limit. Missing
or ambiguous matches use protocol defaults. Requests still go to the
configured endpoint with the model ID you supplied.

Price estimates use the serving provider's catalog listing. For custom
endpoints, MPX uses a unique OpenRouter listing when available. Actual
charges can differ.

MPX prefers exact model IDs. It also recognizes prefixes and suffixes
separated from the model ID by punctuation. The longest matching ID must
identify a single listing and respect any explicit vendor namespace.

## Inspect a session

Run `mpx trace serve` and open the printed URL. Search with `/`, move between
steps with `j` and `k`, or click a chart bar to inspect a call. Press `Esc`
to close the inspector.

Trajectory navigation skips interrupted attempts. Find them in **Calls** or
the request log. The viewer uses the locally cached catalog at startup to
estimate previously unavailable costs without changing saved prices or
exports. A **Partial** total includes only the usage MPX could price.

If you have an older trace database, choose a fresh file for recording and
viewing. MPX leaves the old file in place.

```sh
mpx run --trace-db fresh.sqlite3 codex
mpx trace serve --path fresh.sqlite3
```

## Export a session

Use `mpx trace list` to find the session ID. For a custom database, pass
its path after the session ID when exporting.

The default export uses the [final ATIF v2.0 specification][atif-v2], released
on December 18, 2026.

[atif-v2]: https://github.com/harbor-framework/atif/blob/66dfa36c57b2797b57950b589353c360404ecec0/spec/v2.0/SPEC.md

```sh
mpx trace export SESSION_ID > session.atif.jsonl
```

To include media and event rows in a compressed archive, use a new output path.

```sh
mpx trace export SESSION_ID --output session.atif.tar.zst
```

Exports include interrupted final attempts and any partial reply. The archive
writer resolves local uploads for the trace owner, verifies the digest and
size, and fails if a referenced archive entry is missing. Provider file IDs
are represented by external `mpx-file:` URIs.

Event exports use an MPX correlation ID when a provider response ID is
missing, repeated, or starts with the reserved `mpx-turn:` prefix. Step
metrics retain the original provider ID when available. The event timestamp
uses the last available time, with the Unix epoch as the fallback when
the trace has no timestamp. See
`mpx trace export --help` for available formats.

To export the captured gateway and upstream HTTP exchanges as WARC 1.1, use
`--format warc`. The same downloads are available from **Export** in the trace
viewer as `.warc` and `.warc.gz`. Partial bodies are included with
`WARC-Truncated`.

```sh
mpx trace export SESSION_ID --format warc --output session.warc
mpx trace export SESSION_ID --format warc --output session.warc.gz
```

An output path ending in `.gz` writes each WARC record as an independently
compressed gzip member, as recommended by WARC 1.1. WARC written to stdout is
uncompressed.

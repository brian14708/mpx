# MPX

MPX lets you run a coding agent through a local gateway, inspect its model
calls, and export a session for analysis. You can keep the agent’s usual
provider or route requests to another model.

## Run an agent

The [CLI guide](crates/mpx/README.md) covers Codex, Claude Code, and Google
Antigravity CLI. It explains how to record a session, open the trace viewer,
and export a conversation in ATIF or WARC format, including `.warc.gz`.

## Build with MPX

A model request can arrive as OpenAI JSON and leave as Anthropic JSON.
MPX decodes it once into a `ModelRequest`. Middleware can inspect the
conversation and select a destination before MPX encodes it again.

```text
Chat Completions JSON  →  ModelRequest  →  Messages JSON
Chat Completions JSON  ←  ModelResponse ←  Messages JSON
```

`mpx-model` defines the shared Rust types. Its `Protocol` enum identifies
the API family. In `mpx-codec`, a `Transcoder` uses the client and upstream
protocols to select the two codecs for an exchange. `mpx-tower` handles HTTP,
retries, and continuation.

The `mpx` CLI uses all eight libraries. The table shows direct dependencies
between libraries, excluding test dependencies.

| Crate | Use it to | Direct MPX dependencies |
| --- | --- | --- |
| [mpx-model](crates/mpx-model/README.md) | Build requests, inspect replies, and collect streams | None |
| [mpx-codec](crates/mpx-codec/README.md) | Translate provider JSON, errors, and streaming events | `mpx-model` |
| [mpx-tower](crates/mpx-tower) | Build a model gateway with Tower middleware | `mpx-model`, `mpx-codec`, `mpx-redact`. The `store` feature adds `mpx-graph` and `mpx-store` |
| [mpx-graph](crates/mpx-graph/README.md) | Reconstruct conversations, branches, and tool activity | `mpx-model` |
| [mpx-store](crates/mpx-store/README.md) | Record and query traffic and conversations | `mpx-model`, `mpx-graph` |
| [mpx-atif](crates/mpx-atif) | Exchange agent trajectories in ATIF format | `mpx-model`, `mpx-graph` |
| [mpx-catalog](crates/mpx-catalog) | Look up model capabilities and pricing | `mpx-model` |
| [mpx-redact](crates/mpx-redact) | Mask sensitive text and restore it in replies | None |

The library crates support Rust 1.95 or newer. The `mpx` binary requires Rust
1.99 or newer.

Run `cargo doc --workspace --all-features --no-deps --open` from the repository
root for API documentation and examples.

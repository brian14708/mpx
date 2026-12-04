# MPX persistent store

`mpx-store` persists gateway request logs, upstream attempts, and optional
transcripts in the normalized `mpx-protocol` format.

## Gateway capture

Enable `mpx-tower/store` and attach `StoreCapture` to the ingress layer.

```rust
use std::sync::Arc;

use mpx_protocol::Translator;
use mpx_store::{Recorder, RecorderConfig, Sqlite};
use mpx_tower::{IngressLayer, StoreCapture};

fn setup_capture() -> mpx_store::Result<(Sqlite, Recorder, IngressLayer)> {
    let db = Sqlite::open("requests.sqlite3")?;
    let recorder = Recorder::new(Arc::new(db.clone()), RecorderConfig::default())?;
    let ingress = IngressLayer::new(Translator::default())
        .with_store_capture(StoreCapture::new(recorder.clone()));
    Ok((db, recorder, ingress))
}
```

Before calling ingress, attach a `CaptureScope` request extension with the
authenticated owner. An explicit `CaptureScope::conversation` takes precedence.
Otherwise, MPX uses the session ID decoded from the request to group requests
by owner and session ID. Use `ConversationKey::from_session` to look up
the resulting conversation. The client-facing generation is captured as a
normalized call when a conversation is present. Use
`StoreCapture::with_projection` to edit or omit that call.

Capture records HTTP request and response bodies for the client exchange and
each upstream attempt, including retries. Partial bodies carry
`complete: false`. Capture preserves repeated headers and Content-Type values,
including multipart boundaries. It redacts credential values and values marked
sensitive. Captured bodies can include prompts, tool inputs, and text restored
by redaction middleware.

`request` and `bundles` return captured bodies in `raw`. `raw_omission` records
when a capture limit was reached. JSON Lines encodes body bytes as base64.

Live capture queues writes on a best-effort basis. `Recorder::stats()` reports
dropped and failed bundles. After the gateway drains active requests, call
`recorder.shutdown().await` to flush queued writes. `StoreBackend::ingest`
waits for the backend to commit.

## Queries and interchange

| API | Result |
| --- | --- |
| `requests`, `request` | List request metadata or fetch one log with its upstream attempts and captured bodies. |
| `request_summaries`, `usage_summary` | Page through typed request columns or aggregate outcomes and token counts across the owner's filtered requests. |
| `call`, `branch`, `conversation` | Recover one exact normalized call, a continuation branch, or the full compact snapshot. |
| `bundles`, `write_bundle`, `import_jsonl` | Export and import request logs, attempts, and optional transcripts together as JSON Lines. |
| `Conversation::atif`, `restore_atif` | Export a branch for Harbor or include a reversible snapshot in the ATIF manifest. Restore into an authorized destination scope. |

`import_jsonl` takes an `AsyncBufRead` and `restore_atif` takes an `AsyncRead`.
Both require Tokio.

## Parquet archive

`parquet::ArchiveWriter` writes five tables. Requests and
attempts join by `(owner, request_id)` and carry typed usage, latency,
estimator-defined cost units, and optional HTTP bodies. Sessions, calls, and
messages join by `(owner, session_id)`. A call's `input_tip_id` and each
message's `parent_message_id` link its submitted history.
For SQLite exports, `normalized_request` preserves the JSON stored at capture
time, including fields written by earlier versions.

## Streaming latency

Streaming requests and attempts record `time_to_first_token_ns` (TTFT) at
the first observed non-empty text, reasoning, refusal, or tool argument
fragment. Completed streams with at least two reported output tokens also
record `time_per_output_token_ns` (TPOT), the elapsed time after the first
token divided by the remaining output tokens.

## Storage and maintenance

The default `sqlite` feature provides `mpx_store::Sqlite`. Gateway processes on
the same host can share a database on a local filesystem.

For a custom `StoreBackend`, disable default features. The `conformance` feature
provides checks for an empty backend.

Use a fresh database after a schema version change.

`prune` removes older bundles. `delete_conversation` removes the conversation
and its request logs. `storage_stats` reports database and WAL sizes, reusable
space, and pending cleanup. Use `checkpoint()` to finish pending cleanup.

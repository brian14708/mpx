# MPX persistent store

`mpx-store` persists gateway request logs, upstream attempts, and optional
transcripts in the normalized `mpx-protocol` format. Transcript storage shares
message prefixes across calls in a conversation.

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

The gateway request captures the client HTTP request and response bodies. Each
upstream dispatch, including retries, captures its own HTTP request and response
bodies. Capture observes data frames as they are read or written. Interrupted
bodies can contain an observed prefix and carry `complete: false`. The event's
`http.request_headers` and `http.response_headers` fields preserve repeated
headers observed at the capture boundary. Credential values and values marked
sensitive are redacted. The `http.request_content_types` and
`http.response_content_types` fields preserve Content-Type values, including
multipart boundaries. A multipart body on a
passthrough route is stored intact, including its part headers and binary data.
Custom log attributes are JSON values. The bodies can include prompts,
tool inputs, and text restored by redaction middleware.

SQLite stores captured bodies in a raw exchange table that metadata queries
skip. A one-byte header records whether a body is uncompressed, Zstd compressed,
or Zstd compressed with the gateway request as its prefix. Identical consecutive
request bodies share the preceding exchange's bytes within a bundle. Each
exchange keeps its own completion flag. `request` and `bundles` return the
original bytes in `raw`, and `raw_omission` records when a capture limit was hit.
JSON Lines encodes the bytes as base64.
Normalized conversation calls and raw exchanges have separate in-flight
budgets.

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

## Parquet archive

`parquet::ArchiveWriter` writes five Zstd-compressed tables. Requests and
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
record `time_per_output_token_ns` (TPOT). TPOT is
`(duration_ns - TTFT) / (output_tokens - 1)`, rounded down to nanoseconds.

## Storage and maintenance

The default `sqlite` feature provides `mpx_store::Sqlite`. Every gateway process
on the same host can open the same file on a local filesystem and use it with
`Recorder`. SQLite runs in WAL mode with durable commits and a five-second busy
timeout. Readers use committed snapshots and write transactions take turns
across processes.

For a custom `StoreBackend`, disable default features. The `conformance` feature
provides checks for an empty backend.

SQLite's `user_version` and each Parquet file's `schema_version` store the
same `YYYYMMDD` date. Use a fresh database after a schema version change.
SQLite stores metadata as JSONB and compresses bodies and transcripts with
Zstd. Use JSON Lines to transfer bundles or reversible ATIF to transfer
conversation snapshots between stores.

`prune` removes older bundles and processes up to 1,024 node cleanup candidates
per transaction. Surviving calls keep their message nodes. `delete_conversation`
removes the entire scope. `storage_stats` reports
database and WAL sizes, bytes in reusable database pages, and pending node
cleanup. `checkpoint()` drains node cleanup and checkpoints the database. The
file may retain its size after deletes.

# MPX Store

Use `mpx-store` to record gateway traffic from Rust and read or export saved
traces. For command-line usage, see the [MPX CLI guide](../mpx/README.md).

`mpx-protocol` defines MPX, the canonical model request and response format.
`mpx-graph` resolves captured thread histories. `mpx-store` handles persistence
and archive I/O. The MPX CLI projects histories to ATIF.

## Record traffic

Enable `mpx-tower/store` and attach `StoreCapture` to the ingress layer.

```rust
use mpx_protocol::Translator;
use mpx_store::{Recorder, RecorderConfig, Sqlite};
use mpx_tower::{IngressLayer, StoreCapture};

async fn setup_capture() -> mpx_store::Result<(Sqlite, Recorder, IngressLayer)> {
    let db = Sqlite::open("requests.sqlite3").await?;
    let recorder = Recorder::new(db.clone(), RecorderConfig::default())?;
    let ingress = IngressLayer::new(Translator::default())
        .with_store_capture(StoreCapture::new(recorder.clone()));
    Ok((db, recorder, ingress))
}
```

Attach a `CaptureScope` request extension with the authenticated owner. Supply
a conversation key to record to an existing conversation. Use
`ConversationKey::from_session` to look up a captured session.

Check `Recorder::stats()` for dropped or failed recordings. After active
requests finish, call `recorder.shutdown().await` to save queued traces.

## Read and export traces

| Task | API |
| --- | --- |
| Browse requests or inspect one request with its attempts and captured bodies | `requests`, `request` |
| Page through requests or summarize usage | `Sqlite::request_summaries`, `Sqlite::usage_summary` |
| Read submitted calls or a complete conversation | `call`, `conversation` |
| Read request bundles with upstream attempts and decoded model calls | `bundles` |
| Read resolved thread histories and messages | `mpx_graph::MessageGraph` |

The conversation returned by the store contains a `key` and a `transcript`.
Use `transcript.thread(call_id)` to read a history through a selected call or
`transcript.tips()` to list the terminal histories. Use `mpx trace export` for
ATIF output.

## Parquet archive

Enable the `parquet` feature and use `Sqlite::export_parquet` to export traces. Query `requests.parquet` and
`attempts.parquet` for request and retry data. Use `sessions.parquet`,
`calls.parquet`, and `messages.parquet` for conversation data. The
`call_kind` column identifies the purpose of each call. Call rows preserve
agent and thread evidence.

## Storage

Use `Sqlite::prune` to remove old traces and `Sqlite::compact` to reclaim disk
space. The current SQLite and Parquet revision is `2026120702`. Use a fresh
database if MPX reports an incompatible schema.

To use a custom `StoreBackend`, disable default features and enable
`conformance` when testing the backend.

When the SQLite feature is enabled, Cargo creates a schema database in its
build output directory. SQLx uses it to check fixed queries during compilation.

### Migrating from `async-trait`

- Remove `#[async_trait]` from `impl StoreBackend` blocks. Implement the methods
  with ordinary `async fn`; their futures must be `Send`.
- Replace `dyn StoreBackend` with a concrete backend or a `StoreBackend` bound.
  The trait no longer supports trait objects.
- Pass the backend directly to `Recorder::new`, for example
  `Recorder::new(db.clone(), RecorderConfig::default())`. The recorder owns the
  backend on its worker thread. `conformance::check` still borrows the backend:
  `conformance::check(&db).await`.

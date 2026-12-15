# MPX Store

Use `mpx-store` to record gateway traffic from Rust and read or export saved
traces. For command-line usage, see the [MPX CLI guide](../mpx/README.md).

## Record traffic

Enable `mpx-tower/store` and attach `StoreCapture` to the ingress layer.

```rust
use mpx_protocol::Transcoder;
use mpx_store::{Recorder, RecorderConfig, Sqlite};
use mpx_tower::{IngressLayer, StoreCapture};

async fn setup_capture() -> mpx_store::Result<(Sqlite, Recorder, IngressLayer)> {
    let db = Sqlite::open("requests.sqlite3").await?;
    let recorder = Recorder::new(db.clone(), RecorderConfig::default())?;
    let ingress = IngressLayer::new(Transcoder::default())
        .with_store_capture(StoreCapture::new(recorder.clone()));
    Ok((db, recorder, ingress))
}
```

Attach a `CaptureScope` request extension with the authenticated owner. Supply
a conversation key to record to an existing conversation, or look up a session
with `ConversationKey::from_session`.

Check `Recorder::stats()` for dropped or failed recordings, and call
`recorder.shutdown().await` to flush queued traces before exit.

## Read and manage traces

| Task | API |
| --- | --- |
| Browse requests or inspect one request with attempts and bodies | `requests`, `request` |
| Page through request summaries or aggregate usage | `Sqlite::request_summaries`, `Sqlite::usage_summary` |
| Read submitted calls or a complete conversation | `call`, `conversation` |
| Read request bundles with upstream attempts and decoded calls | `bundles` |
| Read resolved thread histories and messages | `mpx_graph::MessageGraph` |
| Store or release pinned binary uploads | `put_blob`, `get_blob`, `has_blob`, `release_blob` |
| Append or read runtime telemetry and annotations | `append_events`, `events`, `put_annotation`, `annotations` |
| Back up, verify, prune, or compact a SQLite store | `backup_to`, `verify`, `prune`, `delete_conversation`, `checkpoint`, `compact` |

Use `Sqlite::open_read_only` for live databases and `Sqlite::open_immutable`
for static standalone snapshots. To implement a custom `StoreBackend`, disable
default features and enable `conformance` to run the backend test suite.

# MPX Graph

`MessageGraph` reconstructs call histories, messages, and delegation from a captured session.

## Read a session

```rust
use mpx_graph::{CallRecord, MessageGraph, Result, snapshot::Snapshot};

fn main_message_count(calls: impl IntoIterator<Item = CallRecord>) -> Result<Option<usize>> {
    let snapshot = Snapshot::from_calls("session", calls)?;
    let graph = MessageGraph::from_snapshot(snapshot);
    Ok(graph.main()?.map(|thread| thread.messages().len()))
}
```

`graph.main()` opens the identified main thread at its latest tip.
`graph.thread(call_id)` opens a thread at any captured call. `thread.tip()`
returns that call ID, and `thread.id()` returns the known thread ID.

- `thread.calls()` walks the captured history in chronological order.
  `thread.root()` gives its first call, and `thread.messages()` reads the
  resolved message path through the selected call.
- `thread.parent()` returns a `ThreadLink` for a continuation, a compaction, or
  the delegation at the start of a worker's history. `link.parent()` follows
  the link. A delegation includes its launch locations and opens the parent at
  the launch call when known. Use `parent.tips()` for other parent histories.
- `graph.tips()`, `thread.tips()`, and `thread.worker_tips()` list session,
  same-thread, and direct worker tips newest first. With an unknown thread ID,
  `thread.tips()` groups histories by their first call.

## Capture and replay

`classify_call(session, headers, Some(&mut call))` fills the call's metadata
and returns the detected kind. Pass `None` when only the headers are available.
The graph also classifies stored calls automatically. In `ThreadMetadata`,
`labels` stores client-supplied key-value metadata, with `name` used as the
display label. Resolved threads use the labels from their latest request that
supplied a nonempty map. `parent_thread_id` identifies the reported delegating thread.
`user_thread_matches_session` is `Some(true)` for a matching user thread,
`Some(false)` for a user thread with a different ID, or `None` when the client
did not report a user thread. `thread.is_main()` reports the graph's decision.

Use `Snapshot::empty` and `push` for incremental capture. `Snapshot::call(id)`
recovers an exact call, and `submitted(id, from)` reads its original input
messages from the given index. A `Locator` addresses an original call, input
message, or reply using zero-based indices. To store and restore a capture,
use `graph.snapshot()` and `Snapshot::new`.

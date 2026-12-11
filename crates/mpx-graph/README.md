# MPX Graph

`MessageGraph` reconstructs call histories, messages, and delegation from a captured session.

## Read a session

```rust
use mpx_graph::{CallRecord, MessageGraph, Result, snapshot::Snapshot};

fn main_message_count(calls: impl IntoIterator<Item = CallRecord>) -> Result<Option<usize>> {
    let snapshot = Snapshot::from_calls("session", calls)?;
    let graph = MessageGraph::from_snapshot(snapshot);
    Ok(graph.main().map(|thread| thread.messages().len()))
}
```

`graph.main()` opens the identified main thread at its latest tip.
`graph.thread(call_id)` opens a thread at any captured call. `thread.tip()`
returns that call ID, and `thread.id()` returns the known thread ID.

- `thread.calls()` walks the captured history in chronological order.
  `thread.root()` gives its first call, and `thread.messages()` reads the
  resolved message path through the selected call. Each `ThreadCall` also
  exposes `path()`, `record()`, and `submitted(from)`.
- `thread.delegation()` returns a `Delegation` with the parent `Thread` (at
  the launch call when unique) and its captured launch `Locator`s. Use
  `delegation.parent.tips()` for other parent histories.
- `graph.tips()` and `thread.tips()` list session and same-thread tips newest
  first. With an unknown thread ID, `thread.tips()` groups histories by their
  first call.

## Capture and replay

`classify_call(session, headers, Some(&mut call))` fills the call's metadata
and returns the detected kind. Pass `None` when only the headers are available.
The graph also classifies stored calls automatically. In `ThreadMetadata`,
`labels` stores client-supplied key-value metadata, with `name` used as the
display label. Resolved threads use the labels from their latest request that
supplied a nonempty map. `role` records whether the client reported a `User`
thread (and whether its ID matches the session), a `Delegated` worker with its
parent thread ID, or an `Unspecified` thread. `thread.is_main()` reports the
graph's decision.

Use `Snapshot::empty` and `push` for incremental capture. `Snapshot::call(id)`
recovers an exact call, and `submitted(id, from)` reads its original input
messages from the given index. A `Locator` addresses an original call, input
message, or reply using zero-based indices. To store and restore a capture,
use `graph.snapshot()` and `Snapshot::new`.

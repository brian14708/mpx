# MPX Graph

`MessageGraph` reconstructs call histories, messages, delegation, and runtime
telemetry from a captured session.

## Read a session

```rust
use mpx_graph::{CallRecord, MessageGraph, Result};

fn main_message_count(calls: impl IntoIterator<Item = CallRecord>) -> Result<Option<usize>> {
    let graph = MessageGraph::from_calls("session", calls)?;
    Ok(graph.main().map(|thread| thread.messages().len()))
}
```

- `graph.main()` opens the identified main thread at its latest tip.
- `graph.thread(call_id)` opens a thread at any captured call.
- `thread.calls()`, `thread.messages()`, `thread.steps()`, and `thread.turns()`
  read the resolved history.
- `thread.delegation()` returns the parent `Thread` and launch `Locator`s for a
  delegated worker.
- `graph.tips()` and `thread.tips()` list terminal histories newest first.

## Capture and runtime events

Use `MessageGraph::empty`, `push_call`, and `push_event` for incremental capture.
Read all captured events with `graph.events()`. Use `graph.events_for_call(call_id)`
for a model call or `graph.events_for_reply_block(call_id, block_index)` for a tool invocation.

Use `Event::annotation` to attach timing, usage, or another fact to a known call
or tool invocation. `graph.unresolved_events()` lists events that could not be matched.

# MPX Graph

`mpx-graph` reconstructs a conversation from recorded model calls. Use it to
follow a thread, compare branches, and see which tool results informed a reply.

You can inspect the exact messages sent to a model or follow the full history
across retries, interruptions, and context compaction. Optional runtime events
add timing and agent activity to the conversation.

For conversation navigation, `MessageGraph::tips()` skips interrupted calls.
To inspect terminal attempts, including partial responses, use
`tips_with_policy(TipPolicy::IncludeInterrupted)`. Both the graph and a single
thread support this choice.

A continuation resolves only to a unique earlier response in a compatible
protocol and the same `CallLinks::response_scope`. Use a non-secret scope
for the account or provider that issued the ID. `Thread::external_parent()`
returns the full `ResponseKey` for an unresolved continuation so a retry
can be distinguished from a branch in another account.

When comparing snapshots,
check `call_metrics()` separately. Graph equality covers calls, messages and
events, and excludes external measurements.

The crate works in memory with messages from `mpx-model`. It requires
neither a database nor an async runtime.

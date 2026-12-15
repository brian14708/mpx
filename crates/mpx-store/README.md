# MPX Store

`mpx-store` records model traffic and conversations for later inspection.
Use it to find a request, compare attempts, review token usage, or reopen
a conversation with its tool calls and runtime events.

The default features provide compressed local SQLite storage (`sqlite`) and
best-effort background recording (`recorder`). Enable either independently,
or disable both to use the shared records and queries with your own backend.
The optional `conformance` feature checks a backend against the store contract.

## Restore a conversation

`StoreBackend::restore` preserves the compact graph, runtime events and
per-call measurements without creating gateway request logs. Importing the
same snapshot twice is safe. Conflicting measurements on a standalone call
are rejected. If a request log is attached later, observed fields take
precedence and the snapshot still supplies missing measurements.

Restored sessions appear in the directory when they have a non-auxiliary
call. The latest request or restored call start determines their order.
Calls without a start time sort at zero. Request counts and gateway
timestamps include only recorded traffic.

## Retain media

`put_blob` pins an upload for its owner. After a successful ingest or restore,
typed media references in submitted messages, tool results, responses,
partial output and replay messages keep that upload available through
`get_blob`. Release the explicit pin with `release_blob`. Compaction can
reclaim the bytes after the last reference is gone. Both digest-only
references and canonical `blobs/sha256/` paths retain bytes. A checksum
on an external URL does not retain a local upload.

Conversation snapshots carry references. Transfer the bytes separately with
`put_blob` under the destination owner, before or after restore. A database
backup includes the bytes. Internal request payloads alone never grant
access through the upload API.

## Schema version

Use a fresh file when switching from an older SQLite schema. MPX does not
migrate existing trace databases.

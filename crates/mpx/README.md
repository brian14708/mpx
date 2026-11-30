# MPX CLI

Run `mpx trace serve` and open the printed loopback URL to browse saved
requests. Use `--path <PATH>` to view a different SQLite
database, or use `--port` for a fixed port. The viewer binds to `127.0.0.1` by
default. Use `--host ::` to listen on all IPv6 interfaces and connect through
`http://[<server-ipv6>]:<port>/`. The Requests page lists requests by start time. Reload it
to see new requests. The Model / Protocol column shows the destination of the final upstream attempt. Sessions groups
requests by session ID. Request pages show HTTP details for the gateway and
upstream attempts, with links to sessions and normalized transcripts. **Download
HAR** exports one exchange with its observed headers, bodies, and MPX metadata.
Credential header values are redacted. Captured URLs omit query strings and
user information. Binary request bodies use the HAR extension
`request.postData._encoding` with the value `base64`.
Timestamps use the browser's local timezone.

## Export traces

```sh
mpx trace export all -o trace-parquet
mpx trace export first-session,second-session --format atif > sessions.jsonl
```

Either selection accepts `--format atif` for JSONL or `--format parquet` for a
[directory of Parquet tables](../mpx-store/README.md#parquet-archive).

## Build the trace viewer

From the repository root, build and run the viewer with Cargo.

```sh
cargo run --locked --package mpx -- trace serve
```

The build script compiles `styles.css` with Topcoat's standalone Tailwind CLI
and computes content hashes for the stylesheet and scripts. The first build
downloads and verifies the Tailwind CLI. The `mpx` binary embeds the viewer
assets and serves them from the viewer's origin.

This schema requires a fresh SQLite trace database. Set `--trace-db FILE`
on `mpx run` to choose a new path, then set `--path FILE` on
`mpx trace serve` to open it.

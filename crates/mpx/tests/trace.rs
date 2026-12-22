//! Exercise the trace CLI against a database restored without gateway logs.

use std::{
    fs::File,
    io::{self, BufRead, Read},
    path::Path,
};

use mpx_atif::v2;
use mpx_graph::{CallMetrics, CallOutcome, CallRecord, MessageGraph};
use mpx_model::{Block, ImageBlock, MediaSource, Message, ModelRequest, ModelResponse, Role};
use mpx_store::{
    AttemptLog, Bundle, Conversation, ConversationKey, HttpHeader, HttpMetadata, RawBody,
    RawExchange, RequestCompletion, Sqlite, StoreBackend as _,
};
use tokio::process::Command;

const IMAGE: &[u8] = b"test image";

async fn restore(path: &Path) -> mpx_store::Result<()> {
    let db = Sqlite::open(path).await?;
    let key = ConversationKey::new("local", "interrupted")?;
    let blob = db.put_blob(&key.owner, IMAGE, "image/png", None).await?;
    let digest = blob.digest.clone().unwrap();
    let image = Block::Image(ImageBlock::new(MediaSource::blob(blob)));
    let call = CallRecord::new(
        "call",
        1,
        ModelRequest::new("model", [Message::new(Role::User, [image])]),
        CallOutcome::Interrupted {
            partial: Some(ModelResponse::text("partial reply")),
            error: None,
        },
    );
    let metrics = CallMetrics::builder()
        .started_at_ns(1_000_000)
        .duration_ns(3_000_000)
        .observed_at_ns(4_000_000)
        .cost_usd(0.25)
        .build();
    let transcript = MessageGraph::from_calls(&key.conversation, [call])?
        .with_call_metrics([("call".into(), metrics)].into());
    db.restore(Conversation { key, transcript }).await?;
    assert!(db.release_blob("local", &digest).await?);
    db.compact().await
}

async fn trace(path: &Path, args: &[&str]) -> Vec<u8> {
    let output = Command::new(env!("CARGO_BIN_EXE_mpx"))
        .arg("trace")
        .args(args)
        .arg(path)
        .output()
        .await
        .unwrap();
    assert!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
    output.stdout
}

fn gunzip(bytes: &[u8]) -> Vec<u8> {
    let mut output = Vec::new();
    flate2::read::MultiGzDecoder::new(bytes)
        .read_to_end(&mut output)
        .unwrap();
    output
}

fn gzip_member_count(bytes: &[u8]) -> usize {
    let mut remaining = bytes;
    let mut count = 0;
    while !remaining.is_empty() {
        let mut decoder = flate2::bufread::GzDecoder::new(OneByte {
            bytes: remaining,
            position: 0,
        });
        let mut member = Vec::new();
        decoder.read_to_end(&mut member).unwrap();
        assert!(member.starts_with(b"WARC/1.1\r\n"));
        let consumed = decoder.into_inner().position;
        assert!(consumed > 0);
        remaining = &remaining[consumed..];
        count += 1;
    }
    count
}

struct OneByte<'a> {
    bytes: &'a [u8],
    position: usize,
}

impl Read for OneByte<'_> {
    fn read(&mut self, output: &mut [u8]) -> io::Result<usize> {
        let available = self.fill_buf()?;
        if output.is_empty() || available.is_empty() {
            return Ok(0);
        }
        let count = output.len().min(available.len());
        output[..count].copy_from_slice(&available[..count]);
        self.consume(count);
        Ok(count)
    }
}

impl BufRead for OneByte<'_> {
    fn fill_buf(&mut self) -> io::Result<&[u8]> {
        if self.position >= self.bytes.len() {
            Ok(&[])
        } else {
            Ok(&self.bytes[self.position..=self.position])
        }
    }

    fn consume(&mut self, amount: usize) {
        self.position = (self.position + amount).min(self.bytes.len());
    }
}

#[tokio::test]
async fn restored_interruption_is_listed_and_survives_export()
-> Result<(), Box<dyn std::error::Error>> {
    let directory = tempfile::tempdir()?;
    let path = directory.path().join("trace.db");
    restore(&path).await?;
    let sessions = trace(&path, &["list"]).await;
    assert_eq!(sessions, b"SESSION ID\tMODEL\ninterrupted\tmodel\n");

    let v1 = trace(&path, &["export", "interrupted", "--format", "v1"]).await;
    let v1: serde_json::Value = serde_json::from_slice(&v1)?;
    let last = v1["steps"].as_array().unwrap().last().unwrap();
    assert_eq!(last["message"], "partial reply");
    assert_eq!(last["timestamp"], "1970-01-01T00:00:00.004Z");

    let dest = directory.path().join("session.atif.tar.zst");
    trace(
        &path,
        &["export", "interrupted", "--output", dest.to_str().unwrap()],
    )
    .await;
    let archive = v2::read_archive_tar_zst(File::open(dest)?)?;
    assert_eq!(archive.blobs.len(), 1);
    assert_eq!(archive.blobs.values().next().unwrap(), IMAGE);
    let (rebuilt, _) =
        v2::consolidate_events(&archive.events.unwrap(), &v2::ConsolidateOptions::default())?;
    for doc in [archive.trajectories, rebuilt] {
        assert_eq!(doc.trajectories.len(), 1);
        let trajectory = &doc.trajectories[0];
        assert_eq!(trajectory.trajectory.status.as_deref(), Some("cancelled"));
        let step = trajectory.steps.last().unwrap();
        assert_eq!(step.content[0].text.as_deref(), Some("partial reply"));
        let metrics = step.metrics.as_ref().unwrap();
        assert_eq!(metrics.duration_ms, Some(3.0));
        assert_eq!(metrics.cost_usd, Some(0.25));
    }

    let warc = trace(&path, &["export", "interrupted", "--format", "warc"]).await;
    assert!(warc.starts_with(b"WARC/1.1\r\n"));
    assert_eq!(
        warc.windows(b"WARC-Type: warcinfo\r\n".len())
            .filter(|window| *window == b"WARC-Type: warcinfo\r\n")
            .count(),
        1
    );
    assert!(
        !warc
            .windows(b"WARC-Type: request\r\n".len())
            .any(|window| window == b"WARC-Type: request\r\n")
    );

    let gzip_destination = directory.path().join("session.warc.gz");
    trace(
        &path,
        &[
            "export",
            "interrupted",
            "--format",
            "warc",
            "--output",
            gzip_destination.to_str().unwrap(),
        ],
    )
    .await;
    let warc_gz = std::fs::read(gzip_destination)?;
    assert!(warc_gz.starts_with(&[0x1f, 0x8b]));
    assert_eq!(gzip_member_count(&warc_gz), 1);
    assert_eq!(gunzip(&warc_gz), warc);
    Ok(())
}

#[tokio::test]
#[expect(
    clippy::too_many_lines,
    reason = "one end-to-end fixture verifies raw and gzip WARC CLI exports"
)]
async fn warc_export_streams_session_http_exchanges() -> Result<(), Box<dyn std::error::Error>> {
    let directory = tempfile::tempdir()?;
    let path = directory.path().join("trace.db");
    let db = Sqlite::open(&path).await?;
    let key = ConversationKey::new("local", "session")?;
    let call = CallRecord::new(
        "request",
        1,
        ModelRequest::new("model", [Message::text(Role::User, "hello")]),
        CallOutcome::complete(ModelResponse::builder().id("reply").model("model").build()),
    );
    let mut bundle = Bundle::from_call(key, call, 1_000_000, 2_000_000)?;
    bundle.request.event = RequestCompletion {
        http: HttpMetadata {
            method: Some("POST".into()),
            url: Some("https://api.example/v1/chat".into()),
            version: Some("1.1".into()),
            status: Some(200),
            request_headers: Some(vec![HttpHeader {
                name: "host".into(),
                value: "api.example".into(),
            }]),
            ..HttpMetadata::default()
        },
        ..bundle.request.event
    };
    bundle.request.raw = Some(RawExchange {
        request: Some(RawBody {
            bytes: b"{\"input\":\"hello\"}".to_vec(),
            complete: true,
        }),
        response: Some(RawBody {
            bytes: b"{\"output\":\"world\"}".to_vec(),
            complete: true,
        }),
    });
    bundle.attempts.push(AttemptLog {
        ordinal: 0,
        estimate: None,
        event: bundle.request.event.clone(),
        sent_tier: None,
        cache_write_hint: mpx_model::CacheWriteHint::default(),
        usage_incomplete: false,
        raw: Some(RawExchange {
            request: Some(RawBody {
                bytes: b"upstream-request".to_vec(),
                complete: true,
            }),
            response: Some(RawBody {
                bytes: b"upstream-response".to_vec(),
                complete: false,
            }),
        }),
        raw_omission: None,
    });
    db.ingest(vec![bundle]).await?;
    db.checkpoint().await?;

    let exported = trace(&path, &["export", "session", "--format", "warc"]).await;
    assert!(exported.starts_with(b"WARC/1.1\r\n"));
    for needle in [
        b"WARC-Type: warcinfo\r\n".as_slice(),
        b"WARC-Type: request\r\n",
        b"WARC-Type: response\r\n",
        b"WARC-Target-URI: https://api.example/v1/chat\r\n",
        b"POST /v1/chat HTTP/1.1\r\n",
        b"{\"input\":\"hello\"}",
        b"upstream-request",
        b"upstream-response",
        b"WARC-Truncated: unspecified\r\n",
    ] {
        assert!(
            exported
                .windows(needle.len())
                .any(|window| window == needle),
            "missing {}",
            String::from_utf8_lossy(needle)
        );
    }

    let destination = directory.path().join("session.warc");
    let stdout = trace(
        &path,
        &[
            "export",
            "session",
            "--format",
            "warc",
            "--output",
            destination.to_str().unwrap(),
        ],
    )
    .await;
    assert_eq!(stdout, Vec::<u8>::new());
    assert_eq!(std::fs::read(destination)?, exported);

    let gzip_destination = directory.path().join("session.warc.gz");
    let stdout = trace(
        &path,
        &[
            "export",
            "session",
            "--format",
            "warc",
            "--output",
            gzip_destination.to_str().unwrap(),
        ],
    )
    .await;
    assert_eq!(stdout, Vec::<u8>::new());
    let exported_gz = std::fs::read(gzip_destination)?;
    assert!(exported_gz.starts_with(&[0x1f, 0x8b]));
    assert_eq!(gzip_member_count(&exported_gz), 5);
    assert_eq!(gunzip(&exported_gz), exported);
    Ok(())
}

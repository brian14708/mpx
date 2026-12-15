//! Exercise the trace CLI against a database restored without gateway logs.

use std::{fs::File, path::Path};

use mpx_atif::v2;
use mpx_graph::{CallMetrics, CallOutcome, CallRecord, MessageGraph};
use mpx_model::{Block, ImageBlock, MediaSource, Message, ModelRequest, ModelResponse, Role};
use mpx_store::{Conversation, ConversationKey, Sqlite, StoreBackend as _};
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
    Ok(())
}

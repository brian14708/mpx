//! SQLite multi-process file sharing and OS path handling contracts.

use std::{
    path::PathBuf,
    process::{Command, Stdio},
    thread,
    time::{Duration, Instant},
};

use mpx_protocol::{Message, Role};
use mpx_store::{Error, RequestQuery, Sqlite, StoreBackend};

use super::{bundle, key};

fn wait_for(mut ready: impl FnMut() -> bool) {
    let start = Instant::now();
    while !ready() {
        assert!(
            start.elapsed() < Duration::from_secs(15),
            "process barrier timed out"
        );
        thread::sleep(Duration::from_millis(10));
    }
}

const FILE_WORKERS: usize = 2;
const REQUESTS_PER_WORKER: u64 = 2;

#[tokio::test]
async fn processes_share_one_file() -> mpx_store::Result<()> {
    let tmp = tempfile::tempdir()?;
    let workers = (0..FILE_WORKERS)
        .map(|index| {
            Command::new(std::env::current_exe()?)
                .args([
                    "--exact",
                    "sqlite::concurrency::shared_file_worker",
                    "--ignored",
                    "--nocapture",
                ])
                .env("MPX_SQLITE_TEST_DIRECTORY", tmp.path())
                .env("MPX_SQLITE_TEST_WORKER", index.to_string())
                .stdout(Stdio::piped())
                .stderr(Stdio::piped())
                .spawn()
        })
        .collect::<std::io::Result<Vec<_>>>()?;
    wait_for(|| (0..workers.len()).all(|index| tmp.path().join(format!("ready-{index}")).exists()));
    std::fs::write(tmp.path().join("start"), [])?;
    for worker in workers {
        let output = worker.wait_with_output()?;
        assert!(
            output.status.success(),
            "{}\n{}",
            String::from_utf8_lossy(&output.stdout),
            String::from_utf8_lossy(&output.stderr)
        );
    }
    let db = Sqlite::open(tmp.path().join("shared.sqlite3")).await?;
    let owner = "shared-owner";
    let requests = FILE_WORKERS * usize::try_from(REQUESTS_PER_WORKER).unwrap() + 1;
    assert_eq!(
        db.usage_summary(owner, RequestQuery::default())
            .await?
            .requests,
        requests as u64
    );
    let graph = db.conversation(&key(owner)).await?;
    assert_eq!(graph.transcript.snapshot().calls().len(), requests);
    assert_eq!(graph.transcript.snapshot().nodes().count(), 1);
    Ok(())
}

#[tokio::test]
#[ignore = "spawned by processes_share_one_file"]
async fn shared_file_worker() -> mpx_store::Result<()> {
    let Some(directory) = std::env::var_os("MPX_SQLITE_TEST_DIRECTORY").map(PathBuf::from) else {
        return Ok(());
    };
    let worker = std::env::var("MPX_SQLITE_TEST_WORKER").unwrap();
    std::fs::write(directory.join(format!("ready-{worker}")), [])?;
    wait_for(|| directory.join("start").exists());
    let db = Sqlite::open(directory.join("shared.sqlite3")).await?;
    let scope = key("shared-owner");
    let messages = vec![Message::text(Role::User, "shared history")];
    let replay = bundle(&scope, "replay", 1, messages.clone());
    for sequence in 2..2 + REQUESTS_PER_WORKER {
        let id = format!("{worker}-{sequence}");
        let entry = bundle(&scope, &id, sequence, messages.clone());
        db.ingest(vec![replay.clone(), entry.clone()]).await?;
        assert_eq!(db.call(&scope, &id).await?, entry.call);
    }
    Ok(())
}

#[cfg(unix)]
#[tokio::test]
async fn sqlite_opens_literal_file_paths() -> mpx_store::Result<()> {
    use std::{ffi::OsStr, os::unix::ffi::OsStrExt as _};

    let tmp = tempfile::tempdir()?;
    let path = tmp
        .path()
        .join(OsStr::from_bytes(b"trace%2F?#\xff.sqlite3"));
    let store = Sqlite::open(&path).await?;
    assert!(path.is_file());

    let reader = Sqlite::open_read_only(&path).await?;
    let changes = reader.change_reader().await?;
    let version = changes.data_version().await?;
    let record = bundle(&key("owner"), "record", 1, vec![]);
    store.ingest(vec![record.clone()]).await?;
    assert_ne!(changes.data_version().await?, version);
    assert_eq!(
        reader.bundles("owner", RequestQuery::default()).await?,
        [record]
    );
    assert!(matches!(
        reader.ingest(vec![]).await,
        Err(Error::Invalid("database is read-only"))
    ));
    Ok(())
}

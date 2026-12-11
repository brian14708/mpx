//! SQLite raw HTTP body compression, deduplication, and lazy attempt scan contracts.

use mpx_store::{AttemptLog, Error, RawBody, RawExchange, RequestQuery, Sqlite, StoreBackend};
use sha2::{Digest as _, Sha256};

use super::{bundle, inspect, key};

#[tokio::test]
async fn raw_bodies_use_adaptive_compression_and_keep_wire_bytes() -> mpx_store::Result<()> {
    let tmp = tempfile::tempdir()?;
    let path = tmp.path().join("store.sqlite3");
    let db = Sqlite::open(&path).await?;
    let mut record = bundle(&key("owner"), "id", 1, vec![]);
    let incompressible: Vec<u8> = (0_u32..64)
        .flat_map(|seed| Sha256::digest(seed.to_le_bytes()))
        .collect();
    let already_encoded = zstd::bulk::compress(&incompressible, 1)?;
    record.request.raw = Some(RawExchange {
        request: Some(RawBody {
            bytes: vec![b'x'; 4096],
            complete: false,
        }),
        response: Some(RawBody {
            bytes: already_encoded,
            complete: true,
        }),
    });
    record.attempts[0].raw = Some(RawExchange {
        request: Some(RawBody {
            bytes: Vec::new(),
            complete: true,
        }),
        response: None,
    });
    let mut second_attempt = record.attempts[0].clone();
    second_attempt.ordinal = 1;
    second_attempt.raw = Some(RawExchange::default());
    record.attempts.push(second_attempt);
    db.ingest(vec![record.clone()]).await?;
    db.ingest(vec![record.clone()]).await?;

    let mut changed_body = record.clone();
    changed_body
        .request
        .raw
        .as_mut()
        .unwrap()
        .response
        .as_mut()
        .unwrap()
        .complete = false;
    assert!(matches!(
        db.ingest(vec![changed_body]).await,
        Err(Error::Conflict(_))
    ));

    let mut inspector = inspect(&path).await?;
    let rows: Vec<(String, String)> = sqlx::query_as(
        "SELECT hex(substr(request_frame, 1, 1)), hex(substr(response_frame, 1, 1))
         FROM raw_exchanges ORDER BY ordinal",
    )
    .fetch_all(&mut inspector)
    .await?;
    let codecs: Vec<_> = rows
        .iter()
        .map(|(request, response)| (request.as_str(), response.as_str()))
        .collect();
    assert_eq!(codecs, [("01", "00"), ("00", ""), ("", "")]);
    let reopened = Sqlite::open(&path).await?;
    assert_eq!(
        reopened.request("owner", "id").await?.unwrap(),
        (record.request.clone(), record.attempts.clone())
    );
    assert_eq!(
        reopened.bundles("owner", RequestQuery::default()).await?,
        vec![record]
    );
    sqlx::query("UPDATE raw_exchanges SET request_frame = x'ff' WHERE ordinal = -1")
        .execute(&mut inspector)
        .await?;
    assert!(matches!(
        db.request("owner", "id").await,
        Err(Error::Invalid("stored raw body frame"))
    ));
    Ok(())
}

#[tokio::test]
async fn repeated_raw_requests_reuse_only_the_preceding_capture() -> mpx_store::Result<()> {
    let tmp = tempfile::tempdir()?;
    let path = tmp.path().join("store.sqlite3");
    let db = Sqlite::open(&path).await?;
    let scope = key("owner");
    let mut record = bundle(&scope, "id", 1, vec![]);
    let body = vec![b'a'; 1024];
    let changed = vec![b'b'; 1024];
    let request = |bytes: &[u8], complete| RawExchange {
        request: Some(RawBody {
            bytes: bytes.to_vec(),
            complete,
        }),
        response: None,
    };
    record.request.raw = Some(request(&body, false));
    let template = record.attempts.remove(0);
    for (ordinal, raw) in [
        Some(request(&body, true)),
        Some(request(&body, true)),
        None,
        Some(request(&body, true)),
        Some(request(&changed, true)),
        Some(request(&body, true)),
        Some(RawExchange::default()),
        Some(request(&[], false)),
        Some(request(&[], true)),
    ]
    .into_iter()
    .enumerate()
    {
        record.attempts.push(AttemptLog {
            ordinal: u32::try_from(ordinal).unwrap(),
            raw,
            ..template.clone()
        });
    }
    db.ingest(vec![record.clone()]).await?;
    db.ingest(vec![record.clone()]).await?;

    let mut inspector = inspect(&path).await?;
    let rows: Vec<(i64, bool, Option<bool>)> = sqlx::query_as(
        "SELECT ordinal, request_frame IS NULL, request_complete FROM raw_exchanges ORDER BY ordinal",
    ).fetch_all(&mut inspector).await?;
    assert_eq!(
        rows,
        [
            (-1, false, Some(false)),
            (0, true, Some(true)),
            (1, true, Some(true)),
            (3, false, Some(true)),
            (4, false, Some(true)),
            (5, false, Some(true)),
            (6, true, None),
            (7, false, Some(false)),
            (8, true, Some(true)),
        ]
    );
    assert_eq!(
        db.request("owner", "id").await?,
        Some((record.request.clone(), record.attempts.clone())),
    );
    assert_eq!(
        db.bundles("owner", RequestQuery::default()).await?,
        vec![record]
    );
    sqlx::query("UPDATE raw_exchanges SET request_frame = NULL WHERE ordinal = 3")
        .execute(&mut inspector)
        .await?;
    assert!(matches!(
        db.request("owner", "id").await,
        Err(Error::Invalid("missing previous raw request body"))
    ));
    Ok(())
}

#[tokio::test]
async fn upstream_request_frames_can_reuse_the_gateway_request() -> mpx_store::Result<()> {
    let tmp = tempfile::tempdir()?;
    let path = tmp.path().join("store.sqlite3");
    let db = Sqlite::open(&path).await?;
    let mut record = bundle(&key("owner"), "id", 1, vec![]);
    let gateway: Vec<u8> = (0_u32..256)
        .flat_map(|seed| Sha256::digest(seed.to_le_bytes()))
        .collect();
    let mut upstream = gateway.clone();
    upstream[0] ^= 1;
    let request = |bytes: &[u8], complete| {
        Some(RawExchange {
            request: Some(RawBody {
                bytes: bytes.to_vec(),
                complete,
            }),
            response: None,
        })
    };
    record.request.raw = request(&gateway, false);
    record.attempts[0].raw = request(&upstream, true);
    record.attempts.push(AttemptLog {
        ordinal: 1,
        raw: request(&upstream, false),
        ..record.attempts[0].clone()
    });
    db.ingest(vec![record.clone()]).await?;

    let size: i64 =
        sqlx::query_scalar("SELECT length(request_frame) FROM raw_exchanges WHERE ordinal = 0")
            .fetch_one(&mut inspect(&path).await?)
            .await?;
    assert!(usize::try_from(size).unwrap() < upstream.len() / 8);
    let retry = db.request_exchange("owner", "id", Some(1)).await?.unwrap();
    assert_eq!(retry.raw, record.attempts[1].raw);
    assert_eq!(
        db.exchange_body("owner", "id", Some(1), mpx_store::BodyPart::Request)
            .await?,
        retry.raw.unwrap().request
    );
    assert!(
        db.exchange_body("other", "id", Some(1), mpx_store::BodyPart::Request)
            .await?
            .is_none()
    );
    assert!(
        db.exchange_body("owner", "id", Some(1), mpx_store::BodyPart::Response)
            .await?
            .is_none()
    );
    assert_eq!(
        db.request("owner", "id").await?,
        Some((record.request, record.attempts))
    );
    Ok(())
}

#[tokio::test]
async fn lazy_attempt_scan_keeps_order_and_snapshot_across_pages() -> mpx_store::Result<()> {
    let tmp = tempfile::tempdir()?;
    let store = Sqlite::open(tmp.path().join("trace.sqlite3")).await?;
    let scope = key("owner");
    let mut records = Vec::new();
    for id in ["b", "a"] {
        let mut record = bundle(&scope, id, 1, vec![]);
        record.attempts = (0..300)
            .map(|ordinal| AttemptLog {
                ordinal,
                raw: Some(RawExchange {
                    request: Some(RawBody {
                        bytes: id.as_bytes().to_vec(),
                        complete: true,
                    }),
                    response: None,
                }),
                ..record.attempts[0].clone()
            })
            .collect();
        records.push(record);
    }
    let mut extra = records[0].clone();
    extra.request.request_id = "c".into();
    extra.call = None;
    store.ingest(records).await?;

    let (_, _, rows) = store
        .fold_session_attempt_requests(
            "owner",
            "chat",
            (store.clone(), Some(extra), Vec::new()),
            |(writer, pending, rows), mut capture| {
                Box::pin(async move {
                    if let Some(extra) = pending.take() {
                        writer.ingest(vec![extra]).await?;
                    }
                    let (_, body) = capture.read().await?;
                    assert_eq!(body.bytes, capture.request_id.as_bytes());
                    rows.push((capture.request_id.to_owned(), capture.ordinal));
                    Ok(())
                })
            },
        )
        .await?;
    let expected: Vec<_> = ["a", "b"]
        .into_iter()
        .flat_map(|id| (0..300).map(move |ordinal| (id.to_owned(), ordinal)))
        .collect();
    assert_eq!(rows, expected);
    assert!(store.request("owner", "c").await?.is_some());
    Ok(())
}

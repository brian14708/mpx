//! SQLite WARC compression, deduplication, and lazy attempt scan contracts.

use mpx_graph::MessageGraph;
use mpx_store::{
    AttemptLog, BodyAvailability, BodyPart, Conversation, Error, RawBody, RawExchange,
    RequestQuery, Sqlite, StoreBackend,
};
use sha2::{Digest as _, Sha256};

use super::{bundle, inspect, key};

#[tokio::test]
async fn raw_bodies_use_adaptive_compression_and_keep_wire_bytes() -> mpx_store::Result<()> {
    let tmp = tempfile::tempdir()?;
    let path = tmp.path().join("store.sqlite3");
    let db = Sqlite::open(&path).await?;
    let mut record = bundle(&key("owner"), "id", 1, vec![]);
    let incompressible: Vec<u8> = (0_u32..2048)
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
    let codecs: (String, String) = sqlx::query_as(
        "SELECT
           (SELECT b.compression FROM http_warc_chunks c JOIN blobs b ON b.id=c.blob_id
            WHERE c.request_id=r.id AND c.attempt=-1 AND c.direction='request'),
           (SELECT b.compression FROM http_warc_chunks c JOIN blobs b ON b.id=c.blob_id
            WHERE c.request_id=r.id AND c.attempt=-1 AND c.direction='response')
         FROM requests r",
    )
    .fetch_one(&mut inspector)
    .await?;
    assert_eq!(codecs, ("zstd".into(), "none".into()));
    let kinds: (String, String) = sqlx::query_as(
        "SELECT json_extract(metadata,'$.event.outcome'),
                (SELECT group_concat(direction, ',') FROM
                   (SELECT direction FROM http_warcs WHERE request_id=r.id AND attempt=-1
                    ORDER BY direction))
         FROM requests r",
    )
    .fetch_one(&mut inspector)
    .await?;
    assert_eq!(kinds, ("complete".into(), "request,response".into()));
    assert_eq!(
        db.request_bodies("owner", "id").await?.get(&None),
        Some(&BodyAvailability {
            request: true,
            response: true,
        })
    );
    let reopened = Sqlite::open(&path).await?;
    assert_eq!(
        reopened.request("owner", "id").await?.unwrap(),
        (record.request.clone(), record.attempts.clone())
    );
    assert_eq!(
        reopened.bundles("owner", RequestQuery::default()).await?,
        vec![record]
    );
    sqlx::query(
        "UPDATE blobs SET data = x'ff' WHERE id IN
         (SELECT blob_id FROM http_warc_chunks WHERE attempt=-1 AND direction='request')",
    )
    .execute(&mut inspector)
    .await?;
    assert!(matches!(
        db.request("owner", "id").await,
        Err(Error::Invalid("invalid blob encoding or size"))
    ));
    Ok(())
}

#[tokio::test]
async fn repeated_raw_requests_share_content_across_retries() -> mpx_store::Result<()> {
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
    // Each attempt has a unique WARC-Record-ID, so its full WARC record is a
    // distinct blob even when its entity bodies match another attempt.
    let count: i64 = sqlx::query_scalar(
        "SELECT count(DISTINCT blob_id) FROM http_warc_chunks
         WHERE attempt>=0 AND direction='request'",
    )
    .fetch_one(&mut inspector)
    .await?;
    assert_eq!(count, 7);
    assert_eq!(
        db.request("owner", "id").await?,
        Some((record.request.clone(), record.attempts.clone())),
    );
    assert_eq!(
        db.bundles("owner", RequestQuery::default()).await?,
        vec![record]
    );
    assert!(
        sqlx::query("UPDATE http_warcs SET chunks_sha256 = NULL WHERE attempt = 3")
            .execute(&mut inspector)
            .await
            .is_err()
    );
    Ok(())
}

#[tokio::test]
async fn upstream_requests_are_independently_decodable() -> mpx_store::Result<()> {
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

    let stored: Vec<u8> = sqlx::query_scalar(
        "SELECT data FROM blobs
         WHERE id=(SELECT blob_id FROM http_warc_chunks
                   WHERE attempt=0 AND direction='request')",
    )
    .fetch_one(&mut inspect(&path).await?)
    .await?;
    assert!(
        stored
            .windows(upstream.len())
            .any(|window| window == upstream.as_slice()),
        "the upstream body must be stored inside its WARC record"
    );
    let retry = db.request_exchange("owner", "id", Some(1)).await?.unwrap();
    assert_eq!(retry.raw, record.attempts[1].raw);
    assert_eq!(
        db.exchange_body("owner", "id", Some(1), BodyPart::Request)
            .await?,
        retry.raw.unwrap().request
    );
    assert!(
        db.exchange_body("other", "id", Some(1), BodyPart::Request)
            .await?
            .is_none()
    );
    assert!(
        db.exchange_body("owner", "id", Some(1), BodyPart::Response)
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
async fn shifted_histories_share_chunks_and_survive_pruning() -> mpx_store::Result<()> {
    let tmp = tempfile::tempdir()?;
    let path = tmp.path().join("history.sqlite3");
    let db = Sqlite::open(&path).await?;
    let scope = key("owner");
    let history = (0_u32..8192)
        .flat_map(|seed| Sha256::digest(seed.to_le_bytes()))
        .collect::<Vec<_>>();
    let record = |id: &str, turn: u64| {
        let mut log = bundle(&scope, id, turn, vec![]);
        log.call = None;
        let raw = |model: &str| {
            Some(RawExchange {
                request: Some(RawBody {
                    bytes: [model.as_bytes(), &history, id.as_bytes()].concat(),
                    complete: true,
                }),
                response: Some(RawBody {
                    bytes: b"ok".to_vec(),
                    complete: true,
                }),
            })
        };
        log.request.raw = raw("alias");
        log.attempts[0].raw = raw("provider/model");
        log
    };
    let last = record("last", 2);
    db.ingest(vec![record("first", 1), last.clone()]).await?;
    db.ingest(vec![last.clone()]).await?;
    let stats = db.storage_stats().await?;
    assert!(stats.blob_original_bytes * 2 < stats.blob_referenced_bytes);
    assert_eq!(db.prune("owner", 2, 10).await?, 1);
    db.checkpoint().await?;
    assert_eq!(db.bundles("owner", RequestQuery::default()).await?, [last]);
    db.verify().await?;

    // Each remaining chunk is valid, but the full request digest must still fail.
    sqlx::query(
        "DELETE FROM http_warc_chunks
         WHERE attempt=0 AND direction='request' AND position=1",
    )
    .execute(&mut inspect(&path).await?)
    .await?;
    assert!(matches!(
        db.exchange_body("owner", "last", Some(0), BodyPart::Request)
            .await,
        Err(Error::Invalid("WARC chunk integrity mismatch"))
    ));
    assert_eq!(
        db.exchange_body("owner", "last", Some(0), BodyPart::Response)
            .await?
            .unwrap()
            .bytes,
        b"ok"
    );
    assert!(db.request_metadata("owner", "last").await?.is_some());
    assert!(db.verify().await.is_err());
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

    let mut rows = Vec::new();
    let mut pending = Some(extra);
    store
        .visit_session_attempt_requests("owner", "chat", async |mut capture| {
            if let Some(extra) = pending.take() {
                store.ingest(vec![extra]).await?;
            }
            let (_, body) = capture.read().await?;
            assert_eq!(body.bytes, capture.request_id.as_bytes());
            rows.push((capture.request_id.to_owned(), capture.ordinal));
            Ok(())
        })
        .await?;
    let expected: Vec<_> = ["a", "b"]
        .into_iter()
        .flat_map(|id| (0..300).map(move |ordinal| (id.to_owned(), ordinal)))
        .collect();
    assert_eq!(rows, expected);
    assert!(store.request("owner", "c").await?.is_some());
    Ok(())
}

#[tokio::test]
async fn lazy_attempt_scan_returns_only_complete_request_bodies() -> mpx_store::Result<()> {
    let store = Sqlite::memory().await?;
    let scope = key("owner");
    let mut record = bundle(&scope, "id", 1, vec![]);
    let template = record.attempts.remove(0);
    let request = |bytes: &[u8], complete| {
        Some(RawExchange {
            request: Some(RawBody {
                bytes: bytes.to_vec(),
                complete,
            }),
            response: None,
        })
    };
    record.attempts = vec![
        AttemptLog {
            ordinal: 0,
            raw: request(b"partial", false),
            ..template.clone()
        },
        AttemptLog {
            ordinal: 1,
            raw: request(b"complete", true),
            ..template.clone()
        },
        AttemptLog {
            ordinal: 2,
            raw: Some(RawExchange::default()),
            ..template
        },
    ];
    store.ingest(vec![record]).await?;

    let mut rows = Vec::new();
    store
        .visit_session_attempt_requests("owner", "chat", async |mut capture| {
            let (_, body) = capture.read().await?;
            assert!(body.complete);
            rows.push((capture.ordinal, body.bytes));
            Ok(())
        })
        .await?;
    assert_eq!(rows, vec![(1, b"complete".to_vec())]);
    assert_eq!(
        store
            .exchange_body("owner", "id", Some(0), BodyPart::Request)
            .await?,
        Some(RawBody {
            bytes: b"partial".to_vec(),
            complete: false,
        })
    );
    Ok(())
}

#[tokio::test]
async fn session_warc_export_allows_a_restored_conversation_without_requests()
-> mpx_store::Result<()> {
    let store = Sqlite::memory().await?;
    let scope = key("owner");
    let call = bundle(&scope, "restored", 1, vec![]).call.unwrap();
    let transcript = MessageGraph::from_calls(&scope.conversation, [call])?;
    store
        .restore(Conversation {
            key: scope,
            transcript,
        })
        .await?;

    let mut exported = Vec::new();
    let stats = store
        .export_session_warc("owner", "chat", |record| {
            exported.extend_from_slice(record);
            Ok(())
        })
        .await?
        .expect("restored session exists");
    assert_eq!((stats.requests, stats.records), (0, 0));
    assert!(exported.starts_with(b"WARC/1.1\r\n"));
    assert_eq!(warc_header_count(&exported, b"WARC-Type: warcinfo\r\n"), 1);
    assert_eq!(warc_header_count(&exported, b"WARC-Type: request\r\n"), 0);
    assert_eq!(warc_header_count(&exported, b"WARC-Type: response\r\n"), 0);
    Ok(())
}

#[tokio::test]
#[expect(
    clippy::too_many_lines,
    reason = "one end-to-end export fixture covers gateway and attempt records"
)]
async fn session_warc_export_streams_gateway_and_attempt_records() -> mpx_store::Result<()> {
    let store = Sqlite::memory().await?;
    let scope = key("owner");
    let mut first = bundle(&scope, "first", 1, vec![]);
    first.request.event.http.url = Some("https://api.example/v1/chat".into());
    first.request.event.http.method = Some("POST".into());
    first.request.event.http.version = Some("1.1".into());
    first.request.event.http.status = Some(200);
    first.request.event.observed_at = 5;
    first.request.event.duration_ns = 4;
    first.request.event.http.request_headers = Some(vec![
        mpx_store::HttpHeader {
            name: "host".into(),
            value: "api.example".into(),
        },
        mpx_store::HttpHeader {
            name: "authorization".into(),
            value: "[redacted]".into(),
        },
    ]);
    first.request.event.http.response_headers = Some(vec![mpx_store::HttpHeader {
        name: "content-type".into(),
        value: "application/json".into(),
    }]);
    first.request.raw = Some(RawExchange {
        request: Some(RawBody {
            bytes: b"gateway-request".to_vec(),
            complete: true,
        }),
        response: Some(RawBody {
            bytes: b"gateway-response".to_vec(),
            complete: false,
        }),
    });
    first.attempts[0].event = first.request.event.clone();
    first.attempts[0].event.started_at = 3;
    first.attempts[0].event.observed_at = 4;
    first.attempts[0].event.duration_ns = 1;
    first.attempts[0].raw = Some(RawExchange {
        request: Some(RawBody {
            bytes: b"upstream-request".to_vec(),
            complete: true,
        }),
        response: Some(RawBody {
            bytes: b"upstream-response".to_vec(),
            complete: true,
        }),
    });

    let mut second = bundle(&scope, "second", 2, vec![]);
    second.request.event.http.url = Some("https://api.example/v1/chat".into());
    second.request.raw = Some(RawExchange {
        request: Some(RawBody {
            bytes: b"second-request".to_vec(),
            complete: true,
        }),
        response: None,
    });
    second.attempts.clear();
    store.ingest(vec![first, second]).await?;

    let mut exported = Vec::new();
    let stats = store
        .export_session_warc("owner", "chat", |record| {
            exported.extend_from_slice(record);
            Ok(())
        })
        .await?
        .expect("session exists");
    assert_eq!(stats.requests, 2);
    assert_eq!(stats.records, 5);
    assert!(exported.starts_with(b"WARC/1.1\r\n"));
    assert_eq!(warc_header_count(&exported, b"WARC-Type: warcinfo\r\n"), 1);
    assert_eq!(warc_header_count(&exported, b"WARC-Type: request\r\n"), 3);
    assert_eq!(warc_header_count(&exported, b"WARC-Type: response\r\n"), 2);
    assert_eq!(
        warc_header_count(&exported, b"WARC-Truncated: unspecified\r\n"),
        1
    );
    let bodies_in_order = [
        b"gateway-request".as_slice(),
        b"gateway-response",
        b"second-request",
        b"upstream-request",
        b"upstream-response",
    ];
    let positions = bodies_in_order.map(|body| {
        exported
            .windows(body.len())
            .position(|window| window == body)
            .unwrap()
    });
    assert!(positions.windows(2).all(|pair| pair[0] < pair[1]));
    for needle in [
        b"POST /v1/chat HTTP/1.1".as_slice(),
        b"WARC-Target-URI: https://api.example/v1/chat",
        b"authorization: [redacted]",
    ] {
        assert!(
            exported
                .windows(needle.len())
                .any(|window| window == needle),
            "missing {}",
            String::from_utf8_lossy(needle)
        );
    }

    let mut untouched = Vec::new();
    assert!(
        store
            .export_session_warc("owner", "missing", |record| {
                untouched.extend_from_slice(record);
                Ok(())
            })
            .await?
            .is_none()
    );
    assert_eq!(untouched, Vec::<u8>::new());

    let error = store
        .export_session_warc("owner", "chat", |_| {
            Err(Error::Io(std::io::Error::other("callback failed")))
        })
        .await;
    assert!(error.is_err());
    Ok(())
}

fn warc_header_count(bytes: &[u8], needle: &[u8]) -> usize {
    bytes
        .windows(needle.len())
        .filter(|window| *window == needle)
        .count()
}

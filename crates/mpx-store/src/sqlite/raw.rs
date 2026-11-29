use std::collections::BTreeMap;

use rusqlite::{Connection, params};
use zstd::DEFAULT_COMPRESSION_LEVEL;

use crate::{Error, MAX_INGEST_BYTES, RawBody, RawExchange, Result};

struct StoredBody {
    frame: Option<Vec<u8>>,
    complete: bool,
}

impl StoredBody {
    fn encode(body: &RawBody, previous: Option<&RawBody>) -> Result<Self> {
        let repeats = previous.is_some_and(|previous| previous.bytes == body.bytes);
        Ok(Self {
            frame: if repeats {
                None
            } else {
                Some(zstd::bulk::compress(
                    &body.bytes,
                    DEFAULT_COMPRESSION_LEVEL,
                )?)
            },
            complete: body.complete,
        })
    }
}

pub(super) struct StoredExchange {
    request: Option<StoredBody>,
    response: Option<StoredBody>,
    pub(super) json_bytes: usize,
}

impl StoredExchange {
    pub(super) fn encode(
        exchange: Option<&RawExchange>,
        previous: Option<&RawExchange>,
    ) -> Result<Option<Self>> {
        let Some(exchange) = exchange else {
            return Ok(None);
        };
        let previous_request = previous.and_then(|exchange| exchange.request.as_ref());
        Ok(Some(Self {
            json_bytes: exchange.json_field_bytes(),
            request: exchange
                .request
                .as_ref()
                .map(|body| StoredBody::encode(body, previous_request))
                .transpose()?,
            response: exchange
                .response
                .as_ref()
                .map(|body| StoredBody::encode(body, None))
                .transpose()?,
        }))
    }
}

pub(super) fn write(
    db: &Connection,
    key: &[u8],
    ordinal: i64,
    exchange: Option<&StoredExchange>,
) -> Result<()> {
    if let Some(exchange) = exchange {
        let request = exchange.request.as_ref();
        let response = exchange.response.as_ref();
        db.prepare_cached(
            "INSERT INTO raw_exchanges (
                request_key, ordinal, request, request_complete, response, response_complete
             ) VALUES (?, ?, ?, ?, ?, ?)",
        )?
        .execute(params![
            key,
            ordinal,
            request.and_then(|body| body.frame.as_deref()),
            request.map(|body| body.complete),
            response.and_then(|body| body.frame.as_deref()),
            response.map(|body| body.complete),
        ])?;
    }
    Ok(())
}

pub(super) fn read(db: &Connection, key: &[u8]) -> Result<BTreeMap<i64, RawExchange>> {
    let mut statement = db.prepare_cached(
        "SELECT ordinal, request, request_complete, response, response_complete
         FROM raw_exchanges WHERE request_key = ? ORDER BY ordinal",
    )?;
    let mut rows = statement.query([key])?;
    let mut exchanges = BTreeMap::<i64, RawExchange>::new();
    let mut remaining = MAX_INGEST_BYTES;
    while let Some(row) = rows.next()? {
        let ordinal: i64 = row.get(0)?;
        let previous = exchanges
            .get(&(ordinal - 1))
            .and_then(|exchange| exchange.request.as_ref());
        let request = read_body(
            row.get_ref(1)?
                .as_blob_or_null()
                .map_err(rusqlite::Error::from)?,
            row.get(2)?,
            previous,
            &mut remaining,
        )?;
        let response = read_body(
            row.get_ref(3)?
                .as_blob_or_null()
                .map_err(rusqlite::Error::from)?,
            row.get(4)?,
            None,
            &mut remaining,
        )?;
        exchanges.insert(ordinal, RawExchange { request, response });
    }
    Ok(exchanges)
}

fn read_body(
    frame: Option<&[u8]>,
    complete: Option<bool>,
    previous: Option<&RawBody>,
    remaining: &mut usize,
) -> Result<Option<RawBody>> {
    let Some(complete) = complete else {
        return Ok(None);
    };
    let limit = Error::Limit("stored raw body bytes");
    let bytes = if let Some(frame) = frame {
        let size = zstd::decompressed_size(frame).ok_or(Error::Invalid("stored raw body frame"))?;
        let size = usize::try_from(size).map_err(|_| limit)?;
        *remaining = remaining
            .checked_sub(size)
            .ok_or(Error::Limit("stored raw body bytes"))?;
        let bytes = zstd::bulk::decompress(frame, size)?;
        if bytes.len() != size {
            return Err(Error::Invalid("stored raw body size"));
        }
        bytes
    } else {
        let previous = previous.ok_or(Error::Invalid("missing previous raw request body"))?;
        *remaining = remaining.checked_sub(previous.bytes.len()).ok_or(limit)?;
        previous.bytes.clone()
    };
    Ok(Some(RawBody { bytes, complete }))
}

use std::collections::BTreeMap;

use rusqlite::{Connection, Row, params};
use sha2::{Digest as _, Sha256};
use zstd::{DEFAULT_COMPRESSION_LEVEL, bulk::Compressor, zstd_safe};

use super::{BodyPart, REQUEST_ORDINAL};
use crate::{Error, Event, MAX_INGEST_BYTES, RawBody, RawExchange, Result};

const UNCOMPRESSED: u8 = 0;
const ZSTD: u8 = 1;
// The high bit indicates that decoding also needs this bundle's gateway request.
const ZSTD_WITH_PREFIX: u8 = ZSTD | 0x80;
const MIN_COMPRESS_BYTES: usize = 32;
// Require enough savings to justify decoding the gateway request on a point lookup.
const MIN_PREFIX_SAVINGS: usize = 1024;

// Frame each exchange and direction so absence, empty bodies, and completion affect identity.
pub(super) fn hash_exchange(hash: &mut Sha256, raw: Option<&RawExchange>) -> usize {
    hash.update([u8::from(raw.is_some())]);
    let Some(raw) = raw else { return 0 };
    for body in [&raw.request, &raw.response] {
        if let Some(body) = body {
            hash.update([1 + u8::from(body.complete)]);
            hash.update((body.bytes.len() as u64).to_le_bytes());
            hash.update(&body.bytes);
        } else {
            hash.update([0]);
        }
    }
    raw.json_field_bytes()
}

struct StoredBody {
    frame: Option<Vec<u8>>,
    complete: bool,
}

impl StoredBody {
    fn encode(
        encoder: &mut BodyEncoder,
        body: &RawBody,
        previous: Option<&RawBody>,
        gateway: Option<&RawBody>,
    ) -> Result<Self> {
        let frame = if previous.is_some_and(|previous| previous.bytes == body.bytes) {
            None
        } else {
            Some(encoder.encode(&body.bytes, gateway)?)
        };
        Ok(Self {
            frame,
            complete: body.complete,
        })
    }
}

pub(super) struct BodyEncoder {
    compressor: Compressor<'static>,
    standalone: Vec<u8>,
    prefixed: Vec<u8>,
}

impl BodyEncoder {
    pub(super) fn new() -> Result<Self> {
        Ok(Self {
            compressor: Compressor::new(DEFAULT_COMPRESSION_LEVEL)?,
            standalone: Vec::new(),
            prefixed: Vec::new(),
        })
    }

    fn encode(&mut self, bytes: &[u8], gateway: Option<&RawBody>) -> Result<Vec<u8>> {
        if bytes.len() < MIN_COMPRESS_BYTES {
            return Ok(with_header(UNCOMPRESSED, bytes));
        }
        self.standalone.clear();
        self.standalone.reserve(zstd::compress_bound(bytes.len()));
        self.compressor
            .compress_to_buffer(bytes, &mut self.standalone)?;
        let (codec, best) = if self.standalone.len() < bytes.len() {
            (ZSTD, self.standalone.as_slice())
        } else {
            (UNCOMPRESSED, bytes)
        };
        if best.len() > MIN_PREFIX_SAVINGS
            && let Some(gateway) = gateway.filter(|body| body.bytes.len() >= MIN_PREFIX_SAVINGS)
        {
            self.prefixed.clear();
            self.prefixed.reserve(zstd::compress_bound(bytes.len()));
            self.compressor.include_checksum(true)?;
            self.compressor.compress_to_buffer_with_prefix(
                bytes,
                &mut self.prefixed,
                &gateway.bytes,
            )?;
            self.compressor.include_checksum(false)?;
            if self.prefixed.len() + MIN_PREFIX_SAVINGS <= best.len() {
                return Ok(with_header(ZSTD_WITH_PREFIX, &self.prefixed));
            }
        }
        Ok(with_header(codec, best))
    }
}

fn with_header(codec: u8, bytes: &[u8]) -> Vec<u8> {
    let mut encoded = Vec::with_capacity(1 + bytes.len());
    encoded.push(codec);
    encoded.extend_from_slice(bytes);
    encoded
}

pub(super) struct StoredExchange {
    request: Option<StoredBody>,
    response: Option<StoredBody>,
    pub(super) json_bytes: usize,
}

impl StoredExchange {
    pub(super) fn encode(
        encoder: &mut BodyEncoder,
        exchange: Option<&RawExchange>,
        previous: Option<&RawExchange>,
        gateway: Option<&RawExchange>,
    ) -> Result<Option<Self>> {
        let Some(exchange) = exchange else {
            return Ok(None);
        };
        let previous_request = previous.and_then(|exchange| exchange.request.as_ref());
        let gateway_request = gateway.and_then(|exchange| exchange.request.as_ref());
        Ok(Some(Self {
            json_bytes: exchange.json_field_bytes(),
            request: exchange
                .request
                .as_ref()
                .map(|body| StoredBody::encode(encoder, body, previous_request, gateway_request))
                .transpose()?,
            response: exchange
                .response
                .as_ref()
                .map(|body| StoredBody::encode(encoder, body, None, None))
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
                request_key, ordinal, request_frame, request_complete, response_frame, response_complete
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
        "SELECT ordinal, request_frame, request_complete, response_frame, response_complete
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
        let gateway = exchanges
            .get(&REQUEST_ORDINAL)
            .and_then(|exchange| exchange.request.as_ref());
        let request = read_body(
            blob(row, 1)?,
            row.get(2)?,
            previous,
            gateway,
            &mut remaining,
        )?;
        let response = read_body(blob(row, 3)?, row.get(4)?, None, None, &mut remaining)?;
        exchanges.insert(ordinal, RawExchange { request, response });
    }
    Ok(exchanges)
}

pub(super) fn read_exchange(
    db: &Connection,
    key: &[u8],
    ordinal: i64,
) -> Result<Option<RawExchange>> {
    let mut statement = db.prepare_cached(
        "SELECT request_frame, request_complete, response_frame, response_complete
         FROM raw_exchanges WHERE request_key = ? AND ordinal = ?",
    )?;
    let mut rows = statement.query(params![key, ordinal])?;
    let Some(row) = rows.next()? else {
        return Ok(None);
    };
    let mut remaining = MAX_INGEST_BYTES;
    let request = decode_request(db, key, ordinal, row, &mut remaining)?;
    let response = read_body(blob(row, 2)?, row.get(3)?, None, None, &mut remaining)?;
    Ok(Some(RawExchange { request, response }))
}

pub(super) fn read_exchange_body(
    db: &Connection,
    key: &[u8],
    owner: &str,
    ordinal: i64,
    part: BodyPart,
) -> Result<Option<RawBody>> {
    let request = matches!(part, BodyPart::Request);
    let mut statement = db.prepare_cached(
        "SELECT CASE WHEN ?4 THEN e.request_frame ELSE e.response_frame END,
                CASE WHEN ?4 THEN e.request_complete ELSE e.response_complete END
         FROM raw_exchanges e JOIN requests r ON r.key = e.request_key
         WHERE e.request_key = ?1 AND r.owner = ?2 AND e.ordinal = ?3",
    )?;
    let mut rows = statement.query(params![key, owner, ordinal, request])?;
    let Some(row) = rows.next()? else {
        return Ok(None);
    };
    let mut remaining = MAX_INGEST_BYTES;
    match part {
        BodyPart::Request => decode_request(db, key, ordinal, row, &mut remaining),
        BodyPart::Response => read_body(blob(row, 0)?, row.get(1)?, None, None, &mut remaining),
    }
}

pub(super) fn read_attempt_request(
    db: &Connection,
    key: &[u8],
    ordinal: i64,
) -> Result<(Event, RawBody)> {
    let mut statement = db.prepare_cached(
        "SELECT e.request_frame, e.request_complete, a.payload -> '$.event'
         FROM raw_exchanges e JOIN attempts a
           ON a.request_key = e.request_key AND a.ordinal = e.ordinal
         WHERE e.request_key = ? AND e.ordinal = ? AND e.request_complete = 1",
    )?;
    let mut rows = statement.query(params![key, ordinal])?;
    let Some(row) = rows.next()? else {
        return Err(Error::Invalid("missing captured attempt request"));
    };
    let mut remaining = MAX_INGEST_BYTES;
    let request = decode_request(db, key, ordinal, row, &mut remaining)?
        .ok_or(Error::Invalid("missing captured attempt body"))?;
    let event = row.get_ref(2)?.as_str().map_err(rusqlite::Error::from)?;
    Ok((serde_json::from_str(event)?, request))
}

fn decode_request(
    db: &Connection,
    key: &[u8],
    ordinal: i64,
    row: &Row<'_>,
    remaining: &mut usize,
) -> Result<Option<RawBody>> {
    let frame = blob(row, 0)?;
    let complete = row.get(1)?;
    match (frame, complete) {
        (_, None) => Ok(None),
        (None, Some(complete)) => repeated_request(db, key, ordinal, complete, remaining),
        (Some(frame), Some(complete)) => read_request_frame(db, key, frame, complete, remaining),
    }
}

fn repeated_request(
    db: &Connection,
    key: &[u8],
    mut ordinal: i64,
    complete: bool,
    remaining: &mut usize,
) -> Result<Option<RawBody>> {
    let mut statement = db.prepare_cached(
        "SELECT request_frame, request_complete FROM raw_exchanges
         WHERE request_key = ? AND ordinal = ?",
    )?;
    // Follow consecutive repeats back to the stored frame and retain the selected completion flag.
    loop {
        ordinal -= 1;
        let mut rows = statement.query(params![key, ordinal])?;
        let row = rows
            .next()?
            .ok_or(Error::Invalid("missing previous raw request body"))?;
        if row.get::<_, Option<bool>>(1)?.is_none() {
            return Err(Error::Invalid("missing previous raw request body"));
        }
        if let Some(frame) = blob(row, 0)? {
            return read_request_frame(db, key, frame, complete, remaining);
        }
    }
}

fn read_request_frame(
    db: &Connection,
    key: &[u8],
    frame: &[u8],
    complete: bool,
    remaining: &mut usize,
) -> Result<Option<RawBody>> {
    let mut gateway = None;
    if frame.first() == Some(&ZSTD_WITH_PREFIX) {
        let mut statement = db.prepare_cached(
            "SELECT request_frame, request_complete FROM raw_exchanges
             WHERE request_key = ? AND ordinal = ?",
        )?;
        let mut rows = statement.query(params![key, REQUEST_ORDINAL])?;
        if let Some(row) = rows.next()? {
            gateway = read_body(blob(row, 0)?, row.get(1)?, None, None, remaining)?;
        }
    }
    read_body(
        Some(frame),
        Some(complete),
        None,
        gateway.as_ref(),
        remaining,
    )
}

fn blob<'row>(row: &'row Row<'_>, index: usize) -> Result<Option<&'row [u8]>> {
    Ok(row
        .get_ref(index)?
        .as_blob_or_null()
        .map_err(rusqlite::Error::from)?)
}

fn read_body(
    frame: Option<&[u8]>,
    complete: Option<bool>,
    previous: Option<&RawBody>,
    gateway: Option<&RawBody>,
    remaining: &mut usize,
) -> Result<Option<RawBody>> {
    let Some(complete) = complete else {
        return Ok(None);
    };
    let bytes = if let Some(frame) = frame {
        decode_frame(frame, gateway, remaining)?
    } else {
        let previous = previous.ok_or(Error::Invalid("missing previous raw request body"))?;
        spend(remaining, previous.bytes.len())?;
        previous.bytes.clone()
    };
    Ok(Some(RawBody { bytes, complete }))
}

fn decode_frame(frame: &[u8], gateway: Option<&RawBody>, remaining: &mut usize) -> Result<Vec<u8>> {
    let Some((&codec, frame)) = frame.split_first() else {
        return Err(Error::Invalid("stored raw body frame"));
    };
    if codec == UNCOMPRESSED {
        spend(remaining, frame.len())?;
        return Ok(frame.to_vec());
    }
    let prefix = match codec {
        ZSTD => None,
        ZSTD_WITH_PREFIX => {
            Some(gateway.ok_or(Error::Invalid("missing gateway raw request body"))?)
        }
        _ => return Err(Error::Invalid("stored raw body frame")),
    };
    let size = zstd::decompressed_size(frame).ok_or(Error::Invalid("stored raw body frame"))?;
    let size = usize::try_from(size).map_err(|_| Error::Limit("stored raw body bytes"))?;
    spend(remaining, size)?;
    let bytes = if let Some(prefix) = prefix {
        let mut decoder = zstd_safe::DCtx::try_create()
            .ok_or_else(|| std::io::Error::other("could not create Zstd decompressor"))?;
        let mut bytes = Vec::with_capacity(size);
        decoder
            .ref_prefix(&prefix.bytes)
            .and_then(|_| decoder.decompress(&mut bytes, frame))
            .map_err(|code| std::io::Error::other(zstd_safe::get_error_name(code)))?;
        bytes
    } else {
        zstd::bulk::decompress(frame, size)?
    };
    if bytes.len() != size {
        return Err(Error::Invalid("stored raw body size"));
    }
    Ok(bytes)
}

fn spend(remaining: &mut usize, size: usize) -> Result<()> {
    *remaining = remaining
        .checked_sub(size)
        .ok_or(Error::Limit("stored raw body bytes"))?;
    Ok(())
}

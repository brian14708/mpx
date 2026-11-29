use std::{
    collections::HashMap,
    io::{BufRead, Read as _, Write},
};

use serde::{Deserialize, Serialize};

use crate::{Bundle, Error, MAX_INGEST_BUNDLES, MAX_INGEST_BYTES, Result, StoreBackend, key_part};

#[derive(Serialize, Deserialize)]
struct Line<T> {
    version: u8,
    bundle: T,
}

const JSONL_VERSION: u8 = 1;
const MAX_JSONL_BYTES: usize = MAX_INGEST_BYTES + b"{\"version\":1,\"bundle\":}\r\n".len();

/// Write one versioned MPX JSON Lines record.
///
/// # Errors
/// Returns an error for invalid input or a failed write.
pub fn write_bundle(writer: &mut impl Write, bundle: &Bundle) -> Result<()> {
    bundle.validate()?;
    let line = Line {
        version: JSONL_VERSION,
        bundle,
    };
    serde_json::to_writer(&mut *writer, &line)?;
    writer.write_all(b"\n")?;
    Ok(())
}

/// Import bounded JSON Lines batches. Previously committed batches survive an error.
///
/// The caller supplies the authorized destination owner.
///
/// # Errors
/// Returns an error for invalid input, a failed read, or a failed commit.
pub async fn import_jsonl(
    store: &dyn StoreBackend,
    owner: &str,
    reader: &mut impl BufRead,
) -> Result<usize> {
    key_part(owner)?;
    let mut batch = Vec::new();
    let mut batch_bytes = 0;
    let mut line = 0;
    let mut first = 1;
    let mut seen = HashMap::new();
    loop {
        let mut raw = Vec::new();
        let length = reader
            .take((MAX_JSONL_BYTES + 1) as u64)
            .read_until(b'\n', &mut raw)?;
        if length == 0 {
            break;
        }
        line += 1;
        if batch.len() == MAX_INGEST_BUNDLES || batch_bytes + length > MAX_INGEST_BYTES {
            finish_import(store, &mut batch, first, &seen).await?;
            seen.clear();
            batch_bytes = 0;
            first = line;
        }
        let bundle = decode_bundle(owner, &raw).map_err(|source| Error::Line {
            line,
            source: Box::new(source),
        })?;
        seen.insert(bundle.request.request_id.clone(), line);
        batch.push(bundle);
        batch_bytes += length;
    }
    finish_import(store, &mut batch, first, &seen).await?;
    Ok(line)
}

fn decode_bundle(owner: &str, raw: &[u8]) -> Result<Bundle> {
    if raw.len() > MAX_JSONL_BYTES {
        return Err(Error::Limit("JSON Lines record"));
    }
    let Line {
        version,
        mut bundle,
    } = serde_json::from_slice::<Line<Bundle>>(raw)?;
    if version != JSONL_VERSION || bundle.request.owner != owner {
        return Err(Error::Invalid("JSON Lines version or owner"));
    }
    bundle.validate()?;
    if bundle.json_size()? > MAX_INGEST_BYTES {
        return Err(Error::Limit("JSON Lines record"));
    }
    Ok(bundle)
}

async fn finish_import(
    store: &dyn StoreBackend,
    batch: &mut Vec<Bundle>,
    first: usize,
    seen: &HashMap<String, usize>,
) -> Result<()> {
    if batch.is_empty() {
        return Ok(());
    }
    store.ingest(std::mem::take(batch)).await.map_err(|source| {
        let line = match &source {
            Error::Conflict(id) => seen.get(id).copied().unwrap_or(first),
            _ => first,
        };
        Error::Line {
            line,
            source: Box::new(source),
        }
    })
}

use super::*;

pub(super) struct Encoded {
    pub(super) codec: &'static str,
    pub(super) original: i64,
    pub(super) data: Vec<u8>,
}

pub(super) fn encode(encoder: &mut zstd::bulk::Compressor<'_>, bytes: Vec<u8>) -> Result<Encoded> {
    let original = sql_size(bytes.len());
    if bytes.len() >= 64 {
        let data = encoder.compress(&bytes)?;
        if data.len() < bytes.len() {
            return Ok(Encoded {
                codec: "zstd",
                original,
                data,
            });
        }
    }
    Ok(Encoded {
        codec: "none",
        original,
        data: bytes,
    })
}

pub(super) fn decode(
    row: &SqliteRow,
    decoder: &mut zstd::bulk::Decompressor<'_>,
) -> Result<Vec<u8>> {
    let size = decoded_size(row.try_get("original_size")?)?;
    if size > MAX_INGEST_BYTES {
        return Err(Error::Limit("blob size"));
    }
    let frame: &[u8] = row.try_get("data")?;
    let bytes = match row.try_get::<&str, _>("compression")? {
        "none" if frame.len() == size => frame.to_vec(),
        "zstd"
            if zstd::decompressed_size(frame) == Some(size as u64)
                && zstd::zstd_safe::find_frame_compressed_size(frame) == Ok(frame.len()) =>
        {
            decoder.decompress(frame, size)?
        }
        _ => return Err(Error::Invalid("invalid blob encoding or size")),
    };
    if bytes.len() != size
        || Sha256::digest(&bytes).as_slice() != row.try_get::<&[u8], _>("sha256")?
    {
        return Err(Error::Invalid("blob integrity mismatch"));
    }
    Ok(bytes)
}

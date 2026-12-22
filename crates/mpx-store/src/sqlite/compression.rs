use super::*;

pub(super) struct Encoded {
    pub(super) codec: &'static str,
    pub(super) original: i64,
    pub(super) data: Vec<u8>,
}

pub(super) fn encoder() -> Result<zstd::bulk::Compressor<'static>> {
    let mut encoder = zstd::bulk::Compressor::new(3)?;
    encoder.include_checksum(true)?;
    Ok(encoder)
}

pub(super) fn decompress(
    decoder: &mut zstd::bulk::Decompressor<'_>,
    frame: &[u8],
    expected: Option<usize>,
) -> Result<Vec<u8>> {
    let size = zstd::decompressed_size(frame)
        .and_then(|n| usize::try_from(n).ok())
        .filter(|&n| n <= MAX_INGEST_BYTES && expected.is_none_or(|e| e == n));
    match size {
        Some(n) if zstd::zstd_safe::find_frame_compressed_size(frame) == Ok(frame.len()) => {
            Ok(decoder.decompress(frame, n)?)
        }
        _ => Err(Error::Invalid("invalid blob encoding or size")),
    }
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
    decode_parts(
        decoder,
        row.try_get("compression")?,
        row.try_get("data")?,
        size,
        row.try_get("sha256")?,
    )
}

pub(super) fn decode_parts(
    decoder: &mut zstd::bulk::Decompressor<'_>,
    compression: &str,
    frame: &[u8],
    size: usize,
    hash: &[u8],
) -> Result<Vec<u8>> {
    let bytes = match compression {
        "none" if frame.len() == size => frame.to_vec(),
        "zstd" => decompress(decoder, frame, Some(size))?,
        _ => return Err(Error::Invalid("invalid blob encoding or size")),
    };
    if bytes.len() != size || Sha256::digest(&bytes).as_slice() != hash {
        return Err(Error::Invalid("blob integrity mismatch"));
    }
    Ok(bytes)
}

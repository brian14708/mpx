mod codec;
mod dialect;

/// Whether the wire format supports explicit prompt-cache breakpoints.
#[must_use]
pub const fn supports_cache_breakpoints(protocol: mpx_model::Protocol) -> bool {
    dialect::CacheDialect::from_protocol(protocol).supports_breakpoints()
}

pub(crate) use codec::{
    CacheEncodeContext, DecodedCache, RejectedCacheFields, SentCacheFields, decode_request_cache,
    encode_request_cache, request_cache_write_hint, requires_cache_sites, unmarked_usage_hints,
    validate_request_cache,
};

#[cfg(test)]
mod tests;

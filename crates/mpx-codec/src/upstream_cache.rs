use std::{
    sync::Mutex,
    time::{Duration, Instant},
};

use hashlink::LinkedHashMap;
use http::Uri;

use crate::prompt_cache::{RejectedCacheFields, SentCacheFields};
use mpx_model::{ApiError, Protocol};

/// The routed destination for learned capabilities and opaque cache fields.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct UpstreamScope {
    /// The protocol used to send the request.
    pub protocol: Protocol,
    /// The selected upstream base URI, including any path prefix.
    pub base_uri: Uri,
    /// A stable account identifier supplied by the host, when available.
    ///
    /// Supply distinct identities when sharing a transcoder across accounts on
    /// the same upstream. Use an identifier from routing rather than credentials.
    pub account_id: Option<String>,
}

// Bind a rejection to the destination that received the field, even if the
// caller has changed the request by the time a response arrives.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub(crate) struct CacheTarget {
    pub(crate) scope: UpstreamScope,
    pub(crate) model: String,
}

#[derive(Debug)]
pub(crate) struct CacheAttempt {
    pub(crate) target: CacheTarget,
    pub(crate) sent: SentCacheFields,
}

impl CacheAttempt {
    pub(crate) fn rejection(&self, error: &ApiError) -> Option<CacheRejection> {
        let fields = self.sent.rejected(error);
        fields.any_rejected().then(|| CacheRejection {
            target: self.target.clone(),
            fields,
        })
    }
}

#[derive(Debug, Clone)]
pub(crate) struct CacheRejection {
    pub(crate) target: CacheTarget,
    fields: RejectedCacheFields,
}

/// Bounded, shared memory of rejected prompt-cache controls.
#[derive(Default)]
pub(crate) struct CacheRejections {
    entries: Mutex<LinkedHashMap<CacheTarget, (Instant, RejectedCacheFields)>>,
}

impl CacheRejections {
    const CAPACITY: usize = 256;
    const TTL: Duration = Duration::from_mins(15);

    pub(crate) fn get(&self, target: &CacheTarget, now: Instant) -> Option<RejectedCacheFields> {
        let mut entries = self.entries.lock().ok()?;
        let (observed, fields) = *entries.to_back(target)?;
        if now.duration_since(observed) >= Self::TTL {
            entries.remove(target);
            return None;
        }
        drop(entries);
        Some(fields)
    }

    pub(crate) fn record(&self, rejection: &CacheRejection, now: Instant) {
        if let Ok(mut entries) = self.entries.lock() {
            let fields = entries
                .get(&rejection.target)
                .filter(|(observed, _)| now.duration_since(*observed) < Self::TTL)
                .map_or(rejection.fields, |(_, previous)| {
                    previous.merge(rejection.fields)
                });
            entries.insert(rejection.target.clone(), (now, fields));
            if entries.len() > Self::CAPACITY {
                entries.pop_front();
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn rejection(model: usize) -> CacheRejection {
        CacheRejection {
            target: CacheTarget {
                scope: UpstreamScope {
                    protocol: Protocol::Messages,
                    base_uri: Uri::from_static("https://relay.test"),
                    account_id: None,
                },
                model: model.to_string(),
            },
            fields: RejectedCacheFields {
                marks: true,
                options: false,
            },
        }
    }

    #[test]
    fn fresh_rejections_merge_and_expired_fields_do_not_return() {
        let cache = CacheRejections::default();
        let start = Instant::now();
        let mut item = rejection(0);
        cache.record(&item, start);
        item.fields = RejectedCacheFields {
            marks: false,
            options: true,
        };
        let update = start + Duration::from_secs(1);
        cache.record(&item, update);
        assert_eq!(
            cache.get(&item.target, update),
            Some(RejectedCacheFields {
                marks: true,
                options: true
            })
        );
        let expiry = update + CacheRejections::TTL;
        cache.record(&item, expiry);
        assert_eq!(cache.get(&item.target, expiry), Some(item.fields));
        assert_eq!(cache.get(&item.target, expiry + CacheRejections::TTL), None);
    }

    #[test]
    fn a_full_cache_evicts_the_least_recently_used_target() {
        let cache = CacheRejections::default();
        let now = Instant::now();
        for model in 0..CacheRejections::CAPACITY {
            cache.record(&rejection(model), now);
        }
        let first = rejection(0);
        assert_eq!(cache.get(&first.target, now), Some(first.fields));
        cache.record(&rejection(CacheRejections::CAPACITY), now);
        assert_eq!(cache.get(&rejection(1).target, now), None);
        assert_eq!(cache.get(&first.target, now), Some(first.fields));
    }
}

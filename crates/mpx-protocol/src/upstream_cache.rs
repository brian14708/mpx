use std::{
    hash::Hash,
    sync::Mutex,
    time::{Duration, Instant},
};

use hashlink::LinkedHashMap;
use http::Uri;

use crate::Protocol;

/// The routed destination for learned capabilities and opaque cache fields.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct UpstreamScope {
    /// The protocol used to send the request.
    pub protocol: Protocol,
    /// The selected upstream base URI, including any path prefix.
    pub base_uri: Uri,
    /// A stable account identifier supplied by the host, when available.
    ///
    /// Supply distinct identities when sharing a translator across accounts on
    /// the same upstream. Use an identifier from routing rather than credentials.
    pub account_id: Option<String>,
}

type Entries<K, V> = LinkedHashMap<(UpstreamScope, K), (Instant, V)>;

#[derive(Debug)]
pub(crate) struct UpstreamCache<K, V> {
    entries: Mutex<Entries<K, V>>,
    capacity: usize,
    ttl: Duration,
}

impl<K: Eq + Hash, V: Copy> UpstreamCache<K, V> {
    pub(crate) fn new(capacity: usize, ttl: Duration) -> Self {
        Self {
            entries: Mutex::new(LinkedHashMap::new()),
            capacity,
            ttl,
        }
    }

    pub(crate) fn get(&self, key: &(UpstreamScope, K), now: Instant) -> Option<V> {
        let mut entries = self.entries.lock().ok()?;
        let (observed, value) = *entries.to_back(key)?;
        let current = if now.duration_since(observed) >= self.ttl {
            entries.remove(key);
            None
        } else {
            Some(value)
        };
        drop(entries);
        current
    }

    pub(crate) fn merge(
        &self,
        key: (UpstreamScope, K),
        value: V,
        now: Instant,
        merge: impl FnOnce(V, V) -> V,
    ) {
        if let Ok(mut entries) = self.entries.lock() {
            let value = entries
                .get(&key)
                .filter(|(observed, _)| now.duration_since(*observed) < self.ttl)
                .map_or(value, |(_, previous)| merge(*previous, value));
            self.write(&mut entries, key, value, now);
        }
    }

    pub(crate) fn insert(&self, key: (UpstreamScope, K), value: V, now: Instant) {
        if let Ok(mut entries) = self.entries.lock() {
            self.write(&mut entries, key, value, now);
        }
    }
    fn write(&self, entries: &mut Entries<K, V>, key: (UpstreamScope, K), value: V, now: Instant) {
        entries.insert(key, (now, value));
        if entries.len() > self.capacity {
            entries.pop_front();
        }
    }
}

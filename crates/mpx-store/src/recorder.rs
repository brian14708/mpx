use std::{
    sync::{
        Arc, Mutex, PoisonError,
        atomic::{AtomicU64, AtomicUsize, Ordering::Relaxed},
        mpsc::{self, Receiver, SyncSender},
    },
    time::{Duration, Instant},
};

use crate::{Bundle, Error, MAX_INGEST_BUNDLES, MAX_INGEST_BYTES, Result, StoreBackend};

/// Limits for the best-effort live capture queue.
#[derive(Debug, Clone, Copy)]
pub struct RecorderConfig {
    /// Maximum queued bundles.
    pub queue_bundles: usize,
    /// Maximum queued and batching bytes.
    pub queue_bytes: usize,
    /// Maximum items per commit.
    pub batch_bundles: usize,
    /// Maximum encoded bytes per commit.
    pub batch_bytes: usize,
    /// How long to wait for more items after the oldest item was admitted.
    pub batch_age: Duration,
}

impl Default for RecorderConfig {
    fn default() -> Self {
        Self {
            queue_bundles: 4096,
            queue_bytes: 2 * MAX_INGEST_BYTES,
            batch_bundles: MAX_INGEST_BUNDLES,
            batch_bytes: MAX_INGEST_BYTES,
            batch_age: Duration::from_millis(100),
        }
    }
}

/// Lifetime counters for a recorder.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct RecorderStats {
    /// Bundles successfully sent to the backend.
    pub committed: u64,
    /// Bundles rejected at admission.
    pub dropped: u64,
    /// Bundles lost to backend write failures.
    pub failed: u64,
}

#[derive(Debug, Default)]
struct Counters {
    committed: AtomicU64,
    dropped: AtomicU64,
    failed: AtomicU64,
    bytes: AtomicUsize,
}

#[derive(Debug)]
struct Item {
    bundle: Bundle,
    bytes: usize,
    queued: Instant,
}

/// A cloneable best-effort capture queue with a background ingestion worker.
#[derive(Debug, Clone)]
pub struct Recorder {
    sender: Arc<Mutex<Option<SyncSender<Item>>>>,
    finished: async_channel::Receiver<()>,
    counters: Arc<Counters>,
    config: RecorderConfig,
}

impl Recorder {
    /// Start the recorder. The backend runs on the dedicated worker.
    ///
    /// # Errors
    /// Returns an error for invalid limits or failed worker startup.
    pub fn new(store: impl StoreBackend + 'static, config: RecorderConfig) -> Result<Self> {
        if config.queue_bundles == 0
            || config.batch_bundles == 0
            || config.batch_bundles > MAX_INGEST_BUNDLES
            || config.batch_bytes == 0
            || config.batch_bytes > MAX_INGEST_BYTES
            || config.queue_bytes < config.batch_bytes
            || config.batch_age.is_zero()
        {
            return Err(Error::Invalid("recorder limits"));
        }
        let runtime = tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .build()?;
        let (send, receive) = mpsc::sync_channel(config.queue_bundles);
        let (done, finished) = async_channel::bounded::<()>(1);
        let counters = Arc::new(Counters::default());
        let worker_counters = Arc::clone(&counters);
        std::thread::Builder::new()
            .name("mpx-store-recorder".to_owned())
            .spawn(move || {
                worker(&receive, config, &worker_counters, |batch| {
                    runtime.block_on(store.ingest(batch))
                });
                done.close();
            })?;
        Ok(Self {
            sender: Arc::new(Mutex::new(Some(send))),
            finished,
            counters,
            config,
        })
    }

    /// Queue a bundle for best-effort capture. Oversized transcripts fall back to metadata.
    #[must_use]
    pub fn try_record(&self, mut bundle: Bundle) -> bool {
        if let Some(call) = &bundle.call {
            bundle.request.call_kind = Some(call.kind);
        }
        let exceeds_batch_limit = |size: &Result<usize>| {
            size.as_ref()
                .is_ok_and(|bytes| *bytes > self.config.batch_bytes)
        };
        // Shed the largest optional payloads, least valuable first, until the bundle fits.
        let omissions: [fn(&mut Bundle) -> bool; 3] = [
            |bundle| {
                bundle.attempts.iter_mut().fold(false, |omitted, attempt| {
                    omit_for_batch_limit(&mut attempt.raw, &mut attempt.raw_omission) | omitted
                })
            },
            |bundle| {
                omit_for_batch_limit(&mut bundle.request.raw, &mut bundle.request.raw_omission)
            },
            |bundle| {
                omit_for_batch_limit(&mut bundle.call, &mut bundle.request.transcript_omission)
            },
        ];
        let mut size = bundle.json_size();
        for omit in omissions {
            if !exceeds_batch_limit(&size) {
                break;
            }
            if omit(&mut bundle) {
                size = bundle.json_size();
            }
        }
        let accepted = size.is_ok_and(|bytes| self.admit(bundle, bytes));
        if !accepted {
            self.counters.dropped.fetch_add(1, Relaxed);
        }
        accepted
    }

    fn admit(&self, bundle: Bundle, bytes: usize) -> bool {
        if bytes > self.config.batch_bytes {
            return false;
        }
        if self
            .counters
            .bytes
            .try_update(Relaxed, Relaxed, |used| {
                used.checked_add(bytes)
                    .filter(|next| *next <= self.config.queue_bytes)
            })
            .is_err()
        {
            return false;
        }
        let sender = self.sender.lock().unwrap_or_else(PoisonError::into_inner);
        if sender.as_ref().is_some_and(|sender| {
            sender
                .try_send(Item {
                    bundle,
                    bytes,
                    queued: Instant::now(),
                })
                .is_ok()
        }) {
            true
        } else {
            self.counters.bytes.fetch_sub(bytes, Relaxed);
            false
        }
    }

    /// Read capture counters.
    #[must_use]
    pub fn stats(&self) -> RecorderStats {
        RecorderStats {
            committed: self.counters.committed.load(Relaxed),
            dropped: self.counters.dropped.load(Relaxed),
            failed: self.counters.failed.load(Relaxed),
        }
    }

    /// Close live admission and drain all already queued writes.
    pub async fn shutdown(&self) -> RecorderStats {
        self.sender
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .take();
        let _ = self.finished.recv().await;
        self.stats()
    }
}

fn omit_for_batch_limit<T>(value: &mut Option<T>, reason: &mut Option<String>) -> bool {
    if value.take().is_none() {
        return false;
    }
    *reason = Some("batch_size_limit".into());
    true
}

fn worker(
    receive: &Receiver<Item>,
    config: RecorderConfig,
    stats: &Counters,
    mut ingest: impl FnMut(Vec<Bundle>) -> Result<()>,
) {
    let mut next = None;
    while let Some(first) = next.take().or_else(|| receive.recv().ok()) {
        let mut bytes = first.bytes;
        let queued = first.queued;
        let mut batch = vec![first.bundle];
        while batch.len() < config.batch_bundles && bytes < config.batch_bytes {
            // A zero timeout still takes queued items without waiting for new ones.
            let remaining = config.batch_age.saturating_sub(queued.elapsed());
            let Ok(item) = receive.recv_timeout(remaining) else {
                break;
            };
            if bytes + item.bytes > config.batch_bytes {
                next = Some(item);
                break;
            }
            bytes += item.bytes;
            batch.push(item.bundle);
        }
        let count = batch.len() as u64;
        let counter = if ingest(batch).is_ok() {
            &stats.committed
        } else {
            &stats.failed
        };
        counter.fetch_add(count, Relaxed);
        stats.bytes.fetch_sub(bytes, Relaxed);
    }
}

#[cfg(test)]
mod tests {
    use std::collections::BTreeMap;

    use super::{Counters, Instant, Item, RecorderConfig, Relaxed, mpsc, worker};
    use mpx_protocol::json::encoded_size;

    use crate::{Bundle, HttpMetadata, Outcome, RequestCompletion, RequestLog, Result};

    #[test]
    fn expired_backlog_still_fills_batches() -> Result<()> {
        let config = RecorderConfig {
            batch_bundles: 2,
            ..RecorderConfig::default()
        };
        let (send, receive) = mpsc::sync_channel(3);
        let queued = Instant::now().checked_sub(config.batch_age).unwrap();
        let stats = Counters::default();
        for id in ["first", "second", "third"] {
            let bundle = Bundle {
                request: RequestLog {
                    call_kind: None,
                    owner: "owner".into(),
                    request_id: id.into(),
                    conversation: None,
                    event: RequestCompletion {
                        started_at: 1,
                        observed_at: 2,
                        duration_ns: 1,
                        time_to_first_token_ns: None,
                        time_per_output_token_ns: None,
                        protocol: None,
                        operation: None,
                        provider: None,
                        model: None,
                        response_model: None,
                        service_tier: None,
                        http: HttpMetadata {
                            status: Some(200),
                            ..Default::default()
                        },
                        outcome: Outcome::Complete,
                        error: None,
                        streaming: false,
                        stream_end: None,
                        usage: mpx_protocol::Usage::default(),
                        cost: None,
                        trace: None,
                        attributes: BTreeMap::new(),
                        extensions: mpx_protocol::Extensions::new(),
                        source: None,
                    },
                    diagnostics: Vec::new(),
                    transcript_omission: None,
                    raw: None,
                    raw_omission: None,
                },
                attempts: Vec::new(),
                call: None,
            };
            let bytes = encoded_size(&bundle)?;
            stats.bytes.fetch_add(bytes, Relaxed);
            send.try_send(Item {
                bundle,
                bytes,
                queued,
            })
            .unwrap();
        }
        drop(send);

        let mut batches = Vec::new();
        worker(&receive, config, &stats, |batch| {
            batches.push(
                batch
                    .into_iter()
                    .map(|bundle| bundle.request.request_id)
                    .collect::<Vec<_>>(),
            );
            Ok(())
        });
        assert_eq!(batches, [vec!["first", "second"], vec!["third"]]);
        assert_eq!(stats.committed.load(Relaxed), 3);
        assert_eq!(stats.bytes.load(Relaxed), 0);
        Ok(())
    }
}

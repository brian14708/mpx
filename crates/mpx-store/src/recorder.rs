use std::{
    sync::{
        Arc, Mutex, PoisonError,
        atomic::{AtomicU64, AtomicUsize, Ordering::Relaxed},
        mpsc::{self, Receiver, SyncSender},
    },
    time::{Duration, Instant},
};

use tokio::sync::watch;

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

impl RecorderConfig {
    /// Check queue bounds, batch limits, and maximum age without starting a worker.
    ///
    /// # Errors
    /// Returns an error for zero or inconsistent limits or a batch larger than
    /// the store can ingest.
    pub const fn validate(&self) -> Result<()> {
        if self.queue_bundles == 0
            || self.batch_bundles == 0
            || self.batch_bundles > MAX_INGEST_BUNDLES
            || self.batch_bytes == 0
            || self.batch_bytes > MAX_INGEST_BYTES
            || self.queue_bytes < self.batch_bytes
            || self.batch_age.is_zero()
        {
            return Err(Error::Invalid("recorder limits"));
        }
        Ok(())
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
    finished: watch::Sender<()>,
    counters: Arc<Counters>,
    config: RecorderConfig,
}

impl Recorder {
    /// Start the recorder. The backend runs on the dedicated worker.
    ///
    /// # Errors
    /// Returns an error for invalid limits or failed worker startup.
    pub fn new(store: impl StoreBackend + 'static, config: RecorderConfig) -> Result<Self> {
        config.validate()?;
        let runtime = tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .build()?;
        Self::start(move |batch| runtime.block_on(store.ingest(batch)), config)
    }

    /// Start a recorder with a synchronous batch writer on its dedicated thread.
    ///
    /// The writer receives owned batches in admission order. Return an error to
    /// count the whole batch as failed. Batches are never retried. As with
    /// [`StoreBackend::ingest`], the writer is responsible for validation.
    ///
    /// ```
    /// use mpx_store::{Bundle, Recorder, RecorderConfig};
    ///
    /// fn queue(write: impl FnMut(Vec<Bundle>) -> mpx_store::Result<()> + Send + 'static)
    ///     -> mpx_store::Result<Recorder>
    /// {
    ///     Recorder::with_sink(write, RecorderConfig::default())
    /// }
    /// ```
    ///
    /// # Errors
    /// Returns an error for invalid limits or failed worker startup.
    pub fn with_sink(
        ingest: impl FnMut(Vec<Bundle>) -> Result<()> + Send + 'static,
        config: RecorderConfig,
    ) -> Result<Self> {
        config.validate()?;
        Self::start(ingest, config)
    }

    fn start(
        ingest: impl FnMut(Vec<Bundle>) -> Result<()> + Send + 'static,
        config: RecorderConfig,
    ) -> Result<Self> {
        let (send, receive) = mpsc::sync_channel(config.queue_bundles);
        let (finished, worker_alive) = watch::channel(());
        let counters = Arc::new(Counters::default());
        let worker_counters = Arc::clone(&counters);
        std::thread::Builder::new()
            .name("mpx-store-recorder".to_owned())
            .spawn(move || {
                worker(&receive, config, &worker_counters, ingest);
                drop(worker_alive);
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
        // The worker holds the only receiver until it finishes draining.
        self.finished.closed().await;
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
    use std::sync::{Arc, Mutex};

    use super::{
        Counters, Duration, Error, Instant, Item, MAX_INGEST_BUNDLES, MAX_INGEST_BYTES, Recorder,
        RecorderConfig, Relaxed, mpsc, worker,
    };
    use mpx_model::json::encoded_size;

    use crate::{
        AttemptLog, Bundle, ConversationKey, Outcome, RawBody, RawExchange, RequestCompletion,
        RequestLog, Result,
    };

    fn config() -> RecorderConfig {
        RecorderConfig {
            queue_bundles: 8,
            batch_bundles: 1,
            batch_age: Duration::from_millis(1),
            ..RecorderConfig::default()
        }
    }

    fn bundle(id: &str) -> Bundle {
        let event = RequestCompletion::new(1, 2, Outcome::Complete);
        let raw = RawExchange {
            request: Some(RawBody {
                bytes: vec![1; 2048],
                complete: true,
            }),
            response: Some(RawBody {
                bytes: vec![2; 2048],
                complete: true,
            }),
        };
        let scope = ConversationKey {
            owner: "owner".into(),
            conversation: "chat".into(),
        };
        let mut request = RequestLog::new("owner", id, event.clone());
        request.conversation = Some(scope);
        request.raw = Some(raw.clone());
        let call = mpx_graph::CallRecord::new(
            id,
            1,
            mpx_model::ModelRequest::new("model", [mpx_model::Message::user("x".repeat(8192))]),
            mpx_model::ModelResponse::text("ok"),
        );
        request.call_kind = Some(call.kind);
        Bundle {
            request,
            attempts: vec![AttemptLog {
                ordinal: 0,
                estimate: None,
                event,
                sent_tier: None,
                cache_write_hint: mpx_model::CacheWriteHint::default(),
                usage_incomplete: false,
                raw: Some(raw),
                raw_omission: None,
            }],
            call: Some(call),
        }
    }

    async fn record(config: RecorderConfig, bundle: Bundle) -> Result<Bundle> {
        let output = Arc::new(Mutex::new(Vec::new()));
        let sink = Arc::clone(&output);
        let recorder = Recorder::with_sink(
            move |batch| {
                sink.lock().unwrap().extend(batch);
                Ok(())
            },
            config,
        )?;
        assert!(recorder.try_record(bundle));
        let stats = recorder.shutdown().await;
        assert_eq!(stats.committed, 1);
        assert_eq!(stats.failed, 0);
        assert_eq!(stats.dropped, 0);
        Ok(output.lock().unwrap().pop().unwrap())
    }

    #[test]
    fn config_rejects_missing_or_overlarge_bounds() {
        let valid = RecorderConfig::default();
        assert!(valid.validate().is_ok());
        for invalid in [
            RecorderConfig {
                queue_bundles: 0,
                ..valid
            },
            RecorderConfig {
                batch_bundles: 0,
                ..valid
            },
            RecorderConfig {
                batch_bundles: MAX_INGEST_BUNDLES + 1,
                ..valid
            },
            RecorderConfig {
                batch_bytes: 0,
                ..valid
            },
            RecorderConfig {
                batch_bytes: MAX_INGEST_BYTES + 1,
                ..valid
            },
            RecorderConfig {
                queue_bytes: valid.batch_bytes - 1,
                ..valid
            },
            RecorderConfig {
                batch_age: Duration::ZERO,
                ..valid
            },
        ] {
            assert!(matches!(
                invalid.validate(),
                Err(Error::Invalid("recorder limits"))
            ));
        }
    }

    #[tokio::test]
    async fn shedding_keeps_the_most_valuable_payload_that_fits() -> Result<()> {
        let mut original = bundle("shed");
        let mut without_attempts = original.clone();
        for attempt in &mut without_attempts.attempts {
            attempt.raw = None;
            attempt.raw_omission = Some("batch_size_limit".into());
        }
        let mut without_raw = without_attempts.clone();
        without_raw.request.raw = None;
        without_raw.request.raw_omission = Some("batch_size_limit".into());
        let mut without_call = without_raw.clone();
        without_call.call = None;
        without_call.request.transcript_omission = Some("batch_size_limit".into());

        let attempt_bytes = without_attempts.json_size()?;
        let request_bytes = without_raw.json_size()?;
        let transcript_bytes = without_call.json_size()?;
        assert!(original.json_size()? > attempt_bytes);
        assert!(attempt_bytes > request_bytes);
        assert!(request_bytes > transcript_bytes);

        let mut limited = config();
        limited.queue_bytes = attempt_bytes;
        limited.batch_bytes = attempt_bytes;
        let retained = record(limited, original.clone()).await?;
        retained.validate()?;
        assert_eq!(
            retained.attempts[0].raw_omission.as_deref(),
            Some("batch_size_limit")
        );
        assert!(retained.attempts[0].raw.is_none());
        assert!(retained.request.raw.is_some());
        assert!(retained.call.is_some());

        limited.queue_bytes = request_bytes;
        limited.batch_bytes = request_bytes;
        let retained = record(limited, original.clone()).await?;
        retained.validate()?;
        assert!(retained.attempts[0].raw.is_none());
        assert!(retained.request.raw.is_none());
        assert_eq!(
            retained.request.raw_omission.as_deref(),
            Some("batch_size_limit")
        );
        assert!(retained.call.is_some());

        limited.queue_bytes = transcript_bytes;
        limited.batch_bytes = transcript_bytes;
        let retained = record(limited, original).await?;
        retained.validate()?;
        assert!(retained.request.raw.is_none());
        assert!(retained.call.is_none());
        assert_eq!(
            retained.request.transcript_omission.as_deref(),
            Some("batch_size_limit")
        );
        Ok(())
    }

    #[tokio::test]
    async fn queue_byte_budget_rejects_and_counts_dropped_bundles() -> Result<()> {
        let mut first = bundle("first");
        let bytes = first.json_size()?;
        let mut limited = config();
        limited.queue_bytes = bytes;
        limited.batch_bytes = bytes;
        let (entered_tx, entered_rx) = mpsc::channel();
        let (release_tx, release_rx) = mpsc::channel();
        let recorder = Recorder::with_sink(
            move |_| {
                entered_tx.send(()).unwrap();
                let _ = release_rx.recv();
                Ok(())
            },
            limited,
        )?;

        assert!(recorder.try_record(first));
        entered_rx.recv().unwrap();
        assert!(!recorder.try_record(bundle("other")));
        assert_eq!(recorder.stats().dropped, 1);
        release_tx.send(()).unwrap();
        let stats = recorder.shutdown().await;
        assert_eq!(stats.committed, 1);
        assert_eq!(stats.dropped, 1);
        Ok(())
    }

    #[tokio::test]
    async fn queue_capacity_rejection_restores_the_byte_budget() -> Result<()> {
        let mut first = bundle("first");
        let bytes = first.json_size()?;
        let mut limited = config();
        limited.queue_bundles = 1;
        limited.queue_bytes = 3 * bytes;
        limited.batch_bytes = bytes;
        let (entered_tx, entered_rx) = mpsc::channel();
        let (release_tx, release_rx) = mpsc::channel();
        let recorder = Recorder::with_sink(
            move |_| {
                entered_tx.send(()).unwrap();
                let _ = release_rx.recv();
                Ok(())
            },
            limited,
        )?;

        assert!(recorder.try_record(first));
        entered_rx.recv().unwrap();
        assert!(recorder.try_record(bundle("later")));
        assert!(!recorder.try_record(bundle("other")));
        assert_eq!(recorder.stats().dropped, 1);
        assert_eq!(recorder.counters.bytes.load(Relaxed), 2 * bytes);
        release_tx.send(()).unwrap();
        drop(release_tx);
        let stats = recorder.shutdown().await;
        assert_eq!(stats.committed, 2);
        assert_eq!(stats.dropped, 1);
        Ok(())
    }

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
            let mut event = RequestCompletion::new(1, 2, Outcome::Complete);
            event.http.status = Some(200);
            let bundle = Bundle::new(RequestLog::new("owner", id, event));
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

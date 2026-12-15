//! A gateway owns one authenticated route, provider credential and client
//! protocol. Grants die with that gateway and are never recovered from logs.
use std::sync::{Arc, Mutex, PoisonError};

use hashlink::LinkedHashSet;
use http::{Request, Response};
use mpx_codec::ModelResponseBody;
use mpx_model::{EnumToken, ModelRequest, Protocol, ResponseId, StopReason, StreamEvent};
use mpx_tower::{ContinuationOrigin, ResponseBody, Upstream, UpstreamIdentity};

#[cfg(test)]
mod tests;

const MAX_ORIGINS: usize = 4096;
const MAX_KEY_BYTES: usize = 4096;

pub(super) struct Registry {
    upstream: Upstream,
    identity: UpstreamIdentity,
    issued: Mutex<LinkedHashSet<(Option<String>, ResponseId)>>,
}

impl Registry {
    pub(super) fn new(client: Protocol, upstream: &Upstream) -> Option<Arc<Self>> {
        if mpx_codec::continuation_id_field(client).is_none() || upstream.protocol != Some(client) {
            return None;
        }
        Some(Arc::new(Self {
            upstream: upstream.clone(),
            // Unique to this credential binding, never derived from a secret.
            identity: UpstreamIdentity(uuid::Uuid::new_v4().to_string()),
            issued: Mutex::default(),
        }))
    }

    pub(super) fn scope(&self) -> &str {
        &self.identity.0
    }

    pub(super) fn prepare(
        self: &Arc<Self>,
        request: &mut Request<ModelRequest>,
    ) -> Option<Pending> {
        request.extensions_mut().remove::<ContinuationOrigin>();
        request.extensions_mut().insert(self.identity.clone());
        let body = request.body();
        if body.protocol != self.upstream.protocol
            || body
                .session_id
                .as_ref()
                .is_some_and(|s| s.len() > MAX_KEY_BYTES)
        {
            return None;
        }
        let session = body.session_id.clone();
        if let Some(id) = &body.previous_response_id
            && id.as_str().len() <= MAX_KEY_BYTES
            && self
                .issued
                .lock()
                .unwrap_or_else(PoisonError::into_inner)
                .contains(&(session.clone(), id.clone()))
        {
            let origin = ContinuationOrigin {
                response_id: id.clone(),
                upstream: self.upstream.clone(),
                identity: self.identity.clone(),
            };
            request.extensions_mut().insert(origin);
        }
        Some(Pending {
            registry: Arc::clone(self),
            session,
        })
    }
}

pub(super) struct Pending {
    registry: Arc<Registry>,
    session: Option<String>,
}

impl Pending {
    fn issue(&self, id: &ResponseId, reason: &EnumToken<StopReason>) {
        if id.is_empty()
            || id.as_str().len() > MAX_KEY_BYTES
            || !matches!(
                reason.value(),
                Some(
                    StopReason::EndTurn
                        | StopReason::ToolUse
                        | StopReason::MaxTokens
                        | StopReason::Refusal(_)
                        | StopReason::StopSequence
                )
            )
        {
            return;
        }
        let mut issued = self
            .registry
            .issued
            .lock()
            .unwrap_or_else(PoisonError::into_inner);
        issued.insert((self.session.clone(), id.clone()));
        if issued.len() > MAX_ORIGINS {
            issued.pop_front();
        }
    }

    // Only observe the final result after Tower retries and automatic
    // continuations. Never drain a stream or retain its content.
    pub(super) fn observe(self, response: &mut Response<ResponseBody>) {
        if !response.status().is_success() {
            return;
        }
        match response.body_mut() {
            ResponseBody::Model(ModelResponseBody::Complete(reply))
                if reply.protocol == self.registry.upstream.protocol =>
            {
                self.issue(&reply.id, &reply.stop_reason);
            }
            ResponseBody::Model(ModelResponseBody::Stream(stream)) => {
                let mut started = false;
                let mut current = None;
                let mut finished = false;
                *stream = std::mem::take(stream).observe(move |item| {
                    if finished {
                        return;
                    }
                    match item {
                        Ok(StreamEvent::MessageStart { id, protocol, .. })
                            if *protocol == self.registry.upstream.protocol && !started =>
                        {
                            started = true;
                            current = (id.as_str().len() <= MAX_KEY_BYTES).then(|| id.clone());
                        }
                        Ok(StreamEvent::ResponseId { id }) if started => {
                            // An oversized update also invalidates the earlier provisional ID.
                            current = (id.as_str().len() <= MAX_KEY_BYTES).then(|| id.clone());
                        }
                        Ok(StreamEvent::MessageStop { stop_reason }) => {
                            finished = true;
                            if let Some(id) = current.take() {
                                self.issue(&id, stop_reason);
                            }
                        }
                        Err(_)
                        | Ok(StreamEvent::Error { .. } | StreamEvent::MessageStart { .. }) => {
                            finished = true;
                        }
                        _ => {}
                    }
                });
            }
            _ => {}
        }
    }
}

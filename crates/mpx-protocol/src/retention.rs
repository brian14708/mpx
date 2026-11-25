use std::{
    collections::{HashMap, VecDeque},
    sync::{Arc, Mutex, MutexGuard, PoisonError},
    time::{SystemTime, UNIX_EPOCH},
};

use crate::{
    ApiError, ApiErrorKind, ClientContext, Message, ModelRequest, ModelResponse, ModelResponseBody,
    Protocol, StopReason, prelude::*,
};

/// Authenticated identity and conversation for retained Responses.
///
/// Insert this extension after authenticating the caller and checking their
/// access to the conversation. Hosts can use a tenant/project/subject tuple as
/// the caller string. The authenticated scope is independent of wire headers.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct ResponseScope {
    caller: String,
    conversation: String,
}

impl ResponseScope {
    /// Creates an authorized scope for one caller and conversation.
    #[must_use]
    pub fn new(caller: impl Into<String>, conversation: impl Into<String>) -> Self {
        Self {
            caller: caller.into(),
            conversation: conversation.into(),
        }
    }

    /// Returns the authenticated caller identifier.
    #[must_use]
    pub fn caller(&self) -> &str {
        &self.caller
    }

    /// Returns the authorized conversation identifier.
    #[must_use]
    pub fn conversation(&self) -> &str {
        &self.conversation
    }

    /// Returns whether both identifiers are nonempty, as required for retention.
    #[must_use]
    pub const fn is_valid(&self) -> bool {
        !self.caller.is_empty() && !self.conversation.is_empty()
    }
}

/// Bounded in-memory retention shared by the ingress instances that use it.
///
/// A host can leave retention disabled, with all provider state managed
/// independently. A retained turn may be replayed within its authenticated scope.
#[derive(Clone)]
pub struct ResponsesStore {
    state: Arc<Mutex<State>>,
    max_entries: usize,
    max_bytes: usize,
    epoch: u128,
}

impl std::fmt::Debug for ResponsesStore {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter
            .debug_struct("ResponsesStore")
            .field("max_entries", &self.max_entries)
            .field("max_bytes", &self.max_bytes)
            .finish_non_exhaustive()
    }
}

#[derive(Debug, Default)]
struct State {
    entries: HashMap<String, Entry>,
    order: VecDeque<String>,
    bytes: usize,
    sequence: u64,
}

#[derive(Debug)]
struct Entry {
    scope: ResponseScope,
    turn: Arc<RetainedTurn>,
    bytes: usize,
}

#[derive(Debug)]
pub(crate) struct RetainedTurn {
    pub(crate) history: Vec<Message>,
    pub(crate) response: ModelResponse,
}

impl ResponsesStore {
    /// Sets the maximum entry count and serialized storage size.
    #[must_use]
    pub fn new(max_entries: usize, max_bytes: usize) -> Self {
        Self {
            state: Arc::default(),
            max_entries,
            max_bytes,
            epoch: SystemTime::now()
                .duration_since(UNIX_EPOCH)
                .unwrap_or_default()
                .as_nanos(),
        }
    }

    fn state(&self) -> MutexGuard<'_, State> {
        self.state.lock().unwrap_or_else(PoisonError::into_inner)
    }

    fn next_id(&self) -> String {
        let mut state = self.state();
        state.sequence = state.sequence.wrapping_add(1);
        let sequence = state.sequence;
        drop(state);
        format!("resp_mpx_{:x}_{sequence:x}", self.epoch)
    }

    pub(crate) fn get(&self, scope: &ResponseScope, id: &str) -> Option<Arc<RetainedTurn>> {
        let state = self.state();
        let entry = state.entries.get(id)?;
        let turn = (entry.scope == *scope).then(|| Arc::clone(&entry.turn));
        drop(state);
        turn
    }

    pub(crate) fn delete(&self, scope: &ResponseScope, id: &str) -> bool {
        let mut state = self.state();
        let Some(bytes) = state
            .entries
            .get(id)
            .filter(|entry| entry.scope == *scope)
            .map(|entry| entry.bytes)
        else {
            return false;
        };
        state.entries.remove(id);
        state.bytes -= bytes;
        state.order.retain(|previous| previous != id);
        true
    }

    fn put(&self, scope: ResponseScope, mut history: Vec<Message>, response: ModelResponse) {
        if self.max_entries == 0
            || !matches!(
                response.stop_reason,
                StopReason::EndTurn | StopReason::ToolUse | StopReason::StopSequence
            )
        {
            return;
        }
        let mut output = response.to_message();
        // ModelResponse-level fields describe the response, not its message.
        output.extra = None;
        neutral_history(std::slice::from_mut(&mut output));
        if !output.content.is_empty() {
            history.push(output);
        }
        let Ok(bytes) =
            crate::sse::serialized_size(&(&scope.caller, &scope.conversation, &history, &response))
        else {
            return;
        };
        if bytes > self.max_bytes {
            return;
        }
        let mut state = self.state();
        while state.entries.len() >= self.max_entries || state.bytes > self.max_bytes - bytes {
            let Some(first) = state.order.pop_front() else {
                return;
            };
            if let Some(entry) = state.entries.remove(&first) {
                state.bytes -= entry.bytes;
            }
        }
        let id = response.id.clone();
        state.bytes += bytes;
        state.order.push_back(id.clone());
        state.entries.insert(
            id,
            Entry {
                scope,
                bytes,
                turn: Arc::new(RetainedTurn { history, response }),
            },
        );
    }
}

fn replay(request: &mut ModelRequest, turn: &RetainedTurn) {
    let mut history = turn.history.clone();
    history.append(&mut request.messages);
    request.messages = history;
    request.continuation = None;
}

pub(crate) fn retained_history(request: &ModelRequest) -> Vec<Message> {
    let mut history = request.messages.clone();
    neutral_history(&mut history);
    history
}

/// Prepares turns for replay.
///
/// Items are kept as the provider wrote them, reasoning seals, native items,
/// and item IDs included, as a client replaying its own history would send
/// them; a provider may refuse a tool loop whose signed reasoning is gone.
/// Only internal adapter bookkeeping is removed.
fn neutral_history(messages: &mut [Message]) {
    for message in messages {
        for block in &mut message.content {
            block.visit_mut(&mut |block| {
                if let Some(extra) = block.extra_mut() {
                    extra.fields.retain(|key, _| !key.starts_with("_mpx_"));
                }
            });
        }
    }
}

/// A prepared Responses turn that can retain its normalized reply.
#[derive(Debug)]
pub struct ResponseRetention {
    store: ResponsesStore,
    scope: ResponseScope,
    history: Vec<Message>,
}

impl ResponsesStore {
    /// Replays a previous turn in the request's authenticated scope and prepares retention.
    ///
    /// Set `has_provider_origin` when the gateway has attached a provider resource
    /// for its upstream service to validate. If the previous turn is absent from
    /// the store, the gateway can then forward the continuation to that provider.
    pub fn prepare_turn(
        &self,
        client: &ClientContext,
        request: &mut http::Request<ModelRequest>,
        has_provider_origin: bool,
    ) -> Result<Option<ResponseRetention>, ApiError> {
        if client.endpoint().protocol() != Protocol::Responses || client.endpoint().is_native() {
            return Ok(None);
        }
        let Some(scope) = request
            .extensions()
            .get::<ResponseScope>()
            .filter(|scope| scope.is_valid())
            .cloned()
        else {
            return Ok(None);
        };
        // A socket keeps its conversation for the connection whatever a turn
        // says of storage: Codex says store false on every socket turn.
        let socket = request
            .extensions()
            .get::<crate::openai_responses::SocketTurn>()
            .is_some();
        let body = request.body_mut();
        let keep = socket
            || body
                .continuation
                .as_ref()
                .and_then(|continuation| continuation.store)
                .or_else(|| {
                    body.extra
                        .as_ref()
                        .and_then(|extra| extra.fields.get("store"))
                        .and_then(serde_json::Value::as_bool)
                })
                != Some(false);
        if let Some(continuation) = body.continuation.as_ref() {
            let previous = continuation.previous_response_id.as_str().to_owned();
            if let Some(turn) = self.get(&scope, &previous) {
                replay(body, &turn);
                request.context_mut().disable_replay();
            } else {
                if has_provider_origin {
                    // The provider owns the prior turns. Keep returning provider IDs
                    // so a later native continuation sees the same conversation.
                    return Ok(None);
                }
                let mut error = ApiError::new(
                    ApiErrorKind::InvalidRequest,
                    format!("Previous response with id '{previous}' not found."),
                )
                .with_code(Some("previous_response_not_found"));
                error.param = Some("previous_response_id".to_owned());
                return Err(error);
            }
        }
        Ok(keep.then(|| ResponseRetention {
            store: self.clone(),
            scope,
            history: retained_history(request.body()),
        }))
    }
}

impl ResponseRetention {
    /// Assigns a retained ID and stores a complete reply or a fully consumed stream.
    #[must_use]
    pub fn retain(
        self,
        mut response: http::Response<ModelResponseBody>,
    ) -> http::Response<ModelResponseBody> {
        if matches!(
            response.body(),
            ModelResponseBody::Complete(_) | ModelResponseBody::Stream(_)
        ) {
            response.disable_replay();
            response = response.map(|body| self.wrap(body));
        }
        response
    }

    fn wrap(self, body: ModelResponseBody) -> ModelResponseBody {
        match body {
            ModelResponseBody::Complete(mut response) => {
                response.id = self.store.next_id();
                self.store.put(self.scope, self.history, response.clone());
                ModelResponseBody::Complete(response)
            }
            ModelResponseBody::Stream(mut events) => ModelResponseBody::Stream(
                crate::EventStream::from_stream(async_stream::try_stream! {
                    use futures_util::TryStreamExt as _;
                    let id = self.store.next_id();
                    let mut accumulator = Some(crate::ResponseAccumulator::new());
                    let mut bytes = 0_usize;
                    while let Some(mut event) = events.try_next().await? {
                        if let crate::StreamEvent::MessageStart { id: response_id, .. } = &mut event {
                            response_id.clone_from(&id);
                        }
                        if accumulator.is_some() {
                            bytes = bytes.saturating_add(crate::sse::serialized_size(&event)?);
                            if bytes > self.store.max_bytes {
                                accumulator = None;
                            }
                        }
                        if let Some(current) = &mut accumulator {
                            current.push_ref(&event);
                        }
                        if matches!(event, crate::StreamEvent::MessageStop { .. }) && let Some(current) = accumulator.take() {
                            let mut response = current.finish();
                            response.id.clone_from(&id);
                            self.store.put(self.scope, self.history, response);
                            yield event;
                            break;
                        }
                        yield event;
                    }
                }),
            ),
            other => other,
        }
    }
}

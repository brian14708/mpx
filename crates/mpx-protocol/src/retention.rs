use std::{
    sync::{Arc, Mutex, MutexGuard, PoisonError},
    time::{SystemTime, UNIX_EPOCH},
};

use hashlink::LinkedHashMap;

use crate::{
    ApiError, ApiErrorKind, ClientContext, Message, ModelRequest, ModelResponse, ModelResponseBody,
    Operation, PromptBoundary, Protocol, StopReason, StreamEvent, prelude::*,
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
    entries: LinkedHashMap<String, Entry>,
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
    ///
    /// A stream's retention accumulator also uses `max_bytes` as a separate
    /// budget for the serialized normalized events it processes.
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
        true
    }

    fn put(
        &self,
        scope: ResponseScope,
        mut history: Vec<Message>,
        response: ModelResponse,
    ) -> Result<(), ApiError> {
        if self.max_entries == 0 {
            return Err(ApiError::new(
                ApiErrorKind::Internal,
                "cannot retain response: the store has no entry capacity",
            ));
        }
        let mut output = response.to_message();
        // ModelResponse-level fields describe the response, not its message.
        output.extra = None;
        neutral_history(std::slice::from_mut(&mut output));
        if !output.content.is_empty() {
            history.push(output);
        }
        let bytes =
            crate::sse::serialized_size(&(&scope.caller, &scope.conversation, &history, &response))
                .map_err(|error| error.to_api_error())?;
        let Some(remaining) = self.max_bytes.checked_sub(bytes) else {
            return Err(retention_limit_error(format!(
                "stored turn exceeds the {}-byte storage limit",
                self.max_bytes
            )));
        };
        let mut state = self.state();
        while state.entries.len() >= self.max_entries || state.bytes > remaining {
            let Some((_, entry)) = state.entries.pop_front() else {
                return Err(ApiError::new(
                    ApiErrorKind::Internal,
                    "cannot retain response: the store eviction order is empty",
                ));
            };
            state.bytes -= entry.bytes;
        }
        let id = response.id.clone();
        state.bytes += bytes;
        state.entries.insert(
            id,
            Entry {
                scope,
                bytes,
                turn: Arc::new(RetainedTurn { history, response }),
            },
        );
        drop(state);
        Ok(())
    }
}

fn replay(request: &mut ModelRequest, turn: &RetainedTurn) {
    let mut history = turn.history.clone();
    PromptBoundary::edit_request_with_history(request, history.len(), |request| {
        history.append(&mut request.messages);
        request.messages = history;
        if let Some(store) = request
            .continuation
            .take()
            .and_then(|continuation| continuation.store)
        {
            request
                .extra
                .get_or_insert_with(|| crate::Extra::new(Protocol::Responses))
                .fields
                .insert("store".into(), serde_json::Value::Bool(store));
        }
    });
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
    /// Whether this endpoint can replay or retain a translated Responses turn.
    #[must_use]
    pub fn supports_turn(endpoint: &crate::Endpoint) -> bool {
        endpoint.protocol() == Protocol::Responses
            && !endpoint.is_native()
            && matches!(endpoint.operation(), Operation::Generate)
    }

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
        if !Self::supports_turn(client.endpoint()) {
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
    /// Stores eligible complete replies and commits streamed replies at their terminal event.
    ///
    /// Admission failures are returned as API errors. A live stream uses a
    /// provisional ID and reports a failed terminal event if retention fails.
    #[must_use]
    pub fn retain(
        self,
        mut response: http::Response<ModelResponseBody>,
    ) -> http::Response<ModelResponseBody> {
        let retainable = match response.body() {
            ModelResponseBody::Complete(reply) => eligible_stop(&reply.stop_reason),
            ModelResponseBody::Stream(_) => true,
            _ => false,
        };
        if retainable {
            response.disable_replay();
            return response.map(|body| self.wrap(body));
        }
        response
    }

    fn wrap(self, body: ModelResponseBody) -> ModelResponseBody {
        match body {
            ModelResponseBody::Complete(mut reply) => {
                reply.id = self.store.next_id();
                match self.store.put(self.scope, self.history, reply.clone()) {
                    Ok(()) => ModelResponseBody::Complete(reply),
                    Err(error) => ModelResponseBody::Error(error),
                }
            }
            ModelResponseBody::Stream(events) => {
                ModelResponseBody::Stream(self.wrap_stream(events))
            }
            other => other,
        }
    }

    fn wrap_stream(self, mut events: crate::EventStream) -> crate::EventStream {
        use futures_util::StreamExt as _;

        crate::EventStream::from_stream(async_stream::stream! {
            let id = self.store.next_id();
            let mut accumulator = Ok(crate::ResponseAccumulator::new());
            let mut bytes = 0_usize;
            let mut started = false;
            while let Some(event) = events.next().await {
                let mut event = match event {
                    Ok(event) => event,
                    Err(error) => StreamEvent::Error { error: error.to_api_error() },
                };
                match &mut event {
                    StreamEvent::MessageStart { id: response_id, .. } => {
                        started = true;
                        response_id.clone_from(&id);
                    }
                    StreamEvent::ResponseId { id: response_id } => response_id.clone_from(&id),
                    StreamEvent::Error { .. } => {
                        yield Ok(event);
                        return;
                    }
                    _ => {}
                }
                if accumulator.is_ok() {
                    match crate::sse::serialized_size(&event) {
                        Ok(size) => {
                            bytes = bytes.saturating_add(size);
                            if bytes > self.store.max_bytes {
                                accumulator = Err(retention_limit_error(format!(
                                    "stream exceeds the {}-byte retention accumulation limit",
                                    self.store.max_bytes
                                )));
                            }
                        }
                        Err(error) => accumulator = Err(error.to_api_error()),
                    }
                }
                if let Ok(current) = &mut accumulator {
                    current.push_ref(&event);
                }
                if let StreamEvent::MessageStop { stop_reason } = &event {
                    let result = if !started {
                        Err(ApiError::new(
                            ApiErrorKind::BadResponse,
                            "cannot retain response: upstream stream did not start a response",
                        ))
                    } else if eligible_stop(stop_reason) {
                        accumulator.and_then(|current| {
                            let mut reply = current.finish();
                            reply.id = id;
                            self.store.put(self.scope, self.history, reply)
                        })
                    } else {
                        Err(ApiError::new(
                            ApiErrorKind::BadResponse,
                            "cannot retain response: upstream did not finish with a replayable stop reason",
                        ))
                    };
                    yield Ok(result.map_or_else(|error| StreamEvent::Error { error }, |()| event));
                    return;
                }
                yield Ok(event);
            }
            yield Ok(StreamEvent::Error { error: ApiError::new(
                ApiErrorKind::Interrupted,
                "cannot retain response: upstream stream ended without a terminal event",
            ) });
        })
    }
}

const fn eligible_stop(reason: &StopReason) -> bool {
    matches!(
        reason,
        StopReason::EndTurn
            | StopReason::ToolUse
            | StopReason::StopSequence
            | StopReason::MaxTokens
    )
}

fn retention_limit_error(reason: String) -> ApiError {
    ApiError::new(
        ApiErrorKind::BodyTooLarge,
        format!("cannot retain response: {reason}"),
    )
    .with_code(Some("response_retention_limit_exceeded"))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{
        Breakpoint, ContentBlock, Continuation, PromptCache, PromptGap, ResponseId, Role, Tool,
    };

    #[test]
    fn replay_keeps_tool_and_instruction_gaps_and_shifts_message_gaps() {
        let mut request = ModelRequest {
            tools: vec![Tool::function(
                "lookup",
                "Look up a value",
                serde_json::json!({"type":"object"}),
            )],
            instructions: vec![ContentBlock::text("instructions")],
            messages: vec![Message::text(Role::User, "next")],
            continuation: Some(Continuation {
                previous_response_id: ResponseId::new("resp_old"),
                store: Some(false),
            }),
            ..ModelRequest::default()
        };
        let gaps = [
            PromptGap::Tool(0),
            PromptGap::Instruction(0),
            PromptGap::Message(0),
        ];
        request.prompt_cache = Some(PromptCache {
            automatic: None,
            breakpoints: gaps
                .into_iter()
                .map(|gap| Breakpoint {
                    after: PromptBoundary::bind(&request, gap).unwrap(),
                    lifetime: None,
                })
                .collect(),
        });
        let turn = RetainedTurn {
            history: vec![
                Message::text(Role::User, "earlier"),
                Message::text(Role::Assistant, "answer"),
            ],
            response: ModelResponse::default(),
        };

        replay(&mut request, &turn);

        let marks = &request.prompt_cache.as_ref().unwrap().breakpoints;
        assert_eq!(
            marks
                .iter()
                .map(|mark| mark.after.gap())
                .collect::<Vec<_>>(),
            [
                PromptGap::Tool(0),
                PromptGap::Instruction(0),
                PromptGap::Message(2)
            ]
        );
        assert!(marks.iter().all(|mark| mark.after.matches(&request)));
        assert!(request.continuation.is_none());
        assert_eq!(request.extra.as_ref().unwrap().fields["store"], false);
    }
}

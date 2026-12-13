use mpx_protocol::Message;

use crate::{
    CallKind, CallRecord, ThreadMetadata, ThreadRole,
    agents::{Builtin, unique},
};

/// Request facts supplied by a built-in classifier.
#[derive(Debug, Default)]
pub(crate) struct Classification {
    /// The call belongs to this client.
    pub(crate) recognized: bool,
    /// Purpose, when the classifier can determine one.
    pub(crate) kind: Option<CallKind>,
    /// Purpose inferred from the request when stronger evidence supplies no kind.
    pub(crate) inferred_kind: Option<CallKind>,
    /// Reported thread information with client-local IDs.
    pub(crate) thread: Option<ThreadMetadata>,
}

/// Capture-ready facts with qualified thread IDs and the selected client namespace.
#[derive(Debug, Default)]
pub(crate) struct ClassifiedCall {
    /// Reported thread membership in the session.
    pub(crate) thread: Option<ThreadMetadata>,
    /// Reported or inferred call purpose.
    pub(crate) kind: Option<CallKind>,
    /// Client namespace selected by the automatic classifier.
    pub(crate) agent: Option<&'static str>,
}

/// Classify a capture using the available request headers and messages.
///
/// Replace the supplied call's classification fields with the detected metadata.
/// Returns the detected kind, including when capture has no call record.
#[must_use]
pub fn classify_call(
    session: &str,
    headers: &[(&str, &str)],
    call: Option<&mut CallRecord>,
) -> Option<CallKind> {
    let messages = call
        .as_deref()
        .map_or(&[][..], |call| call.request.messages.as_slice());
    let first_message = messages
        .iter()
        .find(|message| message.is_request_instruction())
        .or_else(|| messages.first());
    let last_message = messages
        .iter()
        .rev()
        .find(|message| !message.is_request_instruction());
    let candidates = Builtin::ALL.map(|client| {
        (
            client.namespace(),
            client.classify(session, headers, first_message, last_message),
        )
    });
    let classified = select(&candidates);
    if let Some(call) = call {
        call.kind = classified.kind.unwrap_or_default();
        call.thread = classified.thread;
        call.agent = classified.agent.map(str::to_owned);
    }
    classified.kind
}

/// Fallback classification for a stored call record without HTTP headers.
pub(crate) fn classify_record(
    call: &CallRecord,
    first_message: Option<&Message>,
    last_message: Option<&Message>,
) -> ClassifiedCall {
    let known = call
        .agent
        .as_deref()
        .or_else(|| {
            call.thread
                .as_ref()?
                .id
                .split_once(':')
                .map(|(namespace, _)| namespace)
        })
        .or_else(|| {
            Builtin::observed_client(None, call.user_agent.as_deref()).map(Builtin::namespace)
        });
    let user_agent = call.user_agent.as_deref();
    let candidates = Builtin::ALL.map(|client| {
        let facts = if known.is_none_or(|id| id == client.namespace()) {
            client.classify_stored(user_agent, first_message, last_message)
        } else {
            Classification::default()
        };
        (client.namespace(), facts)
    });
    select(&candidates)
}

fn select(candidates: &[(&'static str, Classification)]) -> ClassifiedCall {
    let known = unique(
        candidates
            .iter()
            .filter(|(_, facts)| facts.recognized)
            .map(|(namespace, _)| *namespace),
    );
    let explicit = candidates
        .iter()
        .filter(|(_, facts)| facts.kind.is_some() || facts.thread.is_some());
    let explicit_count = explicit.clone().count();
    let selected = match explicit_count {
        0 => known.map_or_else(
            || {
                unique(
                    candidates
                        .iter()
                        .filter(|(_, facts)| facts.inferred_kind.is_some()),
                )
            },
            |namespace| candidates.iter().find(|(id, _)| *id == namespace),
        ),
        1 => explicit.clone().next(),
        _ => known.and_then(|namespace| explicit.clone().find(|(id, _)| *id == namespace)),
    };
    selected.map_or_else(ClassifiedCall::default, |(namespace, facts)| {
        qualified_classification(namespace, facts)
    })
}

fn qualified_classification(
    namespace: &'static str,
    classification: &Classification,
) -> ClassifiedCall {
    ClassifiedCall {
        thread: classification.thread.clone().and_then(|mut thread| {
            thread.validate().ok()?;
            thread.id = format!("{namespace}:{}", thread.id);
            if let ThreadRole::Delegated { parent } = &mut thread.role {
                *parent = format!("{namespace}:{parent}");
            }
            Some(thread)
        }),
        kind: classification.kind.or(classification.inferred_kind),
        agent: Some(namespace),
    }
}

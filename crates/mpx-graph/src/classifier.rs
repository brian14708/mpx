use mpx_protocol::Message;

use crate::{
    CallKind, CallRecord, ThreadMetadata,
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
    let classified = classify(
        session,
        headers,
        call.as_deref()
            .and_then(|call| call.request.messages.last()),
        None,
    );
    if let Some(call) = call {
        call.kind = classified.kind.unwrap_or_default();
        call.thread = classified.thread;
        call.agent = classified.agent.map(str::to_owned);
    }
    classified.kind
}

pub(crate) fn classify_record(
    session: &str,
    call: &CallRecord,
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
    let headers = call
        .user_agent
        .as_deref()
        .map(|user_agent| [("user-agent", user_agent)]);
    classify(
        session,
        headers.as_ref().map_or(&[], |headers| headers.as_slice()),
        last_message,
        known,
    )
}

fn classify(
    session: &str,
    headers: &[(&str, &str)],
    last_message: Option<&Message>,
    known: Option<&str>,
) -> ClassifiedCall {
    let candidates: Vec<_> = Builtin::eligible(known)
        .map(|client| {
            (
                client.namespace(),
                client.classify(session, headers, last_message),
            )
        })
        .collect();
    select(&candidates)
}

fn select(candidates: &[(&'static str, Classification)]) -> ClassifiedCall {
    let known = unique(
        candidates
            .iter()
            .filter(|(_, facts)| facts.recognized)
            .map(|(namespace, _)| *namespace),
    );
    let mut explicit = candidates
        .iter()
        .filter(|(_, facts)| facts.kind.is_some() || facts.thread.is_some());
    let selected = match explicit.next() {
        None => None,
        Some(first) => match explicit.next() {
            None => Some(first),
            Some(second) => {
                let Some(found) = [first, second]
                    .into_iter()
                    .chain(explicit)
                    .find(|(namespace, _)| Some(*namespace) == known)
                else {
                    return ClassifiedCall::default();
                };
                Some(found)
            }
        },
    };
    let selected = selected.or_else(|| {
        known.map_or_else(
            || {
                unique(
                    candidates
                        .iter()
                        .filter(|(_, facts)| facts.inferred_kind.is_some()),
                )
            },
            |namespace| candidates.iter().find(|(id, _)| *id == namespace),
        )
    });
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
            thread.parent_thread_id = thread
                .parent_thread_id
                .map(|id| format!("{namespace}:{id}"));
            Some(thread)
        }),
        kind: classification.kind.or(classification.inferred_kind),
        agent: Some(namespace),
    }
}

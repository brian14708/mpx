use std::collections::{BTreeMap, HashMap};

use mpx_store::{CallHeader, ConversationKey, HttpHeader, Sqlite};
use serde::Deserialize;

use super::{Entry, entries};

const TURN_METADATA: &str = "x-codex-turn-metadata";
const PARENT_THREAD: &str = "x-codex-parent-thread-id";

#[derive(Deserialize)]
struct TurnMetadata {
    thread_id: String,
    thread_source: ThreadSource,
    agent_name: Option<String>,
}

#[derive(Deserialize)]
#[serde(rename_all = "snake_case")]
enum ThreadSource {
    User,
    Subagent,
}

struct Thread<'a, 'h> {
    latest: &'a CallHeader,
    parent: Option<&'h str>,
    name: Option<String>,
}

pub(in crate::trace::web::transcript) async fn request_headers(
    store: &Sqlite,
    key: &ConversationKey,
) -> mpx_store::Result<BTreeMap<String, Vec<HttpHeader>>> {
    store
        .conversation_request_headers(key, &[TURN_METADATA, PARENT_THREAD])
        .await
}

pub(super) fn selection<'a>(
    key: &ConversationKey,
    calls: impl Iterator<Item = &'a CallHeader>,
    headers: &BTreeMap<String, Vec<HttpHeader>>,
    requested: Option<&'a CallHeader>,
) -> Option<(&'a CallHeader, Vec<Entry>)> {
    let mut threads = HashMap::<String, Thread<'_, '_>>::new();
    let mut requested_thread = None;
    for call in calls {
        let Some((thread_id, thread)) = headers
            .get(&call.id)
            .and_then(|headers| thread(call, headers))
        else {
            continue;
        };
        if requested.is_some_and(|requested| requested.id == call.id) {
            requested_thread = Some(thread_id.clone());
        }
        if let Some(current) = threads.get_mut(&thread_id) {
            if (call.sequence, &call.id) > (current.latest.sequence, &current.latest.id) {
                *current = thread;
            }
        } else {
            threads.insert(thread_id, thread);
        }
    }
    let (main_id, main) = threads
        .iter()
        .filter(|(_, thread)| thread.parent.is_none())
        .max_by_key(|(id, thread)| {
            (
                *id == &key.conversation,
                thread.latest.sequence,
                &thread.latest.id,
            )
        })?;
    let selected = requested.unwrap_or(main.latest);
    let mut children: Vec<_> = threads
        .iter()
        .filter(|(_, thread)| has_ancestor(&threads, thread.parent, main_id))
        .map(|(id, thread)| {
            (
                id.as_str(),
                thread.name.as_deref().unwrap_or("Subagent"),
                thread.latest,
            )
        })
        .collect();
    if children.is_empty() {
        return Some((selected, Vec::new()));
    }
    children.sort_unstable_by_key(|&(id, label, _)| (label, id));
    let agents =
        std::iter::once((main_id.as_str(), "Main conversation", main.latest)).chain(children);
    let active = requested.map_or(Some(main_id.as_str()), |_| requested_thread.as_deref());
    Some((selected, entries(key, agents, selected, active)))
}

fn thread<'a, 'h>(
    call: &'a CallHeader,
    headers: &'h [HttpHeader],
) -> Option<(String, Thread<'a, 'h>)> {
    let metadata: TurnMetadata = serde_json::from_str(header(headers, TURN_METADATA)?).ok()?;
    let parent = match metadata.thread_source {
        ThreadSource::User => None,
        ThreadSource::Subagent => {
            Some(header(headers, PARENT_THREAD).filter(|parent| *parent != metadata.thread_id)?)
        }
    };
    let name = metadata.agent_name.filter(|name| !name.trim().is_empty());
    (!metadata.thread_id.is_empty()).then_some((
        metadata.thread_id,
        Thread {
            latest: call,
            parent,
            name,
        },
    ))
}

fn has_ancestor<'h>(
    threads: &HashMap<String, Thread<'_, 'h>>,
    mut parent: Option<&'h str>,
    ancestor: &str,
) -> bool {
    for _ in 0..threads.len() {
        let Some(id) = parent else { break };
        if id == ancestor {
            return true;
        }
        parent = threads.get(id).and_then(|thread| thread.parent);
    }
    false
}

fn header<'a>(headers: &'a [HttpHeader], name: &str) -> Option<&'a str> {
    let mut values = headers
        .iter()
        .filter(|header| header.name.eq_ignore_ascii_case(name))
        .map(|header| header.value.trim());
    let value = values.next().filter(|value| !value.is_empty())?;
    values.all(|other| other == value).then_some(value)
}

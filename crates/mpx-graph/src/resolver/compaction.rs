use std::collections::{BTreeMap, HashMap};

use mpx_protocol::{ContentBlock, Message, NativeCompaction, Protocol, Role};

use crate::{
    CallKind, Compaction, Locator, ObservedCall, ObservedMessageNode,
    agents::{
        Builtin,
        builtin::{self, Prompt, Summary},
        unique, user_text,
    },
};

use super::{parents::inherit_agent_ids, replay::PathNode};

#[derive(Clone, Copy)]
pub(crate) struct Replacement<E> {
    message_index: usize,
    block: usize,
    context_end: usize,
    evidence: E,
}

#[derive(Clone, Copy)]
pub(crate) enum Evidence<'a, T> {
    Client(T),
    Provider(&'a ContentBlock),
}

// A shared message path can be submitted by calls from different clients.
// Select the interpretation once the client of the consuming call is known.
pub(crate) type Marker<'a> = Replacement<Evidence<'a, &'a str>>;

pub(crate) fn replacement<'a>(
    previous: Option<Marker<'a>>,
    message: &'a Message,
    message_index: usize,
) -> Option<Marker<'a>> {
    if message.is_request_instruction() {
        return previous;
    }
    let evidence = message
        .content
        .iter()
        .enumerate()
        .rev()
        .find_map(|(index, block)| {
            block
                .native_compaction()
                .map(|_| (index, Evidence::Provider(block)))
        })
        .or_else(|| {
            let text = user_text(message)?;
            builtin::ALL
                .into_iter()
                .any(|client| summary_body(client, text, message_index).is_some())
                .then_some((0, Evidence::Client(text)))
        });
    evidence
        .map(|(block, evidence)| Replacement {
            message_index,
            block,
            context_end: message_index,
            evidence,
        })
        .or_else(|| {
            let mut replacement = previous?;
            if message_index == replacement.context_end + 1 && retained_context(message) {
                replacement.context_end = message_index;
            }
            Some(replacement)
        })
}

fn retained_context(message: &Message) -> bool {
    matches!(message.role.value(), Some(Role::Assistant | Role::System))
        && !message.content.is_empty()
        && message.content.iter().all(|block| {
            matches!(
                block,
                ContentBlock::Text { .. }
                    | ContentBlock::Json { .. }
                    | ContentBlock::Refusal { .. }
                    | ContentBlock::Image { .. }
                    | ContentBlock::Audio { .. }
            )
        })
}

fn summary_body(client: Builtin, text: &str, message_index: usize) -> Option<&str> {
    client
        .resumed_history(text, message_index)
        .filter(|body| !body.is_empty())
}

type SubmittedReplacement<'a> = Replacement<Evidence<'a, (&'static str, &'a str)>>;

fn submitted_replacement<'a, 'nodes>(
    mut tip: Option<&'a str>,
    offset: usize,
    paths: &HashMap<&'a str, PathNode<'a, 'nodes>>,
    known: Option<&str>,
    stateful: bool,
) -> Option<SubmittedReplacement<'nodes>> {
    while let Some(id) = tip {
        let path = &paths[id];
        let marker = path
            .replacement
            .filter(|marker| marker.message_index >= offset.saturating_sub(1))?;
        let evidence = match marker.evidence {
            Evidence::Provider(item) => Some(Evidence::Provider(item)),
            Evidence::Client(text) if marker.message_index >= offset && !stateful => unique(
                builtin::ALL
                    .into_iter()
                    .filter(|client| known.is_none_or(|id| client.namespace() == id))
                    .filter_map(|client| {
                        Some((
                            client.namespace(),
                            summary_body(client, text, marker.message_index)?,
                        ))
                    }),
            )
            .map(Evidence::Client),
            Evidence::Client(_) => None,
        };
        if let Some(evidence) = evidence {
            return Some(Replacement {
                message_index: marker.message_index,
                block: marker.block,
                context_end: marker.context_end,
                evidence,
            });
        }
        tip = path.parent;
    }
    None
}

pub(crate) fn link(
    calls: &[&ObservedCall<'_>],
    nodes: &BTreeMap<&str, ObservedMessageNode<'_>>,
    paths: &HashMap<&str, PathNode<'_, '_>>,
    parents: &mut [Option<usize>],
    offsets: &mut [usize],
    agent_ids: &mut [Option<&str>],
) -> Vec<Option<Box<Compaction>>> {
    let mut replacements = Vec::new();
    let mut replies = Replies::default();
    let mut inherit_threads = false;
    for (index, call) in calls.iter().enumerate() {
        let agent = call.client_namespace(agent_ids[index]);
        // An explicit continuation appends input to retained history. A text
        // wrapper in that input does not establish that the history was reset.
        let stateful = call.previous_response_id.is_some();
        if let Some(replacement) =
            submitted_replacement(call.tip, offsets[index], paths, agent, stateful)
        {
            let source = match replacement.evidence {
                Evidence::Client((agent, body)) => {
                    unique_match(agent, body, &replies.summaries, agent_ids, index)
                }
                Evidence::Provider(block) => offsets[index]
                    .checked_sub(1)
                    .filter(|&message_index| message_index == replacement.message_index)
                    .and(parents[index])
                    .and_then(|parent| {
                        let reply = calls[parent].reply.as_ref()?;
                        (reply.content.get(replacement.block)? == block).then_some(Source {
                            call: parent,
                            block: Some(replacement.block),
                        })
                    })
                    .or_else(|| {
                        let item = block.native_compaction()?;
                        provider_predecessor(item, &replies.provider_items, agent_ids, index)
                    }),
            };
            replacements.push((
                index,
                Replacement {
                    message_index: replacement.message_index,
                    block: replacement.block,
                    context_end: replacement.context_end,
                    evidence: source,
                },
            ));
            if !stateful {
                offsets[index] = 0;
                if let Some(source) = source {
                    parents[index] = Some(source.call);
                    inherit_threads = true;
                }
            }
        }
        if let Some(reply) = call.reply.as_deref() {
            replies.record(index, call, reply, agent, nodes);
        }
    }
    if inherit_threads {
        inherit_agent_ids(agent_ids, parents);
    }
    let mut compactions = vec![None; calls.len()];
    for (index, replacement) in replacements {
        compactions[index] = Some(Box::new(
            replacement.resolve(index, calls, agent_ids, parents),
        ));
    }
    compactions
}

#[derive(Clone, Copy)]
struct Source {
    call: usize,
    block: Option<usize>,
}

#[derive(Default)]
struct Replies<'a> {
    summaries: Vec<(Source, &'static str, Summary<'a>)>,
    provider_items: HashMap<(Protocol, &'a str), Vec<Source>>,
}

impl<'a> Replies<'a> {
    fn record(
        &mut self,
        index: usize,
        call: &ObservedCall<'_>,
        reply: &'a Message,
        agent: Option<&str>,
        nodes: &BTreeMap<&str, ObservedMessageNode<'_>>,
    ) {
        if call.kind == CallKind::Compaction
            && let Some(client) = summary_agent(agent, call.tip, nodes)
            && let Some((block, body)) = produced_summary(reply, client)
        {
            let source = Source {
                call: index,
                block: Some(block),
            };
            self.summaries.push((source, client.namespace(), body));
        }
        for (block, content) in reply.content.iter().enumerate() {
            if let Some(item) = content.native_compaction()
                && let Some(id) = item.id
            {
                let sources = self.provider_items.entry((item.protocol, id)).or_default();
                if let Some(previous) = sources.last_mut().filter(|source| source.call == index) {
                    previous.block = None;
                } else {
                    sources.push(Source {
                        call: index,
                        block: Some(block),
                    });
                }
            }
        }
    }
}

impl Replacement<Option<Source>> {
    fn resolve(
        self,
        index: usize,
        calls: &[&ObservedCall<'_>],
        agent_ids: &[Option<&str>],
        parents: &mut [Option<usize>],
    ) -> Compaction {
        let call = calls[index];
        let source = self.evidence.filter(|source| {
            let (current, earlier) = (agent_ids[index], agent_ids[source.call]);
            if call.previous_response_id.is_some() {
                return compatible(current, earlier);
            }
            if current != earlier {
                parents[index] = None;
                return false;
            }
            true
        });
        Compaction {
            summary: Locator::Input {
                call: call.id.to_owned(),
                message: self.message_index,
                block: Some(self.block),
            },
            context_end: self.context_end,
            source: source.map(|source| Locator::Reply {
                call: calls[source.call].id.to_owned(),
                block: source.block,
            }),
        }
    }
}

fn provider_predecessor(
    item: NativeCompaction<'_>,
    items: &HashMap<(Protocol, &str), Vec<Source>>,
    agent_ids: &[Option<&str>],
    resume: usize,
) -> Option<Source> {
    let mut candidates = items
        .get(&(item.protocol, item.id?))?
        .iter()
        .copied()
        .filter(|source| compatible(agent_ids[source.call], agent_ids[resume]));
    let parent = candidates.next()?;
    candidates.next().is_none().then_some(parent)
}

fn unique_match(
    agent: &str,
    body: &str,
    summaries: &[(Source, &str, Summary<'_>)],
    agent_ids: &[Option<&str>],
    resume: usize,
) -> Option<Source> {
    let mut matches = summaries.iter().filter(|&&(source, namespace, summary)| {
        namespace == agent
            && compatible(agent_ids[resume], agent_ids[source.call])
            && summary.matches(body)
    });
    let &(source, _, _) = matches.next()?;
    matches.next().is_none().then_some(source)
}

fn compatible(left: Option<&str>, right: Option<&str>) -> bool {
    left.is_none() || right.is_none() || left == right
}

fn summary_agent(
    namespace: Option<&str>,
    tip: Option<&str>,
    nodes: &BTreeMap<&str, ObservedMessageNode<'_>>,
) -> Option<Builtin> {
    if let Some(id) = namespace {
        return builtin::named(id);
    }
    let prompt = Prompt {
        user: Some(user_text(&nodes[tip?].message)?),
        ..Prompt::default()
    };
    unique(
        builtin::ALL
            .into_iter()
            .filter(|agent| agent.infer_kind(prompt) == Some(CallKind::Compaction)),
    )
}

fn produced_summary(reply: &Message, agent: Builtin) -> Option<(usize, Summary<'_>)> {
    if !reply.role.is(Role::Assistant) {
        return None;
    }
    let mut visible = reply
        .content
        .iter()
        .enumerate()
        .filter(|(_, block)| !matches!(block, ContentBlock::Reasoning { .. }));
    let (block, ContentBlock::Text { text, .. }) = visible.next()? else {
        return None;
    };
    if visible.next().is_some() {
        return None;
    }
    Some((block, agent.summary(text.trim())?))
}

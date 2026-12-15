use std::collections::{BTreeMap, HashMap};

use mpx_model::{Block, Message, Protocol, Role};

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
    Provider(&'a Block),
}

// A shared message path can be submitted by calls from different clients.
// Select the interpretation once the client of the consuming call is known.
pub(crate) type Marker<'a> = Replacement<Evidence<'a, (&'a str, bool)>>;

pub(crate) fn replacement<'a>(
    previous: Option<Marker<'a>>,
    message: &'a Message,
    message_index: usize,
    initial: bool,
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
                .any(|client| summary_body(client, text, initial).is_some())
                .then_some((0, Evidence::Client((text, initial))))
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
                Block::Text(_)
                    | Block::Json(_)
                    | Block::Refusal(_)
                    | Block::Image(_)
                    | Block::Audio(_)
            )
        })
}

fn summary_body(client: Builtin, text: &str, initial: bool) -> Option<&str> {
    client
        .resumed_history(text, initial)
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
            Evidence::Client((text, initial)) if marker.message_index >= offset && !stateful => {
                unique(
                    builtin::ALL
                        .into_iter()
                        .filter(|client| known.is_none_or(|id| client.namespace() == id))
                        .filter_map(|client| {
                            Some((client.namespace(), summary_body(client, text, initial)?))
                        }),
                )
                .map(Evidence::Client)
            }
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
                    replies.client_source(agent, body, call.turn_id(), agent_ids, index)
                }
                Evidence::Provider(block) => offsets[index]
                    .checked_sub(1)
                    .filter(|&message_index| message_index == replacement.message_index)
                    .and(parents[index])
                    .and_then(|parent| {
                        let reply = calls[parent].reply.as_ref()?;
                        (reply.content.get(replacement.block)? == block)
                            .then_some(Source::reply(parent, replacement.block))
                    })
                    .or_else(|| replies.provider_source(block, agent_ids, index)),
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
    message: Option<usize>,
    block: Option<usize>,
}

impl Source {
    const fn reply(call: usize, block: usize) -> Self {
        Self {
            call,
            message: None,
            block: Some(block),
        }
    }

    fn locator(self, calls: &[&ObservedCall<'_>]) -> Locator {
        let call = calls[self.call].id.to_owned();
        let block = self.block;
        match self.message {
            Some(message) => Locator::Input {
                call,
                message,
                block,
            },
            None => Locator::Reply { call, block },
        }
    }
}

struct ClientSummary<'a> {
    source: Source,
    agent: &'static str,
    body: Summary<'a>,
    required_turn: Option<&'a str>,
}

// Responses identifies a checkpoint by ID. A Messages checkpoint may
// carry just the summary. Keep the two key spaces distinct.
#[derive(PartialEq, Eq, Hash)]
enum ProviderKey<'a> {
    Id(Protocol, &'a str),
    Summary(Protocol, &'a str),
}

fn provider_key(block: &Block) -> Option<ProviderKey<'_>> {
    let item = block.native_compaction()?;
    Some(match item.id {
        Some(id) => ProviderKey::Id(item.protocol, id),
        None => ProviderKey::Summary(item.protocol, item.summary?),
    })
}

#[derive(Default)]
struct Replies<'a> {
    summaries: Vec<ClientSummary<'a>>,
    provider_items: HashMap<ProviderKey<'a>, Vec<Source>>,
}

impl<'a> Replies<'a> {
    fn record(
        &mut self,
        index: usize,
        call: &ObservedCall<'a>,
        reply: &'a Message,
        agent: Option<&str>,
        nodes: &'a BTreeMap<&str, ObservedMessageNode<'_>>,
    ) {
        if call.kind == CallKind::Compaction
            && reply.role.is(Role::Assistant)
            && let Some(client) = summary_agent(agent, call.tip, nodes)
        {
            if let Some((block, body)) = produced_summary(reply, client) {
                self.summaries.push(ClientSummary {
                    source: Source::reply(index, block),
                    agent: client.namespace(),
                    body,
                    required_turn: None,
                });
            } else if client.reuses_assistant_text(reply)
                && let Some(turn) = call.turn_id()
                && let Some((message, block, text)) = last_assistant_text(call, nodes)
            {
                // The reply supplied no summary. Only an exact handoff in the
                // same turn can establish that the client reused this input.
                self.summaries.push(ClientSummary {
                    source: Source {
                        call: index,
                        message: Some(message),
                        block: Some(block),
                    },
                    agent: client.namespace(),
                    body: Summary::Exact(text),
                    required_turn: Some(turn),
                });
            }
        }
        for (block, content) in reply.content.iter().enumerate() {
            if let Some(key) = provider_key(content) {
                let sources = self.provider_items.entry(key).or_default();
                if let Some(previous) = sources.last_mut().filter(|source| source.call == index) {
                    previous.block = None;
                } else {
                    sources.push(Source::reply(index, block));
                }
            }
        }
    }

    fn provider_source(
        &self,
        block: &Block,
        threads: &[Option<&str>],
        resume: usize,
    ) -> Option<Source> {
        let candidates = self.provider_items.get(&provider_key(block)?)?;
        unique(
            candidates
                .iter()
                .copied()
                .filter(|source| compatible(threads[source.call], threads[resume])),
        )
    }

    fn client_source(
        &self,
        agent: &str,
        body: &str,
        turn: Option<&str>,
        threads: &[Option<&str>],
        resume: usize,
    ) -> Option<Source> {
        unique(self.summaries.iter().filter_map(|candidate| {
            (candidate.agent == agent
                && candidate.required_turn.is_none_or(|id| Some(id) == turn)
                && compatible(threads[resume], threads[candidate.source.call])
                && candidate.body.matches(body))
            .then_some(candidate.source)
        }))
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
            marker: Locator::Input {
                call: call.id.to_owned(),
                message: self.message_index,
                block: Some(self.block),
            },
            context_end: self.context_end,
            source: source.map(|source| source.locator(calls)),
        }
    }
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

fn last_assistant_text<'a>(
    call: &ObservedCall<'_>,
    nodes: &'a BTreeMap<&str, ObservedMessageNode<'_>>,
) -> Option<(usize, usize, &'a str)> {
    let mut next = call.tip;
    for index in (0..call.length).rev() {
        let node = nodes.get(next?)?;
        next = node.parent;
        if !node.message.role.is(Role::Assistant) {
            continue;
        }
        let mut texts = node
            .message
            .content
            .iter()
            .enumerate()
            .filter_map(|(block, item)| {
                let Block::Text(text) = item else { return None };
                let text = text.text().trim();
                (!text.is_empty()).then_some((index, block, text))
            });
        if let Some(text) = texts.next() {
            return texts.next().is_none().then_some(text);
        }
    }
    None
}

fn produced_summary(reply: &Message, agent: Builtin) -> Option<(usize, Summary<'_>)> {
    let mut visible = reply.content.iter().enumerate().filter(|(_, block)| {
        !matches!(block, Block::Reasoning(_)) && !block.is_empty_responses_reasoning_text()
    });
    let (block, Block::Text(part)) = visible.next()? else {
        return None;
    };
    let text = part.text();
    if visible.next().is_some() {
        return None;
    }
    Some((block, agent.summary(text.trim())?))
}

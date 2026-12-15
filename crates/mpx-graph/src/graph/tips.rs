//! Omit terminal errors whose conversation history is represented by another tip.

use std::{
    cell::LazyCell,
    collections::{HashMap, HashSet},
};

use mpx_model::{Message, Protocol};

use super::{GraphMessage, Node, message_digest};
use crate::{CallOutcome, MessageGraph, lineage::Resolved};

#[derive(PartialEq, Eq, Hash)]
enum Edge<'a> {
    External(crate::ResponseKey<'a>),
    Message {
        parent: usize,
        reset: bool,
        digest: [u8; 32],
    },
}

fn history_digest(message: &Message, captured: Option<&[u8; 32]>) -> [u8; 32] {
    // A resubmitted Responses message can get a new item ID. Only the
    // comparison ignores it. Keep references, tool IDs and the capture intact.
    if message.protocol == Some(Protocol::Responses)
        && !message.content.is_empty()
        && message
            .extensions
            .wire_field(Protocol::Responses, "id")
            .is_some()
    {
        let mut normalized = message.clone();
        normalized
            .extensions
            .remove_wire_field(Protocol::Responses, "id");
        // Decoding an item with no extension fields also omits its protocol
        // stamp. An ID-only item must compare equal to that form.
        if !normalized.has_extensions() {
            normalized.protocol = None;
        }
        return message_digest(&normalized);
    }
    captured.copied().unwrap_or_else(|| message_digest(message))
}

// Message paths stop at context resets, but a tip also covers the history
// before each reset. Index the call ending the preceding window for every call.
fn previous_windows(lineage: &Resolved) -> Vec<Option<usize>> {
    let mut previous = Vec::with_capacity(lineage.entries().len());
    for entry in lineage.entries() {
        previous.push(if entry.resets_context() {
            entry.parent
        } else {
            entry.parent.and_then(|parent| previous[parent])
        });
    }
    previous
}

pub(super) fn prune_failures(
    lineage: &mut Resolved,
    graph: &MessageGraph,
    outputs: &[Option<usize>],
    messages: &[Node],
    submitted_digests: &HashMap<usize, [u8; 32]>,
) {
    let failed = |tip: usize| {
        matches!(
            graph.calls[lineage.entries()[tip].call_index]
                .envelope
                .outcome,
            CallOutcome::Error { .. }
        )
    };
    let previous = LazyCell::new(|| previous_windows(lineage));
    let mut removed = HashSet::new();
    for tips in lineage.tip_groups() {
        if tips.len() < 2 || !tips.iter().any(|&tip| failed(tip)) {
            continue;
        }

        // Compare message content while leaving each call's original reply provenance intact.
        // Path 0 is the empty history. A missing provider response is a distinct
        // starting point, even when two calls submitted the same local messages.
        let mut paths = HashMap::new();
        let mut edges = HashMap::new();
        let mut covered = HashSet::new();
        let mut pending = Vec::new();
        let mut errors = Vec::new();
        for &tip in tips {
            let root_call = &graph.calls[lineage.root(tip).call_index].envelope;
            let root = root_call.continuation_key().map_or(0, |key| {
                let next = edges.len() + 1;
                *edges.entry(Edge::External(key)).or_insert(next)
            });
            let mut node = outputs[tip];
            let mut window = previous[tip];
            let mut path = root;
            while let Some(index) = node {
                // The same replacement context can follow different histories.
                if let Some(&known) = paths.get(&(root, window, index)) {
                    path = known;
                    break;
                }
                pending.push((window, index));
                node = messages[index].parent;
                if node.is_none()
                    && let Some(parent) = window
                {
                    node = outputs[parent];
                    window = previous[parent];
                }
            }
            while let Some((window, index)) = pending.pop() {
                let digest = match &messages[index].message {
                    GraphMessage::Submitted(i) => {
                        history_digest(&graph.nodes[*i].message, submitted_digests.get(i))
                    }
                    GraphMessage::Reply(message) => history_digest(message, None),
                };
                covered.insert(path); // This prefix has a longer history in this group.
                // A prompt carried into a new window cannot cover a continuation
                // of the old window that happens to begin with the same prompt.
                let edge = Edge::Message {
                    parent: path,
                    reset: window.is_some() && messages[index].parent.is_none(),
                    digest,
                };
                let next = edges.len() + 1;
                path = *edges.entry(edge).or_insert(next);
                paths.insert((root, window, index), path);
            }
            if failed(tip) {
                errors.push((tip, path));
            } else {
                covered.insert(path);
            }
        }
        // Tips arrive newest first, so equal, otherwise uncovered failures keep the latest.
        for (tip, path) in errors {
            if !covered.insert(path) {
                removed.insert(tip);
            }
        }
    }
    lineage.remove_tips(&removed);
}

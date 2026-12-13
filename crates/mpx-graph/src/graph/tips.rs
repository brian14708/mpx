//! Omit terminal errors whose conversation history is represented by another tip.

use std::collections::{HashMap, HashSet};

use super::{GraphMessage, Node, message_digest};
use crate::{CallOutcome, lineage::Resolved, snapshot::Snapshot};

pub(super) fn prune_failures(
    lineage: &mut Resolved,
    snapshot: &Snapshot,
    outputs: &[Option<usize>],
    messages: &[Node],
    submitted_digests: &HashMap<usize, [u8; 32]>,
) {
    let failed = |tip: usize| {
        matches!(
            snapshot.calls[&lineage.entries()[tip].id].envelope.outcome,
            CallOutcome::Error { .. }
        )
    };
    let mut removed = HashSet::new();
    for tips in lineage.tip_groups() {
        if tips.len() < 2 || !tips.iter().any(|&tip| failed(tip)) {
            continue;
        }

        // Compare message content while leaving each call's original reply provenance intact.
        // Path 0 is the empty history. Cache shared graph nodes to visit each only once.
        let mut paths = HashMap::new();
        let mut edges = HashMap::new();
        let mut covered = HashSet::new();
        let mut pending = Vec::new();
        let mut errors = Vec::new();
        for &tip in tips {
            let mut node = outputs[tip];
            let mut path = 0;
            while let Some(index) = node {
                if let Some(&known) = paths.get(&index) {
                    path = known;
                    break;
                }
                pending.push(index);
                node = messages[index].parent;
            }
            while let Some(index) = pending.pop() {
                let digest = match &messages[index].message {
                    GraphMessage::Submitted(i) => submitted_digests[i],
                    GraphMessage::Reply(message) => message_digest(message),
                };
                covered.insert(path); // This prefix has a longer history in this group.
                let next = edges.len() + 1;
                path = *edges.entry((path, digest)).or_insert(next);
                paths.insert(index, path);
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

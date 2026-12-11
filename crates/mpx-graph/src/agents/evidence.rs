use serde_json::Value;

use crate::Locator;

/// Identity of a tool launch matched to a worker's initial prompt.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub(crate) struct LaunchPrompt {
    tool_call_id: String,
    tool_name: String,
    // Tool arguments can be large, so retain a stable compact comparison key.
    arguments_digest: [u8; 32],
}

impl LaunchPrompt {
    pub(crate) fn from_tool_call(id: &str, name: &str, arguments: &Value) -> Self {
        let mut arguments = arguments.clone();
        arguments.sort_all_objects();
        let arguments_digest = mpx_protocol::json::digest_counted(&arguments)
            .expect("JSON Value is always serializable")
            .0;
        Self {
            tool_call_id: id.to_owned(),
            tool_name: name.to_owned(),
            arguments_digest,
        }
    }
}

/// Evidence supporting a delegation link.
#[derive(Debug, PartialEq, Eq)]
pub(crate) enum LinkEvidence {
    /// The client supplied its parent thread ID in captured request metadata.
    ThreadMetadata,
    /// A client launch record named the child agent in the parent's submitted history.
    ClientLaunch,
    /// A successful launch matched a worker's initial prompt.
    LaunchPrompt(LaunchPrompt),
}

impl LinkEvidence {
    pub(super) const fn priority(&self) -> u8 {
        match self {
            Self::ThreadMetadata => 2,
            Self::ClientLaunch => 1,
            Self::LaunchPrompt(_) => 0,
        }
    }
}

/// A resolved parent thread and its captured launch locations.
#[derive(Debug, PartialEq, Eq)]
pub(crate) struct ThreadParent {
    /// Parent thread ID within this conversation.
    pub(crate) thread_id: String,
    /// Launch locations within the resolved parent, when available.
    pub(crate) launches: Vec<Locator>,
}

#[cfg(test)]
mod tests {
    use serde_json::json;

    use super::LaunchPrompt;

    #[test]
    fn launch_identity_normalizes_object_key_order() {
        let first = json!({"prompt": "task", "description": "worker"});
        let second = json!({"description": "worker", "prompt": "task"});

        assert_eq!(
            LaunchPrompt::from_tool_call("call", "Agent", &first),
            LaunchPrompt::from_tool_call("call", "Agent", &second),
        );
        assert_ne!(
            LaunchPrompt::from_tool_call("call", "Agent", &first),
            LaunchPrompt::from_tool_call("call", "Agent", &json!({"prompt": "other"})),
        );
    }
}

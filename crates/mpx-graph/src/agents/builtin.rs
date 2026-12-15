use mpx_model::{Block, Message, ModelRequest, Role};

use super::{Telemetry, antigravity::Antigravity, claude::Claude, codex::Codex};
use crate::{CallKind, Event, ThreadMetadata};

/// Interpret one client's evidence. Selection and cross-call links belong to the graph.
pub(crate) trait Agent: Sync {
    fn namespace(&self) -> &'static str;
    /// Product names advertised in User-Agent, when available.
    fn products(&self) -> &'static [&'static str] {
        &[]
    }

    /// Explicit facts available only during capture.
    fn request_metadata(&self, _request: Capture<'_>) -> RequestMetadata {
        RequestMetadata::default()
    }

    /// Weaker evidence that can also be recovered from stored messages.
    fn infer_kind(&self, _prompt: Prompt<'_>) -> Option<CallKind> {
        None
    }

    /// Text carried forward when the client replaces history after compaction.
    /// An initial summary can follow leading system instructions.
    fn resumed_history<'a>(&self, _text: &'a str, _initial: bool) -> Option<&'a str> {
        None
    }

    /// Summary produced by a compaction call and how it appears on resume.
    fn summary<'a>(&self, _reply: &'a str) -> Option<Summary<'a>> {
        None
    }

    /// Whether this compaction reply can make the client reuse its last assistant text.
    fn reuses_assistant_text(&self, _reply: &Message) -> bool {
        false
    }

    fn interpret_event<'a>(&self, _event: &'a Event) -> Telemetry<'a> {
        Telemetry::default()
    }
}

#[derive(Clone, Copy)]
pub(crate) struct Capture<'a> {
    pub(crate) session: &'a str,
    pub(crate) headers: &'a [(&'a str, &'a str)],
    pub(crate) request: Option<&'a ModelRequest>,
}

impl<'a> Capture<'a> {
    pub(super) fn values(self, name: &str) -> impl Iterator<Item = &'a str> {
        self.headers
            .iter()
            .filter(|(key, _)| key.eq_ignore_ascii_case(name))
            .map(|(_, value)| *value)
    }

    pub(crate) fn header(self, name: &str) -> Option<&'a str> {
        let mut values = self.values(name).map(str::trim);
        let value = values.next().filter(|value| !value.is_empty())?;
        values.all(|other| other == value).then_some(value)
    }
}

#[derive(Default)]
pub(crate) struct RequestMetadata {
    pub(crate) turn_id: Option<String>,
    pub(crate) client_request_id: Option<String>,
    pub(crate) kind: Option<CallKind>,
    /// Thread and parent IDs are local to this client.
    pub(crate) thread: Option<ThreadMetadata>,
}

#[derive(Clone, Copy, Default)]
pub(crate) struct Prompt<'a> {
    pub(crate) instructions: Option<&'a str>,
    pub(crate) user: Option<&'a str>,
}

#[derive(Clone, Copy)]
pub(crate) enum Summary<'a> {
    Exact(&'a str),
    LineBlock(&'a str),
}

impl Summary<'_> {
    pub(crate) fn matches(self, history: &str) -> bool {
        match self {
            Self::Exact(text) => !text.is_empty() && text == history,
            Self::LineBlock(text) => line_block_matches(history, text),
        }
    }
}

pub(crate) type Builtin = &'static dyn Agent;
pub(crate) const ALL: [Builtin; 3] = [&Codex, &Claude, &Antigravity];

pub(crate) fn named(namespace: &str) -> Option<Builtin> {
    ALL.into_iter().find(|agent| agent.namespace() == namespace)
}

pub(crate) fn observed_client(thread: Option<&str>, ua: Option<&str>) -> Option<Builtin> {
    if let Some(agent) = thread
        .and_then(|id| id.split_once(':'))
        .and_then(|(id, _)| named(id))
    {
        return Some(agent);
    }
    let product = user_agent_product(ua?)?;
    unique(ALL.into_iter().filter(|agent| {
        agent
            .products()
            .iter()
            .any(|name| name.eq_ignore_ascii_case(product))
    }))
}

pub(crate) fn unique<T>(mut candidates: impl Iterator<Item = T>) -> Option<T> {
    let candidate = candidates.next()?;
    candidates.next().is_none().then_some(candidate)
}

pub(crate) fn user_text(message: &Message) -> Option<&str> {
    let [Block::Text(part)] = message.content.as_slice() else {
        return None;
    };
    let text = part.text();
    (message.role.is(Role::User)).then(|| text.trim())
}

pub(crate) fn system_text(message: &Message) -> Option<&str> {
    let [Block::Text(part)] = message.content.as_slice() else {
        return None;
    };
    let text = part.text();
    (message.role.is(Role::System)).then(|| text.trim())
}

fn line_block_matches(body: &str, text: &str) -> bool {
    let body = body.trim();
    let text = text.trim();
    if body == text {
        return true;
    }
    if text.is_empty() {
        return false;
    }
    body.match_indices(text).any(|(start, _)| {
        let starts_line = start == 0 || body.as_bytes()[start - 1] == b'\n';
        let end = start + text.len();
        let ends_line = end == body.len() || body.as_bytes()[end] == b'\n';
        starts_line && ends_line
    })
}

pub(super) fn unwrapped<'a>(text: &'a str, open: &str, close: &str) -> Option<&'a str> {
    Some(text.strip_prefix(open)?.strip_suffix(close)?.trim())
}

/// Strip a client's fixed introduction from a replacement summary body.
pub(super) fn summary_body<'a>(text: &'a str, prefix: &str) -> Option<&'a str> {
    Some(text.strip_prefix(prefix)?.strip_prefix('\n')?.trim())
}

/// Returns the name of the first User-Agent product in `name/version` form.
#[must_use]
fn user_agent_product(user_agent: &str) -> Option<&str> {
    let product = user_agent.split_ascii_whitespace().next()?;
    let (name, version) = product.split_once('/')?;
    (!name.is_empty() && !version.is_empty()).then_some(name)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn namespace_alone_claims_no_request_or_history() {
        struct Minimal;
        impl Agent for Minimal {
            fn namespace(&self) -> &'static str {
                "minimal"
            }
        }
        let agent: Builtin = &Minimal;
        let capture = Capture {
            session: "session",
            headers: &[("user-agent", "minimal/1")],
            request: None,
        };
        let facts = agent.request_metadata(capture);
        assert!(facts.kind.is_none() && facts.thread.is_none());
        assert_eq!(agent.products(), &[] as &[&str]);
        assert_eq!(agent.infer_kind(Prompt::default()), None);
        assert_eq!(agent.resumed_history("text", true), None);
        assert!(agent.summary("text").is_none());
    }

    #[test]
    fn user_agent_preserves_the_first_versioned_product() {
        assert_eq!(
            user_agent_product("Codex-TUI/0.174.0 (Linux)"),
            Some("Codex-TUI"),
        );
        assert_eq!(
            user_agent_product("google-genai-sdk/1.80.0 runtime/2"),
            Some("google-genai-sdk"),
        );
        for user_agent in ["", "agent", "agent/", "/1.0"] {
            assert_eq!(user_agent_product(user_agent), None, "{user_agent:?}");
        }
    }

    #[test]
    fn thread_identity_precedes_user_agent_and_accepts_unknown_markers() {
        assert_eq!(
            observed_client(Some("claude:worker"), Some("Codex-TUI/1.0"))
                .unwrap()
                .namespace(),
            "claude"
        );
        assert_eq!(
            observed_client(None, Some("claude-cli/2.0"))
                .unwrap()
                .namespace(),
            "claude"
        );
        assert!(observed_client(None, Some("other-cli/1.0")).is_none());
    }
}

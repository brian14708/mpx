use mpx_protocol::{ContentBlock, Message, Role};
use serde_json::Value;

use super::{antigravity, claude, codex};
use crate::{CallKind, classifier::Classification};

/// Built-in client syntax used by the request and history classifiers.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Builtin {
    Codex,
    Claude,
    Antigravity,
}

impl Builtin {
    pub(crate) const ALL: [Self; 3] = [Self::Codex, Self::Claude, Self::Antigravity];

    pub(crate) const fn namespace(self) -> &'static str {
        match self {
            Self::Codex => "codex",
            Self::Claude => "claude",
            Self::Antigravity => "antigravity",
        }
    }

    fn matches_user_agent(self, product: &str) -> bool {
        match self {
            Self::Codex => codex::matches_user_agent(product),
            Self::Claude => claude::matches_user_agent(product),
            Self::Antigravity => antigravity::matches_user_agent(product),
        }
    }

    fn headers(self, session: &str, headers: &[(&str, &str)]) -> Classification {
        match self {
            Self::Codex => codex::observe_headers(session, headers),
            Self::Claude => claude::observe_headers(session, headers),
            Self::Antigravity => Classification::default(),
        }
    }

    pub(crate) fn is_summary_prompt(self, prompt: &str) -> bool {
        match self {
            Self::Codex => codex::is_summary_prompt(prompt),
            Self::Claude => claude::is_summary_prompt(prompt),
            Self::Antigravity => antigravity::is_summary_prompt(prompt),
        }
    }

    pub(crate) fn is_auxiliary_instructions(self, instructions: &str) -> bool {
        self == Self::Antigravity && antigravity::is_auxiliary_instructions(instructions)
    }

    pub(crate) fn replacement_summary(self, text: &str, message_index: usize) -> Option<&str> {
        match self {
            Self::Codex => codex::replacement_summary(text),
            Self::Claude => claude::replacement_summary(text, message_index),
            Self::Antigravity => antigravity::replacement_summary(text, message_index),
        }
    }

    pub(crate) fn produced_summary(self, reply: &str) -> Option<&str> {
        match self {
            Self::Codex => Some(reply),
            Self::Claude => claude::produced_summary(reply),
            Self::Antigravity => antigravity::produced_summary(reply),
        }
    }

    pub(crate) fn matches_summary(self, body: &str, summary: &str) -> bool {
        match self {
            Self::Codex => body == summary,
            Self::Claude | Self::Antigravity => line_block_matches(body, summary),
        }
    }

    pub(crate) fn client_launch(self, text: &str) -> Option<(String, Option<String>)> {
        (self == Self::Claude).then_some(())?;
        claude::client_launch(text)
    }

    pub(crate) fn wrapped_prompt(self, text: &str) -> Option<&str> {
        (self == Self::Antigravity).then_some(())?;
        antigravity::wrapped_prompt(text)
    }

    pub(crate) fn main_thread_hint(self, text: &str) -> bool {
        self == Self::Antigravity && antigravity::main_thread_hint(text)
    }

    pub(crate) fn launch_prompt<'a>(self, tool: &str, arguments: &'a Value) -> Option<&'a str> {
        (self == Self::Antigravity).then_some(())?;
        antigravity::launch_prompt(tool, arguments)
    }

    pub(crate) fn context(self, message: &Message) -> Option<&str> {
        (self == Self::Claude).then_some(())?;
        claude::context(message)
    }

    pub(crate) fn inherited_history_start(self, message: &Message) -> bool {
        self == Self::Codex && codex::inherited_history_start(message)
    }

    pub(crate) fn replay_instructions(self, text: &str) -> Option<String> {
        (self == Self::Antigravity).then_some(())?;
        antigravity::replay_instructions(text)
    }

    pub(crate) fn replay_candidate(
        self,
        tool: &str,
        arguments: &Value,
        directory: &str,
    ) -> Option<Value> {
        (self == Self::Claude).then_some(())?;
        claude::replay_candidate(tool, arguments, directory)
    }

    pub(crate) fn classify(
        self,
        session: &str,
        headers: &[(&str, &str)],
        first_message: Option<&Message>,
        last_message: Option<&Message>,
    ) -> Classification {
        let user_agent = header(headers.iter().copied(), "user-agent");
        Classification {
            recognized: user_agent
                .and_then(user_agent_product)
                .is_some_and(|product| self.matches_user_agent(product)),
            inferred_kind: self.inferred_kind(first_message, last_message),
            ..self.headers(session, headers)
        }
    }

    pub(crate) fn classify_stored(
        self,
        user_agent: Option<&str>,
        first_message: Option<&Message>,
        last_message: Option<&Message>,
    ) -> Classification {
        Classification {
            recognized: user_agent
                .and_then(user_agent_product)
                .is_some_and(|product| self.matches_user_agent(product)),
            inferred_kind: self.inferred_kind(first_message, last_message),
            ..Classification::default()
        }
    }

    fn inferred_kind(
        self,
        first_message: Option<&Message>,
        last_message: Option<&Message>,
    ) -> Option<CallKind> {
        if last_message
            .and_then(user_text)
            .is_some_and(|prompt| self.is_summary_prompt(prompt))
        {
            return Some(CallKind::Compaction);
        }
        if first_message
            .and_then(system_text)
            .is_some_and(|instructions| self.is_auxiliary_instructions(instructions))
        {
            return Some(CallKind::Auxiliary);
        }
        None
    }

    pub(crate) fn all() -> impl Iterator<Item = Self> {
        Self::ALL.into_iter()
    }

    pub(crate) fn eligible(known: Option<&str>) -> impl Iterator<Item = Self> + '_ {
        Self::all().filter(move |c| known.is_none_or(|id| id == c.namespace()))
    }

    pub(crate) fn named(namespace: &str) -> Option<Self> {
        Self::all().find(|client| client.namespace() == namespace)
    }

    pub(crate) fn observed_client(thread: Option<&str>, ua: Option<&str>) -> Option<Self> {
        if let Some(client) = thread
            .and_then(|id| id.split_once(':'))
            .and_then(|(id, _)| Self::named(id))
        {
            return Some(client);
        }
        let product = user_agent_product(ua?)?;
        unique(Self::all().filter(|client| client.matches_user_agent(product)))
    }
}

pub(crate) fn unique<T>(mut candidates: impl Iterator<Item = T>) -> Option<T> {
    let candidate = candidates.next()?;
    candidates.next().is_none().then_some(candidate)
}

pub(crate) fn user_text(message: &Message) -> Option<&str> {
    let [ContentBlock::Text { text, .. }] = message.content.as_slice() else {
        return None;
    };
    (message.role.is(Role::User)).then(|| text.trim())
}

pub(super) fn system_text(message: &Message) -> Option<&str> {
    let [ContentBlock::Text { text, .. }] = message.content.as_slice() else {
        return None;
    };
    (message.role.is(Role::System)).then(|| text.trim())
}

pub(super) fn line_block_matches(body: &str, text: &str) -> bool {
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

pub(super) fn header<'a>(
    headers: impl Iterator<Item = (&'a str, &'a str)>,
    name: &str,
) -> Option<&'a str> {
    let mut values = headers
        .filter(|(key, _)| key.eq_ignore_ascii_case(name))
        .map(|(_, value)| value.trim());
    let value = values.next().filter(|value| !value.is_empty())?;
    values.all(|other| other == value).then_some(value)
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
    use std::collections::BTreeMap;

    use mpx_protocol::ModelRequest;

    use crate::{CallOutcome, CallRecord, ThreadMetadata, ThreadRole, classify_call};

    use super::*;

    fn classify_request<'a>(
        session: &str,
        headers: impl IntoIterator<Item = (&'a str, &'a str)>,
        request: Option<&ModelRequest>,
    ) -> (CallRecord, Option<CallKind>) {
        let request = request
            .cloned()
            .unwrap_or_else(|| ModelRequest::builder().model("fixture").build());
        let mut call = CallRecord::builder()
            .id("fixture")
            .sequence(0)
            .request(request)
            .outcome(CallOutcome::interrupted(None))
            .build();
        let kind = classify_call(
            session,
            &headers.into_iter().collect::<Vec<_>>(),
            Some(&mut call),
        );
        assert_eq!(call.kind, kind.unwrap_or_default());
        (call, kind)
    }

    fn assert_auxiliary<'a>(headers: impl IntoIterator<Item = (&'a str, &'a str)>) {
        let (call, kind) = classify_request("session", headers, None);
        assert_eq!(kind, Some(CallKind::Auxiliary));
        assert!(call.thread.is_none());
    }

    #[test]
    fn codex_request_classifies_thread_roles() {
        let metadata = (
            "X-Codex-Turn-Metadata",
            r#"{"thread_id":"child","thread_source":"subagent","parent_thread_id":"session","agent_name":"/root/check","agent_nickname":"Reviewer","subagent_kind":"thread_spawn"}"#,
        );
        let parent = ("x-codex-parent-thread-id", "other-parent");
        let (call, kind) = classify_request("session", [metadata, parent], None);
        assert_eq!(kind, None);
        assert_eq!(
            call.thread.unwrap(),
            ThreadMetadata {
                role: ThreadRole::Delegated {
                    parent: "codex:session".into(),
                },
                labels: BTreeMap::from([
                    ("agent_name".into(), "/root/check".into()),
                    ("kind".into(), "thread_spawn".into()),
                    ("name".into(), "Reviewer".into()),
                    ("nickname".into(), "Reviewer".into()),
                    ("source".into(), "subagent".into()),
                ]),
                ..ThreadMetadata::new("codex:child")
            }
        );

        let header_kind = (
            metadata.0,
            r#"{"thread_id":"header-child","thread_source":"subagent","parent_thread_id":"session"}"#,
        );
        let (call, _) = classify_request(
            "session",
            [header_kind, ("x-openai-subagent", "collab_spawn")],
            None,
        );
        assert_eq!(
            call.thread.unwrap(),
            ThreadMetadata {
                role: ThreadRole::Delegated {
                    parent: "codex:session".into(),
                },
                labels: BTreeMap::from([
                    ("kind".into(), "collab_spawn".into()),
                    ("name".into(), "Subagent".into()),
                    ("source".into(), "subagent".into()),
                ]),
                ..ThreadMetadata::new("codex:header-child")
            }
        );

        let source_omitted = (
            metadata.0,
            r#"{"thread_id":"source-omitted","parent_thread_id":"session","subagent_kind":"collab_spawn"}"#,
        );
        let (call, _) = classify_request("session", [source_omitted], None);
        assert_eq!(
            call.thread.unwrap(),
            ThreadMetadata {
                role: ThreadRole::Delegated {
                    parent: "codex:session".into(),
                },
                labels: BTreeMap::from([
                    ("kind".into(), "collab_spawn".into()),
                    ("name".into(), "Subagent".into()),
                ]),
                ..ThreadMetadata::new("codex:source-omitted")
            }
        );

        for side_call in [
            r#"{"thread_id":"child","thread_source":"subagent","subagent_kind":"review"}"#,
            r#"{"thread_id":"job","thread_source":"subagent","subagent_kind":"agent_job"}"#,
            r#"{"thread_id":"unmarked","thread_source":"subagent"}"#,
            r#"{"thread_source":"thread_title"}"#,
        ] {
            assert_auxiliary([(metadata.0, side_call)]);
        }
    }

    #[test]
    fn codex_title_metadata_must_be_single_and_structured() {
        let metadata = "X-Codex-Turn-Metadata";
        let title = (metadata, r#"{"thread_source":"thread_title"}"#);
        let (call, kind) = classify_request("session", [title, title], None);
        assert_eq!(kind, Some(CallKind::Auxiliary));
        assert!(call.thread.is_none());
        let conflicting = (
            metadata,
            r#"{"thread_id":"child","thread_source":"subagent","subagent_kind":"thread_spawn"}"#,
        );
        let (call, kind) = classify_request("session", [conflicting, title], None);
        assert_eq!(kind, None);
        assert!(call.thread.is_none());
        let malformed = (metadata, "malformed thread_title metadata");
        assert_eq!(classify_call("session", &[malformed], None), None);
    }

    #[test]
    fn codex_reports_whether_a_user_thread_matches_the_session() {
        let headers = [(
            "x-codex-turn-metadata",
            r#"{"thread_id":"user-thread","thread_source":"user","agent_name":"/root"}"#,
        )];
        for (session, matches) in [("user-thread", true), ("another-session", false)] {
            let (call, _) = classify_request(session, headers, None);
            let thread = call.thread.unwrap();
            assert_eq!(thread.label(), Some("/root"));
            assert_eq!(
                thread.role,
                ThreadRole::User {
                    matches_session: matches,
                }
            );
        }
    }

    #[test]
    fn claude_request_observes_agent_only_within_its_declared_session() {
        let headers = [
            ("x-claude-code-session-id", "session"),
            ("X-Claude-Code-Agent-Id", " reviewer "),
        ];
        let (call, kind) = classify_request("session", headers, None);
        assert_eq!(kind, None);
        assert_eq!(call.thread.unwrap().id, "claude:reviewer");
        let (call, _) = classify_request("other-session", headers, None);
        assert!(call.thread.is_none());
    }

    #[test]
    fn explicit_purpose_precedes_prompt_markers() {
        let request = ModelRequest::builder()
            .model("fixture")
            .messages(vec![Message::text(
                Role::User,
                "You are performing a CONTEXT CHECKPOINT COMPACTION. Create a summary.",
            )])
            .build();
        let key = "x-claude-code-request-class";
        let (explicit, kind) = classify_request("session", [(key, "auxiliary")], Some(&request));
        assert_eq!(kind, Some(CallKind::Auxiliary));
        assert_eq!(explicit.agent.as_deref(), Some("claude"));

        let (explicit, kind) = classify_request("session", [(key, "compaction")], None);
        assert_eq!(kind, Some(CallKind::Compaction));
        assert_eq!(explicit.agent.as_deref(), Some("claude"));

        let (inferred, kind) = classify_request("session", [], Some(&request));
        assert_eq!(kind, Some(CallKind::Compaction));
        assert_eq!(inferred.agent.as_deref(), Some("codex"));
        let (foreign, kind) = classify_request(
            "session",
            [("user-agent", "claude-cli/2.0")],
            Some(&request),
        );
        assert_eq!(kind, None);
        assert_eq!(foreign.agent.as_deref(), Some("claude"));
    }

    #[test]
    fn conflicting_client_metadata_requires_a_client_match() {
        let headers = [
            ("x-claude-code-request-class", "compaction"),
            (
                "x-codex-turn-metadata",
                r#"{"thread_source":"thread_title"}"#,
            ),
        ];
        let (ambiguous, kind) = classify_request("session", headers, None);
        assert_eq!(kind, None);
        assert_eq!(ambiguous.agent, None);

        let (selected, kind) = classify_request(
            "session",
            headers.into_iter().chain([("user-agent", "codex-cli/1.0")]),
            None,
        );
        assert_eq!(kind, Some(CallKind::Auxiliary));
        assert_eq!(selected.agent.as_deref(), Some("codex"));
    }

    #[test]
    fn antigravity_title_generator_is_classified_as_auxiliary() {
        let request = ModelRequest::builder()
            .model("gemini-3.1-flash-lite")
            .messages(vec![
                Message::text(
                    Role::System,
                    "You are a conversation title generator. Respond with ONLY a short conversation title.",
                ),
                Message::text(Role::User, "how to implement ATIF"),
            ])
            .build();
        let (call, kind) = classify_request(
            "session",
            [("user-agent", "google-genai-sdk/1.82.0")],
            Some(&request),
        );
        assert_eq!(kind, Some(CallKind::Auxiliary));
        assert_eq!(call.agent.as_deref(), Some("antigravity"));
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
            Builtin::observed_client(Some("claude:worker"), Some("Codex-TUI/1.0"))
                .unwrap()
                .namespace(),
            "claude"
        );
        assert_eq!(
            Builtin::observed_client(None, Some("claude-cli/2.0"))
                .unwrap()
                .namespace(),
            "claude"
        );
        assert!(Builtin::observed_client(None, Some("other-cli/1.0")).is_none());
    }
}

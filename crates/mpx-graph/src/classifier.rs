use mpx_model::Message;

use crate::{
    CallKind, CallRecord, ThreadRole,
    agents::{
        Agent,
        builtin::{self, Capture, Prompt, RequestMetadata, system_text},
        unique_max_by_key, user_text,
    },
};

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
    let request = call.as_deref().map(|call| &call.request);
    let capture = Capture {
        session,
        headers,
        request,
    };
    let (agent, facts) = classify(
        None,
        capture.header("user-agent"),
        first_message,
        last_message,
        Some(capture),
    );
    if let Some(call) = call {
        call.links.turn_id = facts.turn_id;
        call.links.client_request_id = facts.client_request_id;
        call.kind = facts.kind.unwrap_or_default();
        call.thread = facts.thread.and_then(|mut thread| {
            let namespace = agent?;
            thread.validate().ok()?;
            thread.id = format!("{namespace}:{}", thread.id);
            if let ThreadRole::Delegated { parent } = &mut thread.role {
                *parent = format!("{namespace}:{parent}");
            }
            Some(thread)
        });
        call.agent = agent.map(str::to_owned);
    }
    facts.kind
}

/// Fallback for a stored record whose HTTP headers are no longer available.
pub(crate) fn classify_record(
    call: &CallRecord,
    first_message: Option<&Message>,
    last_message: Option<&Message>,
) -> (Option<&'static str>, Option<CallKind>) {
    let known = call
        .agent
        .as_deref()
        .or_else(|| Some(call.thread.as_ref()?.id.split_once(':')?.0));
    let (agent, facts) = classify(
        known,
        call.user_agent.as_deref(),
        first_message,
        last_message,
        None,
    );
    (agent, facts.kind)
}

/// Explicit metadata wins. A recognized product breaks ties and prevents
/// accidental matches on another client's prompt syntax.
fn classify(
    known: Option<&str>,
    user_agent: Option<&str>,
    first: Option<&Message>,
    last: Option<&Message>,
    capture: Option<Capture<'_>>,
) -> (Option<&'static str>, RequestMetadata) {
    let prompt = Prompt {
        instructions: first.and_then(system_text),
        user: last.and_then(user_text),
    };
    let product = builtin::observed_client(None, user_agent).map(Agent::namespace);
    let candidates = builtin::ALL.into_iter().filter_map(|agent| {
        let namespace = agent.namespace();
        if known.is_some_and(|id| id != namespace) {
            return None;
        }
        let mut facts = capture.map_or_else(RequestMetadata::default, |request| {
            agent.request_metadata(request)
        });
        let explicit = facts.kind.is_some() || facts.thread.is_some();
        let recognized = product == Some(namespace);
        facts.kind = facts.kind.or_else(|| agent.infer_kind(prompt));
        (explicit || recognized || facts.kind.is_some()).then_some((
            (explicit, recognized),
            namespace,
            facts,
        ))
    });
    unique_max_by_key(candidates, |(rank, ..)| *rank)
        .map(|(_, namespace, facts)| (Some(namespace), facts))
        .unwrap_or_default()
}

#[cfg(test)]
mod tests {
    use std::collections::BTreeMap;

    use mpx_model::{Extensions, ModelRequest, Protocol, Role};
    use serde_json::json;

    use crate::{CallOutcome, ThreadMetadata};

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

    fn codex_request(client_metadata: serde_json::Value) -> ModelRequest {
        ModelRequest::builder()
            .model("fixture")
            .extensions(Extensions::from_wire_fields(
                Protocol::Responses,
                [("client_metadata", client_metadata)],
            ))
            .build()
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
    fn codex_body_metadata_classifies_threads_without_headers() {
        let root_metadata = json!({
            "installation_id": "install",
            "session_id": "session",
            "thread_id": "session",
            "turn_id": "root-turn",
            "thread_source": "user",
            "agent_name": "/root"
        })
        .to_string();
        let root = codex_request(json!({
            "session_id": "session",
            "thread_id": "session",
            "turn_id": "root-turn",
            "originator": "codex-tui",
            "x-codex-installation-id": "install",
            "x-codex-window-id": "session:0",
            "x-codex-turn-metadata": root_metadata
        }));
        let (root, root_kind) = classify_request("session", [], Some(&root));
        assert_eq!(root_kind, None);
        assert_eq!(root.agent.as_deref(), Some("codex"));
        assert_eq!(root.links.turn_id.as_deref(), Some("root-turn"));
        assert_eq!(
            root.thread,
            Some(ThreadMetadata {
                role: ThreadRole::User {
                    matches_session: true,
                },
                labels: BTreeMap::from([
                    ("agent_name".into(), "/root".into()),
                    ("name".into(), "/root".into()),
                    ("source".into(), "user".into()),
                ]),
                ..ThreadMetadata::new("codex:session")
            })
        );

        let child_metadata = json!({
            "session_id": "session",
            "thread_id": "child-thread",
            "turn_id": "child-turn",
            "parent_thread_id": "session",
            "thread_source": "subagent",
            "subagent_kind": "thread_spawn",
            "agent_name": "/root/review",
            "agent_nickname": "Reviewer"
        })
        .to_string();
        let child = codex_request(json!({
            "session_id": "session",
            "thread_id": "child-thread",
            "turn_id": "child-turn",
            "x-openai-subagent": "collab_spawn",
            "x-codex-parent-thread-id": "session",
            "x-codex-window-id": "child-thread:0",
            "x-codex-turn-metadata": child_metadata
        }));
        let (child, child_kind) = classify_request("session", [], Some(&child));
        assert_eq!(child_kind, None);
        assert_eq!(child.agent.as_deref(), Some("codex"));
        assert_eq!(child.links.turn_id.as_deref(), Some("child-turn"));
        assert_eq!(
            child.thread,
            Some(ThreadMetadata {
                role: ThreadRole::Delegated {
                    parent: "codex:session".into(),
                },
                labels: BTreeMap::from([
                    ("agent_name".into(), "/root/review".into()),
                    ("kind".into(), "collab_spawn".into()),
                    ("name".into(), "Reviewer".into()),
                    ("nickname".into(), "Reviewer".into()),
                    ("source".into(), "subagent".into()),
                ]),
                ..ThreadMetadata::new("codex:child-thread")
            })
        );
    }

    #[test]
    fn codex_flat_body_metadata_is_a_fallback_and_requires_codex_markers() {
        let flat = codex_request(json!({
            "session_id": "session",
            "thread_id": "flat-child",
            "turn_id": "flat-turn",
            "x-openai-subagent": "thread_spawn",
            "x-codex-parent-thread-id": "session",
            "x-codex-window-id": "flat-child:0"
        }));
        let (call, kind) = classify_request("session", [], Some(&flat));
        assert_eq!(kind, None);
        assert_eq!(call.links.turn_id.as_deref(), Some("flat-turn"));
        assert_eq!(
            call.thread,
            Some(ThreadMetadata {
                role: ThreadRole::Delegated {
                    parent: "codex:session".into(),
                },
                labels: BTreeMap::from([
                    ("kind".into(), "thread_spawn".into()),
                    ("name".into(), "Subagent".into()),
                ]),
                ..ThreadMetadata::new("codex:flat-child")
            })
        );

        let unrelated = codex_request(json!({"thread_id": "other-client-thread"}));
        let (call, kind) = classify_request("session", [], Some(&unrelated));
        assert_eq!(kind, None);
        assert_eq!(call.agent, None);
        assert_eq!(call.thread, None);
    }

    #[test]
    fn codex_header_metadata_precedes_body_metadata() {
        let request = codex_request(json!({
            "thread_id": "body-thread",
            "x-codex-turn-metadata": json!({
                "thread_id": "body-thread",
                "thread_source": "user"
            }).to_string(),
            "x-codex-window-id": "body-thread:0"
        }));
        let (call, _) = classify_request(
            "session",
            [(
                "x-codex-turn-metadata",
                r#"{"thread_id":"header-thread","thread_source":"user"}"#,
            )],
            Some(&request),
        );
        assert_eq!(call.thread.unwrap().id, "codex:header-thread");

        let malformed = codex_request(json!({
            "thread_id": "body-thread",
            "x-codex-turn-metadata": json!({
                "thread_id": "body-thread",
                "thread_source": "user"
            }).to_string()
        }));
        let (call, kind) = classify_request(
            "session",
            [("x-codex-turn-metadata", "malformed")],
            Some(&malformed),
        );
        assert_eq!(kind, None);
        assert_eq!(call.agent, None);
        assert_eq!(call.thread, None);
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
    fn correlation_ids_belong_to_the_selected_agent() {
        let claude = ("user-agent", "claude-cli/2.0");
        let request = ("X-Client-Request-Id", " request ");
        let (mut call, _) = classify_request("session", [claude, request, request], None);
        assert_eq!(call.links.client_request_id.as_deref(), Some("request"));
        call.links.request_id = Some("provider".into());

        let codex = (
            "x-codex-turn-metadata",
            r#"{"thread_id":"session","thread_source":"user","turn_id":"turn"}"#,
        );
        let _ = classify_call("session", &[claude, request, codex], Some(&mut call));
        assert_eq!(call.agent.as_deref(), Some("codex"));
        assert_eq!(call.links.turn_id.as_deref(), Some("turn"));
        assert_eq!(call.links.client_request_id, None);
        assert_eq!(call.links.request_id.as_deref(), Some("provider"));

        let conflict = ("x-client-request-id", "different");
        let _ = classify_call("session", &[claude, request, conflict], Some(&mut call));
        assert_eq!(call.agent.as_deref(), Some("claude"));
        assert_eq!(call.links.client_request_id, None);
        assert_eq!(call.links.turn_id, None);
    }

    #[test]
    fn stored_thread_limits_prompt_inference_to_its_own_agent() {
        let (mut call, _) = classify_request("session", [], None);
        call.user_agent = Some("codex-cli/1.0".into());
        call.thread = Some(ThreadMetadata::new("claude:worker"));
        let prompt = Message::text(
            Role::User,
            "You are performing a CONTEXT CHECKPOINT COMPACTION. Create a summary.",
        );
        assert_eq!(classify_record(&call, None, Some(&prompt)), (None, None));
        let prompt = Message::text(
            Role::User,
            "Your task is to create a detailed summary of the conversation so far",
        );
        assert_eq!(
            classify_record(&call, None, Some(&prompt)),
            (Some("claude"), Some(CallKind::Compaction))
        );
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
    fn antigravity_compaction_prompt_takes_priority_over_title_instructions() {
        let mut request = ModelRequest::builder()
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

        request.messages[1] = Message::text(
            Role::User,
            concat!(
                "You have been working on the task described above but have not yet completed it. ",
                "Wrap your response in <summary></summary> tags."
            ),
        );
        let (call, kind) = classify_request("session", [], Some(&request));
        assert_eq!(kind, Some(CallKind::Compaction));
        assert_eq!(call.agent.as_deref(), Some("antigravity"));
    }
}

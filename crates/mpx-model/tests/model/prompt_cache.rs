use std::collections::BTreeSet;

use mpx_model::{
    Message, ModelRequest, Protocol,
    prompt_cache::{PromptBoundary, PromptGap},
};

#[test]
fn a_prompt_boundary_depends_on_the_previous_response_but_ignores_storage_policy() {
    let mut request = ModelRequest::builder()
        .model("m")
        .messages([Message::user("continue")])
        .previous_response_id("first")
        .build();
    let mark = PromptBoundary::bind(&request, PromptGap::Message(0)).unwrap();
    request
        .extensions
        .insert_wire_field(Protocol::Responses, "store", false);
    assert!(mark.matches(&request));
    request.previous_response_id = Some("second".into());
    assert!(!mark.matches(&request));
}

#[test]
fn wire_placement_cannot_revalidate_an_edited_prefix() {
    let mut request = ModelRequest::new("m", [Message::user("a"), Message::user("b")]);
    let prefix = PromptGap::Message(0);
    let end = PromptGap::Message(1);
    let missing = PromptGap::Message(2);
    let bound = PromptBoundary::bind_all(&request, &BTreeSet::from([prefix, end, missing]));
    assert_eq!(bound.len(), 2);
    assert_eq!(
        bound[&prefix],
        PromptBoundary::bind(&request, prefix).unwrap()
    );
    let mark = bound[&end].clone().with_wire_origin(true, Some([42; 32]));
    assert_eq!(mark.prefix_digest(), bound[&end].prefix_digest());
    assert_eq!(mark.required_wire_layout(), Some([42; 32]));

    request.messages[1] = Message::user("changed");
    assert!(bound[&prefix].matches(&request));
    assert!(!mark.matches(&request));
    assert!(!mark.clone().with_wire_origin(false, None).matches(&request));
    let rebound = mark.rebind(&request).unwrap();
    assert!(rebound.matches(&request));
    assert!(rebound.is_message_mark());
    assert!(!rebound.has_wire_origin());
    assert_eq!(rebound.required_wire_layout(), None);
}

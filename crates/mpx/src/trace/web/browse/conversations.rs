use mpx_store::Sqlite;
use topcoat::{
    context::Cx,
    view::{View, view},
};

use super::super::transcript::{conversation_url, session_subagent_links};
use crate::OWNER;

pub(super) struct Conversation {
    href: String,
    subagents: Vec<(String, String)>,
}

pub(super) async fn load(
    store: &Sqlite,
    session_id: &str,
) -> mpx_store::Result<Option<Conversation>> {
    let Some(key) = store.session_conversation(OWNER, session_id).await? else {
        return Ok(None);
    };
    Ok(Some(Conversation {
        href: conversation_url(&key, None),
        subagents: session_subagent_links(store, &key).await?,
    }))
}

pub(super) fn section(cx: &Cx, Conversation { href, subagents }: Conversation) -> impl View {
    let count = subagents.len();
    let action = if count == 0 {
        "Open conversation"
    } else {
        "Main transcript"
    };
    view! {
        <section id="conversations" class="panel scroll-mt-4" aria-labelledby="conversations-title" tabindex="-1">
            <div class="flex flex-wrap items-center justify-between gap-x-6 gap-y-2 px-4 py-3 sm:px-5">
                <h2 id="conversations-title" class="section-title">"Conversation"</h2>
                <a class="button button-primary inline-flex items-center gap-2" href=(href)>
                    (action)
                    <span aria-hidden="true">"→"</span>
                </a>
            </div>
            if count > 0 {
                <div class="border-t border-edge px-4 py-3 sm:px-5">
                    <h3 class="mb-1 field-label">
                        (count) (if count == 1 { " subagent" } else { " subagents" })
                    </h3>
                    <ul class="grid gap-x-4 sm:grid-cols-2">
                        for (href, label) in subagents {
                            <li class="min-w-0">
                                <a class="trace-link flex min-h-11 items-center justify-between gap-3 rounded-md px-2 py-1.5 text-sm hover:bg-raised" href=(href)>
                                    <span class="min-w-0 wrap-anywhere">(label)</span>
                                    <span aria-hidden="true" class="text-muted">"→"</span>
                                </a>
                            </li>
                        }
                    </ul>
                </div>
            }
        </section>
    }
}

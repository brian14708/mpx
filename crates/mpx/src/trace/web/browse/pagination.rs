use serde::Deserialize;
use topcoat::{
    Result,
    context::Cx,
    router::error::bad_request,
    view::{View, view},
};

use super::{identifier, url};

pub(super) const PAGE_SIZE: usize = 20;

#[derive(Debug, Default, Deserialize)]
pub(super) struct PageQuery {
    before: Option<String>,
    before_id: Option<String>,
    after: Option<String>,
    after_id: Option<String>,
}

#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) enum Direction {
    Older,
    Newer,
}

pub(super) struct Boundary {
    pub(super) direction: Direction,
    pub(super) started_at: u64,
    pub(super) id: String,
}

impl PageQuery {
    pub(super) fn boundary(&self) -> Result<Option<Boundary>> {
        let (direction, time, id) =
            match (&self.before, &self.before_id, &self.after, &self.after_id) {
                (None, None, None, None) => return Ok(None),
                (Some(time), Some(id), None, None) => (Direction::Older, time, id),
                (None, None, Some(time), Some(id)) => (Direction::Newer, time, id),
                _ => return Err(bad_request("Invalid pagination cursor.").into()),
            };
        identifier(id)?;
        Ok(Some(Boundary {
            direction,
            started_at: time
                .parse()
                .map_err(|_| bad_request("Invalid pagination cursor."))?,
            id: id.clone(),
        }))
    }
}

pub(super) type Position<'a> = (Direction, u64, &'a str);

pub(super) fn page_url<'a>(
    path: &str,
    pairs: impl IntoIterator<Item = (&'a str, &'a str)>,
    position: Option<Position<'a>>,
) -> String {
    let Some((direction, time, id)) = position else {
        return url(path, pairs);
    };
    let (time_key, id_key) = match direction {
        Direction::Older => ("before", "before_id"),
        Direction::Newer => ("after", "after_id"),
    };
    let time = time.to_string();
    let mut pairs = pairs.into_iter();
    url(
        path,
        std::iter::from_fn(|| pairs.next()).chain([(time_key, time.as_str()), (id_key, id)]),
    )
}

pub(super) struct Pagination {
    count: usize,
    newest: Option<String>,
    newer: Option<String>,
    older: Option<String>,
}

impl Pagination {
    pub(super) fn new<T>(
        rows: &mut Vec<T>,
        boundary: Option<&Boundary>,
        key: impl Fn(&T) -> (u64, &str),
        make_url: impl Fn(Option<Position<'_>>) -> String,
    ) -> Self {
        let more = rows.len() > PAGE_SIZE;
        rows.truncate(PAGE_SIZE);
        let (has_newer, has_older) = match boundary.map(|boundary| boundary.direction) {
            Some(Direction::Newer) => {
                rows.reverse();
                (more, true)
            }
            Some(Direction::Older) => (true, more),
            None => (false, more),
        };
        let link = |row: &T, direction| {
            let (time, id) = key(row);
            make_url(Some((direction, time, id)))
        };
        Self {
            count: rows.len(),
            newest: (has_newer || (rows.is_empty() && boundary.is_some())).then(|| make_url(None)),
            newer: rows
                .first()
                .filter(|_| has_newer)
                .map(|row| link(row, Direction::Newer)),
            older: rows
                .last()
                .filter(|_| has_older)
                .map(|row| link(row, Direction::Older)),
        }
    }

    pub(super) fn controls(
        &self,
        cx: &Cx,
        label: &'static str,
        noun: &'static str,
        footer: bool,
    ) -> impl View + use<> {
        let Self {
            count,
            newest,
            newer,
            older,
        } = self;
        let count = *count;
        let plural = if count == 1 { "" } else { "s" };
        let (newest, newer, older) = (newest.clone(), newer.clone(), older.clone());
        let cx = cx.clone();
        view! {
            if newest.is_some() || older.is_some() {
                <nav class="pagination" aria-label=(label)>
                    if !footer {
                        <p class="section-meta">(count) " " (noun) (plural) " on this page"</p>
                    }
                    <div class="pagination-links">
                        if let Some(href) = newest {
                            <a class="button" href=(href)>"Newest"</a>
                        }
                        if let Some(href) = newer {
                            <a class="button" href=(href) rel="prev"><span aria-hidden="true">"←"</span> "Newer"</a>
                        }
                        if let Some(href) = older {
                            <a class="button" href=(href) rel="next">"Older" <span aria-hidden="true">"→"</span></a>
                        }
                    </div>
                </nav>
            }
        }
    }
}

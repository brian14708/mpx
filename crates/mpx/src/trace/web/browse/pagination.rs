use serde::Deserialize;
use topcoat::{
    Result,
    context::Cx,
    router::error::bad_request,
    view::{View, view},
};

use super::{identifier, url};

pub(in crate::trace::web) const PAGE_SIZE: usize = 20;

#[derive(Debug, Default, Deserialize)]
pub(in crate::trace::web) struct PageQuery {
    before: Option<String>,
    before_id: Option<String>,
    after: Option<String>,
    after_id: Option<String>,
}

#[derive(Clone, Copy, PartialEq, Eq)]
pub(in crate::trace::web) enum Direction {
    Older,
    Newer,
}

pub(in crate::trace::web) struct Boundary {
    pub(in crate::trace::web) direction: Direction,
    pub(in crate::trace::web) started_at: u64,
    pub(in crate::trace::web) id: String,
}

impl PageQuery {
    pub(in crate::trace::web) fn boundary(&self) -> Result<Option<Boundary>> {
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

pub(in crate::trace::web) type Position<'a> = (Direction, u64, &'a str);

pub(in crate::trace::web) fn page_url<'a>(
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

pub(in crate::trace::web) struct Pagination {
    newest: Option<String>,
    newer: Option<String>,
    older: Option<String>,
}

impl Pagination {
    pub(in crate::trace::web) fn new<T>(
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

    pub(in crate::trace::web) fn controls(&self, cx: &Cx) -> impl View + use<> {
        let Self {
            newest,
            newer,
            older,
        } = self;
        let (newest, newer, older) = (newest.clone(), newer.clone(), older.clone());
        let cx = cx.clone();
        view! {
            if newest.is_some() || older.is_some() {
                <nav class="pagination" aria-label="Pages">
                    <div class="pagination-links">
                        if let Some(href) = newest {
                            <a class="btn" href=(href)>"Newest"</a>
                        }
                        if let Some(href) = newer {
                            <a class="btn" href=(href) rel="prev"><span aria-hidden="true">"←"</span> "Newer"</a>
                        }
                        if let Some(href) = older {
                            <a class="btn" href=(href) rel="next">"Older" <span aria-hidden="true">"→"</span></a>
                        }
                    </div>
                </nav>
            }
        }
    }
}

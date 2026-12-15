/// Finds the base ID of a model with a valid full-year date suffix.
///
/// Recognizes YYYY-MM-DD and YYYYMMDD after a dash, at sign, or colon.
#[must_use]
pub(crate) fn snapshot_base(model: &str) -> Option<&str> {
    [11, 9].into_iter().find_map(|length| {
        let (base, suffix) = model.split_at_checked(model.len().checked_sub(length)?)?;
        let date = suffix.strip_prefix(['-', '@', ':'])?;
        let (year, month, day) = if length == 11 {
            (date.get(..4)?, date.get(5..7)?, date.get(8..)?)
        } else {
            (date.get(..4)?, date.get(4..6)?, date.get(6..)?)
        };
        if length == 11 && (date.as_bytes()[4] != b'-' || date.as_bytes()[7] != b'-') {
            return None;
        }
        let year = year.parse().ok()?;
        let month = time::Month::try_from(month.parse::<u8>().ok()?).ok()?;
        time::Date::from_calendar_date(year, month, day.parse().ok()?).ok()?;
        Some(base)
    })
}

pub(crate) fn normalize(provider: &str, id: &str) -> String {
    let lower = id.trim().to_ascii_lowercase();
    let id = lower
        .strip_prefix(provider)
        .and_then(|id| id.strip_prefix('/'))
        .unwrap_or(&lower);
    let id = if provider == "google" {
        id.strip_prefix("models/")
            .or_else(|| {
                let (_, model) = id
                    .strip_prefix("projects/")?
                    .rsplit_once("/publishers/google/models/")?;
                Some(model)
            })
            .unwrap_or(id)
    } else {
        id
    };
    let id = snapshot_base(id)
        .filter(|base| !base.is_empty())
        .unwrap_or(id);
    let bytes = id.as_bytes();
    id.char_indices()
        .map(|(i, ch)| {
            if matches!(ch, '.' | 'p')
                && i > 0
                && bytes[i - 1].is_ascii_digit()
                && bytes.get(i + 1).is_some_and(u8::is_ascii_digit)
            {
                '-'
            } else {
                ch
            }
        })
        .collect()
}

/// Delimited base IDs and whether they have a valid serving suffix. Limit
/// each scan to the longest indexed ID and preserve any vendor namespace.
pub(crate) fn variant_bases(model: &str, max_len: usize) -> impl Iterator<Item = (&str, bool)> {
    let vendor_end = model.rfind('/');
    // A bare separator is not a prefix or suffix. Compute these boundaries
    // once so repeated separators don't cause rescans of the entire name.
    let first = model.bytes().position(|b| !is_variant_separator(b));
    let last = model.bytes().rposition(|b| !is_variant_separator(b));
    let starts = model
        .bytes()
        .enumerate()
        .take_while(|&(_, b)| b != b'/')
        .filter_map(|(i, b)| is_variant_separator(b).then_some(i + 1));
    std::iter::once(0).chain(starts).flat_map(move |start| {
        let tail = &model[start..];
        let ends = tail
            .bytes()
            .enumerate()
            .take(max_len.saturating_add(1))
            .filter_map(|(i, b)| is_variant_separator(b).then_some(i))
            .chain((tail.len() <= max_len).then_some(tail.len()));
        ends.filter_map(move |end| {
            if end == 0 || vendor_end.is_some_and(|slash| start + end <= slash) {
                return None;
            }
            let (base, suffix) = tail.split_at(end);
            let has_affix =
                first.is_some_and(|i| start > i) || last.is_some_and(|i| start + end <= i);
            has_affix.then(|| (base, !looks_like_date_suffix(suffix)))
        })
    })
}

fn looks_like_date_suffix(suffix: &str) -> bool {
    let bytes = suffix.as_bytes();
    let four = |range: std::ops::Range<usize>| {
        bytes
            .get(range)
            .is_some_and(|digits| digits.iter().all(u8::is_ascii_digit))
    };
    (bytes.len() >= 11
        && is_variant_separator(bytes[0])
        && four(1..5)
        && bytes[5] == b'-'
        && four(6..8)
        && bytes[8] == b'-'
        && four(9..11))
        || (bytes.len() >= 9 && is_variant_separator(bytes[0]) && four(1..9))
}

const fn is_variant_separator(byte: u8) -> bool {
    matches!(byte, b'-' | b'_' | b'/' | b':' | b'@' | b'+' | b'.')
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn strips_valid_dates_and_preserves_other_suffixes() {
        assert_eq!(snapshot_base("model@20240229"), Some("model"));
        assert_eq!(snapshot_base("model:2024-02-29"), Some("model"));
        assert_eq!(snapshot_base("model-20250229"), None);
        assert_eq!(snapshot_base("custom-123é456"), None);
        assert_eq!(
            normalize("relay", "maker/Model-1p2:free"),
            "maker/model-1-2:free"
        );
    }

    #[test]
    fn recognizes_delimited_model_variants() {
        let matches = |model| variant_bases(model, 32).any(|item| item == ("model-1.2-base", true));
        for model in [
            "tenant-model-1.2-base",
            "model-1.2-base-serving",
            "tenant-model-1.2-base-serving",
            "route-tenant-model-1.2-base",
            "model-1.2-base-serving-node",
            "ft:tenant:model-1.2-base:customer",
        ] {
            assert!(matches(model), "{model}");
        }
        for model in [
            "model-1.2-baseline",
            "prefixmodel-1.2-base",
            "model-1.2-basetenant",
            "route/model-1.2-base",
            "model-1.2-base/other",
            "model-1.2-base-",
            "model-1.2-base-2026-99-99",
        ] {
            assert!(!matches(model), "{model}");
        }
    }
}

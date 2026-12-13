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
}

//! Helpers shared by the redaction contract tests and benches.

use mpx_redact::Matcher;

/// Matches email addresses with an ASCII-only pattern.
pub(crate) fn email_matcher() -> Matcher {
    Matcher::regex(
        r"[A-Za-z0-9_%+-]+(?:\.[A-Za-z0-9_%+-]+)*@(?:[A-Za-z0-9](?:[A-Za-z0-9-]*[A-Za-z0-9])?\.)+[A-Za-z]{2,63}",
    )
    .unwrap()
}

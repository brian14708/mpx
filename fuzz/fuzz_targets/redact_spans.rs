//! Checks compiled literal-mask rules (Aho-Corasick) and custom detectors
//! against a reference model.
#![no_main]

use std::{cmp::Reverse, ops::Range};

use arbitrary::Arbitrary;
use libfuzzer_sys::fuzz_target;
use mpx_fuzz::redact::{
    DetectorSpec, MAX_RULES, MAX_TOKENS, assert_map_consistent, assert_mask_error,
    assert_restores, map_mappings, merge_spans, pick,
};
use mpx_redact::{Error, Matcher, Redactor, Replacement, Rules};

#[derive(Debug, Arbitrary)]
enum Piece {
    Needle(u8),
    Text(String),
}

#[derive(Debug, Arbitrary)]
struct Input {
    /// Literal needles and their permanent masks.
    needles: Vec<(String, String)>,
    text: Vec<Piece>,
    detectors: Vec<DetectorSpec>,
    cuts: Vec<u16>,
}

/// Replaces sorted matches using leftmost-longest + rule-index tie-breaking.
fn reference(
    text: &str,
    mut matches: Vec<(Range<usize>, usize, &str)>,
) -> (String, Vec<(String, String)>) {
    matches.sort_by_key(|(span, rule_idx, _)| (span.start, Reverse(span.end), *rule_idx));
    let mut merged: Vec<(Range<usize>, &str)> = Vec::with_capacity(matches.len());
    for (span, _, mask) in matches {
        match merged.last_mut() {
            Some((last, _)) if span.start < last.end => last.end = last.end.max(span.end),
            _ => merged.push((span, mask)),
        }
    }
    let mut output = String::new();
    let mut cursor = 0;
    let mut recorded = Vec::new();
    for (span, mask) in merged {
        output.push_str(&text[cursor..span.start]);
        output.push_str(mask);
        recorded.push((text[span.clone()].to_owned(), mask.to_owned()));
        cursor = span.end;
    }
    output.push_str(&text[cursor..]);
    recorded.sort();
    recorded.dedup();
    (output, recorded)
}

/// Finds every occurrence, including overlapping ones, by checking each char boundary.
fn occurrences(text: &str, needle: &str) -> Vec<Range<usize>> {
    text.char_indices()
        .map(|(start, _)| start)
        .filter(|&start| text[start..].starts_with(needle))
        .map(|start| start..start + needle.len())
        .collect()
}

fn valid(text: &str, span: &Range<usize>) -> bool {
    !span.is_empty() && text.get(span.clone()).is_some()
}

fuzz_target!(|input: Input| {
    let needles: Vec<(&str, &str)> = input
        .needles
        .iter()
        .take(MAX_RULES)
        .filter(|(needle, _)| !needle.is_empty())
        .map(|(needle, mask)| (needle.as_str(), mask.as_str()))
        .collect();
    let mut text = String::new();
    for piece in input.text.iter().take(MAX_TOKENS) {
        match piece {
            Piece::Needle(index) => {
                if let Some((needle, _)) = pick(&needles, *index) {
                    text.push_str(needle);
                }
            }
            Piece::Text(value) => text.push_str(value),
        }
    }

    // Permanent literal masks never collide in a fresh redactor, so the output is exact.
    let rules = Rules::new(
        needles
            .iter()
            .map(|(needle, mask)| (Matcher::literal(*needle), Replacement::mask(*mask))),
    );
    let matches: Vec<_> = needles
        .iter()
        .enumerate()
        .flat_map(|(rule_idx, (needle, mask))| {
            occurrences(&text, needle)
                .into_iter()
                .map(move |span| (span, rule_idx, *mask))
        })
        .collect();
    let (expected, recorded) = reference(&text, matches);
    let mut redactor = Redactor::new(&rules);
    let masked = redactor
        .mask(&text)
        .expect("literal masks in a fresh redactor succeed")
        .into_owned();
    let map = redactor.finish();
    assert_eq!(masked, expected, "literal masks of {text:?}");
    assert_eq!(map_mappings(&map), recorded);
    assert_eq!(
        map.restore(&masked),
        masked,
        "permanent masks are not restored"
    );

    // Custom detectors: `find` and masking report invalid spans or failures.
    let detectors: Vec<_> = input.detectors.iter().take(4).collect();
    let rules = Rules::new(
        detectors
            .iter()
            .map(|detector| (detector.matcher(), Replacement::marker("SECRET").unwrap())),
    );
    let mut found = Vec::new();
    let mut fails = false;
    for detector in &detectors {
        match detector.spans(&text) {
            Some(spans) => {
                fails |= spans.iter().any(|span| !valid(&text, span));
                found.extend(spans.into_iter().filter(|span| valid(&text, span)));
            }
            None => fails = true,
        }
    }
    let expected_spans = merge_spans(found);
    match rules.find(&text) {
        Ok(spans) => {
            assert!(!fails);
            assert_eq!(spans, expected_spans);
        }
        Err(error) => {
            assert!(fails);
            assert!(matches!(error, Error::DetectorFailed { .. }), "{error:?}");
        }
    }
    let mut redactor = Redactor::new(&rules);
    match redactor.mask(&text) {
        Ok(masked) => {
            assert!(!fails);
            let masked = masked.into_owned();
            let map = redactor.finish();
            assert_restores(&map, &masked, &text, &input.cuts);
            assert_map_consistent(&map);
        }
        Err(error) => {
            assert!(
                fails || !matches!(error, Error::DetectorFailed { .. }),
                "{error:?}"
            );
            assert_mask_error(&error, fails);
        }
    }
});

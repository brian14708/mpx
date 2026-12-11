//! Exercises redactor operations, failures, rollbacks, and restoration of issued outputs.
#![no_main]

use arbitrary::Arbitrary;
use libfuzzer_sys::fuzz_target;
use mpx_fuzz::redact::{assert_map_consistent, assert_mask_error, assert_restores};
use mpx_redact::{Error, Matcher, Redactor, Replacement, Rules, Slot};

#[derive(Debug, Clone, Copy, Arbitrary)]
enum Text {
    P6,
    Zero,
    P6Zero,
    Pipe,
    Unicode,
}

impl Text {
    const fn as_str(self) -> &'static str {
        match self {
            Self::P6 => "P6",
            Self::Zero => "0",
            Self::P6Zero => "P6 0",
            Self::Pipe => "|b0",
            Self::Unicode => "末 6 0 α",
        }
    }
}

#[derive(Debug, Clone, Copy, Arbitrary)]
enum RuleKind {
    Marker,
    Alias,
    Hex,
    Permanent,
}

#[derive(Debug, Arbitrary)]
enum Op {
    Reserve(Text),
    Fallback,
    Scope(u8),
    Key(Vec<u8>),
    Mask(Text),
}

fn build_rules(kind: RuleKind) -> Rules {
    let reversible = match kind {
        RuleKind::Marker | RuleKind::Permanent => Replacement::marker("SECRET").unwrap(),
        RuleKind::Alias => Replacement::template("{}", [Slot::literal("P")]).unwrap(),
        RuleKind::Hex => Replacement::template("|{}|", [Slot::base16(8)]).unwrap(),
    };
    let six = match kind {
        RuleKind::Permanent => Replacement::mask("[p]"),
        _ => reversible.clone(),
    };
    Rules::new([
        (Matcher::literal("0"), reversible),
        (Matcher::literal("6"), six),
        (Matcher::literal("blocked"), Replacement::block()),
    ])
}

fn expected(original: &str, kind: RuleKind) -> String {
    match kind {
        RuleKind::Permanent => original.replace('6', "[p]"),
        _ => original.to_owned(),
    }
}

fuzz_target!(|input: (Vec<u8>, RuleKind, Vec<Op>)| {
    let (key, kind, ops) = input;
    let rules = build_rules(kind);
    let new_redactor = || Redactor::new(&rules).with_hmac_key(&key).with_scope(&key);
    assert_eq!(
        new_redactor().mask("6").ok(),
        new_redactor().mask("6").ok(),
        "keyed replacements must be deterministic within a scope"
    );

    let mut redactor = new_redactor();
    assert!(matches!(redactor.mask("blocked"), Err(Error::Blocked)));

    let mut issued: Vec<(String, String)> = Vec::new();
    for op in ops.into_iter().take(64) {
        match op {
            Op::Reserve(text) => redactor.reserve(text.as_str()),
            Op::Fallback => {
                redactor = redactor.with_fallback(Replacement::marker("FALLBACK").unwrap());
            }
            Op::Scope(scope) => redactor = redactor.with_scope([scope]),
            Op::Key(key) => redactor = redactor.with_hmac_key(&key),
            Op::Mask(text) => {
                let original = text.as_str();
                match redactor.mask(original) {
                    Ok(masked) => issued.push((masked.into_owned(), expected(original, kind))),
                    Err(error) => assert_mask_error(&error, false),
                }
            }
        }
    }
    let map = redactor.finish();
    for (masked, expected) in &issued {
        assert_restores(&map, masked, expected, &[1, 2, 3]);
    }
    assert_map_consistent(&map);
});

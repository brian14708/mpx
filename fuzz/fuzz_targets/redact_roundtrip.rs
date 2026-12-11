//! Masks token-built fields with generated reversible rules, then checks that
//! every match was replaced, masking is deterministic, and restoration (whole,
//! chunked, and JSON-streamed) recovers the originals and treats model-style
//! output consistently.
#![no_main]

use arbitrary::Arbitrary;
use libfuzzer_sys::fuzz_target;
use mpx_fuzz::redact::{
    BuiltRules, MAX_FIELDS, NoiseToken, RuleSpec, SessionSpec, Token, assert_all_masked,
    assert_map_consistent, assert_mask_error, assert_restore_consistent, assert_restores,
    map_mappings, render_field, render_noise,
};
use mpx_redact::Redactor;

#[derive(Debug, Arbitrary)]
struct Input {
    rules: Vec<RuleSpec>,
    session: SessionSpec,
    fields: Vec<Vec<Token>>,
    noise: Vec<NoiseToken>,
    cuts: Vec<u16>,
}

type Outcome = Vec<Result<String, String>>;

fn mask_fields(redactor: &mut Redactor<'_>, built: &BuiltRules, fields: &[String]) -> Outcome {
    for field in fields {
        redactor.reserve(field);
    }
    fields
        .iter()
        .map(|field| {
            redactor
                .mask(field)
                .map(std::borrow::Cow::into_owned)
                .map_err(|error| {
                    assert_mask_error(&error, built.can_fail);
                    format!("{error:?}")
                })
        })
        .collect()
}

fuzz_target!(|input: Input| {
    let built = BuiltRules::new(&input.rules, false);
    let fields: Vec<String> = input
        .fields
        .iter()
        .take(MAX_FIELDS)
        .map(|tokens| render_field(tokens, &built.samples))
        .collect();

    let mut redactor = input.session.build(&built.rules, false);
    let outcome = mask_fields(&mut redactor, &built, &fields);
    let map = redactor.finish();

    let mut again = input.session.build(&built.rules, false);
    assert_eq!(
        mask_fields(&mut again, &built, &fields),
        outcome,
        "masking must be deterministic for a key and scope"
    );
    let again_map = again.finish();
    assert_eq!(map_mappings(&again_map), map_mappings(&map));

    for (original, masked) in fields.iter().zip(&outcome) {
        if let Ok(masked) = masked {
            assert_all_masked(&map, original, &built.rules);
            assert_restores(&map, masked, original, &input.cuts);
        }
    }
    assert_map_consistent(&map);

    // Model output echoes, truncates, and damages replacements next to arbitrary text.
    let noise = render_noise(&input.noise, &map);
    assert_restore_consistent(&map, &noise, &input.cuts);
});

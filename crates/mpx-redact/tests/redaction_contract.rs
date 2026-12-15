//! Public API redaction contracts.

use std::fmt::Write as _;

use mpx_redact::{Error, Matcher, Redactor, Replacement, Rules, Slot};

mod common;
use common::email_matcher;

fn tagged(matcher: Matcher) -> Rules {
    Rules::new([(matcher, Replacement::marker("SECRET").unwrap())])
}

#[test]
fn marker_kinds_require_nonempty_uppercase_ascii_names() {
    for kind in ["", "bad", "A-B", "A B", "É", "A{B}"] {
        assert!(matches!(
            Replacement::marker(kind),
            Err(Error::InvalidTemplate { .. })
        ));
    }
    let rules = Rules::new([(
        Matcher::literal("sample"),
        Replacement::marker("API_KEY").unwrap(),
    )]);
    let mut redactor = Redactor::new(&rules);
    let masked = redactor.mask("sample").unwrap().into_owned();
    let map = redactor.finish();
    assert!(masked.starts_with("{{API_KEY_"));
    assert!(masked.ends_with("}}"));
    assert_eq!(map.restore(&masked), "sample");
}

#[test]
fn custom_generators_cannot_rewrite_template_text_or_earlier_slots() {
    let reset = Slot::custom(|_, _, output| {
        assert_eq!(output, "");
        output.clear();
        output.push_str("second");
    });

    let mask = Replacement::template("<{}:{}>", [Slot::literal("first"), reset]).unwrap();
    let rules = Rules::new([(Matcher::literal("secret"), mask)]);
    let mut redactor = Redactor::new(&rules);
    let masked = redactor.mask("secret").unwrap().into_owned();
    assert_eq!(masked, "<first:second>");
    assert_eq!(redactor.finish().restore(&masked), "secret");
}

#[test]
fn templates_seed_each_slot_separately() {
    let digits = Replacement::template("{}_{}", [Slot::digits(6), Slot::digits(6)])
        .unwrap()
        .permanent();
    let rules = Rules::new([(Matcher::literal("secret"), digits)]);
    let mut redactor = Redactor::new(&rules);
    let masked = redactor.mask("secret").unwrap().into_owned();
    let (first, second) = masked.split_once('_').unwrap();
    for slot in [first, second] {
        assert_eq!(slot.len(), 6);
        assert!(slot.bytes().all(|byte| byte.is_ascii_digit()));
    }
    assert_ne!(first, second);
    assert_eq!(redactor.mask("secret").unwrap(), masked);
    assert_eq!(redactor.finish().restore(&masked), masked);
}

#[test]
fn custom_generators_receive_their_slot_index() {
    let slot = Slot::custom(|seed, slot_idx, output| {
        write!(output, "{seed:?}:{slot_idx}").unwrap();
    });
    let replacement =
        Replacement::template("<{}|{}|{}>", [slot.clone(), slot.clone(), slot]).unwrap();
    let rules = Rules::new([(Matcher::literal("secret"), replacement)]);
    let masked = Redactor::new(&rules).mask("secret").unwrap().into_owned();
    let parts: Vec<_> = masked
        .trim_start_matches('<')
        .trim_end_matches('>')
        .split('|')
        .map(|part| part.rsplit_once(':').unwrap())
        .collect();
    assert_eq!(parts.len(), 3);
    assert_eq!([parts[0].1, parts[1].1, parts[2].1], ["0", "1", "2"]);
    assert_eq!(parts[0].0, parts[1].0);
    assert_eq!(parts[1].0, parts[2].0);
}

#[test]
fn replacement_map_records_permanent_masks_in_the_forward_direction() {
    let permanent = Replacement::template("<{}>", [Slot::literal("masked")])
        .unwrap()
        .permanent();
    let rules = Rules::new([
        (Matcher::literal("first"), permanent.clone()),
        (Matcher::literal("second"), permanent),
        (Matcher::literal("third"), Replacement::mask("")),
    ]);
    let mut redactor = Redactor::new(&rules);
    assert_eq!(
        redactor.mask("first second third first").unwrap(),
        "<masked> <masked>  <masked>"
    );
    let map = redactor.finish();
    assert!(map.is_empty());
    assert_eq!(map.get("<masked>"), None);
    assert_eq!(
        map.forward_entries().collect::<Vec<_>>(),
        [("first", "<masked>"), ("second", "<masked>"), ("third", "")]
    );
}

#[test]
fn fixed_masks_can_be_reversible_or_permanent() {
    let reversible = Replacement::template("<{}>", [Slot::literal("fixed")]).unwrap();
    let rules = Rules::new([
        (Matcher::literal("first"), reversible.clone()),
        (Matcher::literal("second"), reversible),
        (Matcher::literal("last"), Replacement::mask("[removed]")),
    ]);
    let mut redactor = Redactor::new(&rules).with_fallback(Replacement::marker("SECRET").unwrap());
    let masked = redactor.mask("first second last").unwrap().into_owned();
    let map = redactor.finish();
    assert!(masked.starts_with("<fixed> {{SECRET_"));
    assert_eq!(map.restore(&masked), "first second [removed]");
    assert_eq!(map.get("<fixed>"), Some("first"));
    assert_eq!(map.get("[removed]"), None);
}

#[test]
fn permanent_templates_and_reversible_replacements_cannot_share_an_alias() {
    let reversible = Replacement::template("{}", [Slot::literal("alias")]).unwrap();
    let permanent = Replacement::template("<{}>", [Slot::literal("alias")])
        .unwrap()
        .permanent();
    let rules = Rules::new([
        (Matcher::literal("reversible"), reversible),
        (Matcher::literal("permanent"), permanent),
    ]);
    for (input, prefix) in [
        ("permanent reversible", "<alias>"),
        ("reversible permanent", "alias"),
    ] {
        let mut redactor =
            Redactor::new(&rules).with_fallback(Replacement::marker("SECRET").unwrap());
        let masked = redactor.mask(input).unwrap().into_owned();
        let map = redactor.finish();
        let (first, fallback) = masked.split_once(' ').unwrap();
        assert_eq!(first, prefix);
        assert!(fallback.starts_with("{{SECRET_"));
        let restored = map.restore(&masked);
        if first == "<alias>" {
            assert_eq!(restored, "<alias> reversible");
        } else {
            assert_eq!(restored, format!("reversible {fallback}"));
        }
    }

    let mut redactor = Redactor::new(&rules);
    assert!(matches!(
        redactor.mask("permanent reversible"),
        Err(Error::ReplacementUnavailable { .. })
    ));
    assert_eq!(redactor.mask("permanent").unwrap(), "<alias>");
    assert!(matches!(
        redactor.mask("reversible"),
        Err(Error::ReplacementUnavailable { .. })
    ));
}

#[test]
fn custom_detectors_return_ranges_and_leave_no_mappings_on_failure() {
    let text = "aé末zé";
    let failing = [
        Matcher::custom(|_| {
            Err(Error::DetectorFailed {
                message: "detector failure".to_owned(),
            })
        }),
        Matcher::custom(|_| Ok(std::iter::once(2..3).collect())), // Inside the two-byte character.
        Matcher::custom(|_| Ok(std::iter::once(1..99).collect())),
    ];
    for detector in failing {
        let rules = tagged(detector);
        assert!(matches!(
            rules.find(text),
            Err(Error::DetectorFailed { .. })
        ));
        let mut redactor = Redactor::new(&rules);
        assert!(matches!(
            redactor.reserve_unmasked(text),
            Err(Error::DetectorFailed { .. })
        ));
        assert!(matches!(
            redactor.mask(text),
            Err(Error::DetectorFailed { .. })
        ));
        assert!(redactor.finish().is_empty());
    }
    let rules = tagged(Matcher::custom(|text| {
        Ok(text
            .match_indices('é')
            .map(|(start, value)| start..start + value.len())
            .collect())
    }));
    assert_eq!(rules.find(text).unwrap(), [1..3, 7..9]);
    let mut redactor = Redactor::new(&rules);
    let masked = redactor.mask(text).unwrap().into_owned();
    assert!(!masked.contains('é'));
    assert_eq!(redactor.finish().restore(&masked), text);
}

#[test]
fn block_matches_are_merged_and_ordered_like_other_ranges() {
    let rules = Rules::new([
        (Matcher::literal("bc"), Replacement::block()),
        (Matcher::literal("abcd"), Replacement::mask("MASK")),
        (Matcher::literal("de"), Replacement::mask("MASK")),
    ]);
    assert_eq!(rules.find("abcde bc").unwrap(), [0..5, 6..8]);
    assert!(matches!(
        Redactor::new(&rules).mask("abcde"),
        Err(Error::Blocked)
    ));
}

#[test]
fn block_takes_precedence_over_an_overlapping_literal() {
    let rules = Rules::new([
        (
            Matcher::literal("allowed"),
            Replacement::marker("SECRET").unwrap(),
        ),
        (Matcher::literal("secret-ID"), Replacement::mask("removed")),
        (Matcher::literal("ID"), Replacement::block()),
    ]);
    let mut redactor = Redactor::new(&rules);
    assert!(matches!(
        redactor.mask("allowed secret-ID"),
        Err(Error::Blocked)
    ));
    assert_eq!(redactor.mask("unmatched").unwrap(), "unmatched");
    assert!(redactor.finish().is_empty());
}

#[test]
fn builtin_rules_merge_overlapping_url_password_and_email() {
    let original = "https://alice:demo-pass@example.org/db";
    let rules = Rules::builtin();
    let mut redactor = Redactor::new(&rules);
    let masked = redactor.mask(original).unwrap().into_owned();
    let map = redactor.finish();
    let suffix = masked
        .strip_prefix("https://alice:{{EMAIL_")
        .and_then(|tag| tag.strip_suffix("}}/db"))
        .unwrap();
    assert_eq!(suffix.len(), 8);
    assert!(
        suffix
            .bytes()
            .all(|byte| byte.is_ascii_lowercase() || (b'2'..=b'7').contains(&byte))
    );
    assert_eq!(map.len(), 1);
    assert_eq!(map.restore(&masked), original);
}

#[test]
fn builtin_rules_are_composable_with_custom_rules() {
    let rules = Rules::builtin().with(
        Matcher::literal("PROJECT-NIGHTJAR"),
        Replacement::marker("CODENAME").unwrap(),
    );
    let original = "PROJECT-NIGHTJAR owned by alice@example.org";
    let mut redactor = Redactor::new(&rules);
    let masked = redactor.mask(original).unwrap().into_owned();
    let map = redactor.finish();
    assert!(masked.contains("{{CODENAME_"));
    assert!(masked.contains("{{EMAIL_"));
    assert_eq!(map.restore(&masked), original);
}

#[test]
fn generates_repeated_slots_and_wide_outputs() {
    let mut entries: Vec<_> = (0..2048).map(|index| format!("word{index}")).collect();
    entries.insert(1, String::from("word0"));
    let words = Slot::wordlist(entries).unwrap();
    let alias = Replacement::template("{}-{}@example.com", [words.clone(), words.clone()]).unwrap();
    let marker =
        Replacement::template("<{}-{}-{}>", [words.clone(), words.clone(), words]).unwrap();
    let wide = Replacement::template("<{}-{}>", [Slot::base16(16), Slot::base16(16)]).unwrap();
    let rules = Rules::new([(Matcher::literal("secret"), alias)]);
    let masked = Redactor::new(&rules).mask("secret").unwrap().into_owned();
    assert_ne!(masked, "");
    let rules = Rules::new([(Matcher::literal("secret"), marker)]);
    assert!(Redactor::new(&rules).mask("secret").is_ok());
    let rules = Rules::new([(Matcher::literal("secret"), wide)]);
    assert!(Redactor::new(&rules).mask("secret").is_ok());
}

fn region_slot() -> Slot {
    Slot::custom(|seed, _, output| {
        output.push_str(if seed[0].is_multiple_of(2) {
            "north"
        } else {
            "sud"
        });
    })
}

#[test]
fn aliases_and_replacements_use_explicit_generator_bindings() {
    let mask = Replacement::template("user-{}-{}", [region_slot(), Slot::digits(4)]).unwrap();
    let rules = Rules::new([(email_matcher(), mask)]);
    let original = "a@example.org";
    let mut redactor = Redactor::new(&rules);
    let alias = redactor.mask(original).unwrap().into_owned();
    let (region, serial) = alias
        .strip_prefix("user-")
        .unwrap()
        .split_once('-')
        .unwrap();
    assert!(["north", "sud"].contains(&region));
    assert_eq!(serial.len(), 4);
    assert!(serial.bytes().all(|byte| byte.is_ascii_digit()));
    assert_eq!(redactor.finish().restore(&alias), original);
    assert!(matches!(
        Replacement::template("<{}>", []),
        Err(Error::InvalidTemplate { .. })
    ));
}

#[test]
fn keyed_replacements_are_stable_within_a_scope() {
    let rules = tagged(Matcher::literal("secret"));
    let first = Redactor::new(&rules)
        .with_hmac_key(b"gateway-secret")
        .with_scope("session-a")
        .mask("secret")
        .unwrap()
        .into_owned();
    let repeat = Redactor::new(&rules)
        .with_hmac_key(b"gateway-secret")
        .with_scope("session-a")
        .mask("secret")
        .unwrap()
        .into_owned();
    let other_scope = Redactor::new(&rules)
        .with_hmac_key(b"gateway-secret")
        .with_scope("session-b")
        .mask("secret")
        .unwrap()
        .into_owned();
    let other_key = Redactor::new(&rules)
        .with_hmac_key(b"other-secret")
        .with_scope("session-a")
        .mask("secret")
        .unwrap()
        .into_owned();

    assert_eq!(first, repeat);
    assert_ne!(first, other_scope);
    assert_ne!(first, other_key);
}

#[test]
fn reserved_aliases_use_the_enabled_fallback_at_whole_value_boundaries() {
    let alias = Replacement::template("region-{}", [region_slot()]).unwrap();
    let rules = Rules::new([(email_matcher(), alias)]);
    let private = "a@example.org";
    let primary = Redactor::new(&rules).mask(private).unwrap().into_owned();
    let default = Redactor::new(&tagged(Matcher::literal(private)))
        .mask(private)
        .unwrap()
        .into_owned();

    let mut redactor = Redactor::new(&rules).with_fallback(Replacement::marker("SECRET").unwrap());
    let original = format!("prefix-{primary} {primary}. {private} {private}");
    let masked = redactor.mask(&original).unwrap().into_owned();
    let map = redactor.finish();
    assert_eq!(
        masked,
        format!("prefix-{primary} {primary}. {default} {default}")
    );
    assert_eq!(map.restore(&masked), original);
    assert_eq!(map.len(), 1);

    let mut redactor = Redactor::new(&rules);
    let original = format!("prefix-{primary} {primary}.suffix {private}");
    let masked = redactor.mask(&original).unwrap().into_owned();
    assert_eq!(
        masked,
        format!("prefix-{primary} {primary}.suffix {primary}")
    );
    assert_eq!(redactor.finish().restore(&masked), original);
}

#[test]
fn a_configured_alias_fallback_checks_reserved_text_and_issued_replacements() {
    let primary = Replacement::template("<{}>", [Slot::literal("taken")]).unwrap();
    let fallback = Replacement::template("{}", [Slot::literal("cedar")]).unwrap();
    let rules = Rules::new([
        (Matcher::literal("first"), primary.clone()),
        (Matcher::literal("second"), primary),
    ]);

    let mut redactor = Redactor::new(&rules).with_fallback(fallback.clone());
    redactor.reserve("<taken> cedar");
    assert!(matches!(
        redactor.mask("first"),
        Err(Error::ReplacementUnavailable { template }) if template == "{}"
    ));
    assert_eq!(redactor.finish().restore("cedar"), "cedar");

    let mut redactor = Redactor::new(&rules).with_fallback(fallback);
    redactor.reserve("<taken>");
    assert_eq!(redactor.mask("first").unwrap(), "cedar");
    assert!(matches!(
        redactor.mask("second"),
        Err(Error::ReplacementUnavailable { template }) if template == "{}"
    ));
    assert_eq!(redactor.finish().restore("cedar"), "first");
}

#[test]
fn literal_replacements_are_reserved_for_collision_checks() {
    let mask = Replacement::template("<{}>", [Slot::number(0..=0)]).unwrap();
    let rules = Rules::new([
        (Matcher::literal("secret"), mask),
        (Matcher::literal("public"), Replacement::mask("<0>")),
    ]);
    let mut redactor = Redactor::new(&rules);
    assert!(matches!(
        redactor.mask("public secret"),
        Err(Error::ReplacementUnavailable { template }) if template == "<{}>"
    ));
    let mut redactor = redactor.with_fallback(Replacement::marker("SECRET").unwrap());
    let masked = redactor.mask("public secret").unwrap().into_owned();
    assert!(masked.starts_with("<0> {{SECRET_"));
    assert_eq!(redactor.finish().restore(&masked), "<0> secret");
}

#[test]
fn empty_custom_slots_fail_even_in_framed_templates() {
    let mask = Replacement::template("<{}>", [Slot::custom(|_, _, _| {})]).unwrap();
    let rules = Rules::new([(Matcher::literal("secret"), mask)]);
    let mut redactor = Redactor::new(&rules);
    assert!(matches!(
        redactor.mask("secret"),
        Err(Error::ReplacementUnavailable { .. })
    ));
    assert!(redactor.finish().is_empty());
}

#[test]
fn overlapping_marker_text_reserves_all_values() {
    let mask = Replacement::template(".{}.", [Slot::digits(1)]).unwrap();
    let rules = Rules::new([(Matcher::literal("secret"), mask)]);
    let mut redactor = Redactor::new(&rules);
    let original = ".0.1.2.3.4.5.6.7.8.9.";
    redactor.reserve(original);
    assert!(matches!(
        redactor.mask("secret"),
        Err(Error::ReplacementUnavailable { .. })
    ));
    assert_eq!(redactor.finish().restore(original), original);
}

#[test]
fn collisions_with_existing_map_entries_are_rejected_by_default() {
    let mask = Replacement::template("<{}>", [Slot::number(0..=0)]).unwrap();
    let rules = Rules::new([
        (Matcher::literal("secret-1"), mask.clone()),
        (Matcher::literal("secret-2"), mask),
    ]);
    let mut redactor = Redactor::new(&rules);
    assert_eq!(redactor.mask("secret-1").unwrap(), "<0>");
    let error = redactor.mask("secret-2").unwrap_err();
    assert!(matches!(error, Error::ReplacementUnavailable { .. }));
    assert!(error.to_string().contains("template \"<{}>\""));
}

#[test]
fn multiple_marker_templates_remain_restorable_together() {
    let rules = Rules::new([
        (
            Matcher::literal("secret-1"),
            Replacement::marker("SECRET").unwrap(),
        ),
        (
            Matcher::literal("secret-2"),
            Replacement::template("[[hidden-{}]]", [Slot::base16(8)]).unwrap(),
        ),
    ]);
    let mut redactor = Redactor::new(&rules);
    let first = redactor.mask("secret-1").unwrap().into_owned();
    let second = redactor.mask("secret-2").unwrap().into_owned();
    let map = redactor.finish();
    let combined = format!("α{first}{second}末");

    assert_eq!(map.restore(&combined), "αsecret-1secret-2末");
    for (split, _) in combined.char_indices() {
        let mut restorer = map.restorer();
        let output = restorer.push(&combined[..split])
            + &restorer.push(&combined[split..])
            + &restorer.finish();
        assert_eq!(output, "αsecret-1secret-2末", "split at byte {split}");
    }
}

#[test]
fn builtin_rules_mask_and_restore_representative_values() {
    let rules = Rules::builtin();
    let jwt = "eyJhbGciOiJIUzI1NiJ9.e30.s8Kh1_zISiE2C5qsmPn1oaNh_S-i4aqu1Rg0TZjnFpg";
    let cases: &[(&str, &str, &[&str])] = &[
        (
            r#"（"josé smith"@example.org）"#,
            "{{EMAIL_",
            &[r#""josé smith"@example.org"#],
        ),
        (
            "Read @param. Email café@例子.世界 or alice@server.42.example",
            "{{EMAIL_",
            &["café@例子.世界", "alice@server.42.example"],
        ),
        (
            "alice@[IPv6:2001:db8::8]",
            "{{EMAIL_",
            &["alice@[IPv6:2001:db8::8]"],
        ),
        (
            "192.0.2.8:8080 source:2001:db8::1 [::ffff:192.0.2.9%eth0]:443 999.0.2.8",
            "{{IP_",
            &["192.0.2.8", "2001:db8::1", "::ffff:192.0.2.9"],
        ),
        (
            "https://alice:p%40ss@localhost/db",
            "{{PASSWORD_",
            &["p%40ss"],
        ),
        (r"C:\Users\alícé\notes.txt", "{{USERNAME_", &["alícé"]),
        (r"C:\uſers\Åsa\notes.txt", "{{USERNAME_", &["Åsa"]),
        ("Username: alice", "{{USERNAME_", &["alice"]),
        (
            "Host Name = build-01.internal",
            "{{HOSTNAME_",
            &["build-01.internal"],
        ),
        (
            "sk-proj-abcdefghijklmnopqrstuvwxyz",
            "{{API_KEY_",
            &["sk-proj-abcdefghijklmnopqrstuvwxyz"],
        ),
        (jwt, "{{TOKEN_", &[jwt]),
    ];
    for &(text, prefix, expected) in cases {
        let matches: Vec<_> = rules
            .find(text)
            .unwrap()
            .into_iter()
            .map(|span| &text[span])
            .collect();
        assert_eq!(matches, expected, "{text:?}");

        let mut redactor = Redactor::new(&rules);
        let masked = redactor.mask(text).unwrap().into_owned();
        assert_eq!(masked.matches(prefix).count(), expected.len(), "{masked:?}");
        assert_eq!(redactor.finish().restore(&masked), text);
    }

    let text = "ssh -p 2222 alice@server";
    let mut redactor = Redactor::new(&rules);
    let masked = redactor.mask(text).unwrap().into_owned();
    let (user, host) = masked
        .strip_prefix("ssh -p 2222 ")
        .and_then(|target| target.split_once('@'))
        .unwrap();
    assert!(user.starts_with("{{USERNAME_"), "{masked:?}");
    assert!(host.starts_with("{{HOSTNAME_"), "{masked:?}");
    assert_eq!(redactor.finish().restore(&masked), text);
}

#[test]
fn builtin_rules_leave_boundary_cases_visible() {
    let rules = Rules::builtin();
    for text in [
        "alice..bob@example.org",
        "git clone git@github.com:owner/repo.git",
        "MAC: 02:42:ac:11:00:02",
        "https://localhost?next=:demo@localhost",
        "https://docs.example.org:443@",
        "/home/../shared",
        "GET /users/settings HTTP/1.1",
        "Hostname:\nstatus=ready\nUsername:\nStatus: ready",
        "v1.0-release-notes-for-november",
        "eyJxxxxxxxx.e30.abcdefgh eyJhbGciOiJIUzI1NiJ9.eA.abcdefgh",
    ] {
        assert_eq!(Redactor::new(&rules).mask(text).unwrap(), text);
    }
}

#[test]
fn streaming_restores_shared_prefixes_and_flushes_partial_markers() {
    let cases = [
        ("short-alias", "{}", "cèdre"),
        ("long-alias", "{}", "cèdre.maple"),
        ("short-marker", ".{}!", "maple"),
        ("long-marker", ".{}!longer?", "maple"),
        ("bracketed-marker", "[[{}]]", "test"),
    ];
    let rules = Rules::new(cases.into_iter().map(|(original, template, value)| {
        (
            Matcher::literal(original),
            Replacement::template(template, [Slot::literal(value)]).unwrap(),
        )
    }));
    let mut redactor = Redactor::new(&rules);
    for (original, template, value) in cases {
        assert_eq!(
            redactor.mask(original).unwrap(),
            template.replace("{}", value)
        );
    }
    let map = redactor.finish();

    let text = "α cèdre.maple. cèdre.maple!longer? .maple! 末 [[tes";
    let expected = "α long-alias. short-aliaslong-marker short-marker 末 [[tes";
    assert_eq!(map.restore(text), expected);
    for split in text
        .char_indices()
        .map(|(split, _)| split)
        .chain([text.len()])
    {
        let mut restorer = map.restorer();
        let mut output = restorer.push(&text[..split]);
        output.push_str(&restorer.push(""));
        output.push_str(&restorer.push(&text[split..]));
        output.push_str(&restorer.finish());
        assert_eq!(output, expected, "split at byte {split}");
    }
}

#[test]
fn mixed_unicode_text_round_trips_under_many_chunk_partitions() {
    let rules = Rules::new([
        (
            Matcher::regex(r"\bsecret-[0-9]+\b").unwrap(),
            Replacement::marker("SECRET").unwrap(),
        ),
        (
            email_matcher(),
            Replacement::template("person-{}@example.invalid", [Slot::base16(12)]).unwrap(),
        ),
    ]);
    let mut text = String::new();
    for index in 0..128 {
        write!(
            text,
            "α{index} secret-{index}, person{index}@example.org. 末 "
        )
        .unwrap();
    }
    let mut redactor = Redactor::new(&rules);
    let masked = redactor.mask(&text).unwrap().into_owned();
    let map = redactor.finish();
    assert_eq!(map.len(), 256);
    let boundaries: Vec<_> = masked
        .char_indices()
        .map(|(offset, _)| offset)
        .chain([masked.len()])
        .collect();
    for width in [1, 2, 3, 7, 11, 32, 113, 1024] {
        let mut restorer = map.restorer();
        let mut output = String::new();
        let mut start = 0;
        for end in boundaries.iter().copied().skip(width).step_by(width) {
            output.push_str(&restorer.push(&masked[start..end]));
            start = end;
        }
        output.push_str(&restorer.push(&masked[start..]));
        output.push_str(&restorer.finish());
        assert_eq!(output, text, "with {width}-character chunks");
    }
}

#[test]
fn markers_cannot_combine_with_preceding_text_into_another_marker() {
    // "|b" followed by the marker "|b|" reads as "|b|" then "b|".
    let marker = Replacement::template("|{}|", [Slot::literal("b")]).unwrap();
    let rules = Rules::new([(Matcher::literal("secret"), marker)]);
    let text = "|bsecret";
    let mut redactor = Redactor::new(&rules);
    assert!(matches!(
        redactor.mask(text),
        Err(Error::ReplacementUnavailable { .. })
    ));
    assert!(redactor.finish().is_empty());

    let mut redactor = Redactor::new(&rules).with_fallback(Replacement::marker("SECRET").unwrap());
    let masked = redactor.mask(text).unwrap().into_owned();
    let map = redactor.finish();
    assert!(masked.starts_with("|b{{SECRET_"), "{masked}");
    assert_eq!(map.restore(&masked), text);
    assert_eq!(map.len(), 1);
}

#[test]
fn masking_a_neighbor_cannot_expose_an_alias() {
    let rules = Rules::new([(
        Matcher::regex(r"\d").unwrap(),
        Replacement::template("{}", [Slot::literal("P")]).unwrap(),
    )]);
    let fallback = || Replacement::marker("SECRET").unwrap();

    // "6" joins "P" and falls back, which leaves the original "P" standing alone.
    let text = "P6 0";
    let mut redactor = Redactor::new(&rules).with_fallback(fallback());
    let masked = redactor.mask(text).unwrap().into_owned();
    assert_eq!(redactor.finish().restore(&masked), text, "{masked}");
    assert!(matches!(
        Redactor::new(&rules).mask(text),
        Err(Error::ReplacementUnavailable { .. })
    ));

    // The same exposure across fields: a later alias cannot appear in earlier masked text.
    let mut redactor = Redactor::new(&rules).with_fallback(fallback());
    let first = redactor.mask("P6").unwrap().into_owned();
    let second = redactor.mask("0").unwrap().into_owned();
    let map = redactor.finish();
    assert_eq!(map.restore(&first), "P6", "{first}");
    assert_eq!(map.restore(&second), "0", "{second}");
}

#[test]
fn builtin_only_selects_requested_detector_kinds() {
    let text = "Email alice@example.org from 192.0.2.8 with sk-proj-abcdefghijklmnopqrstuvwxyz";
    let rules = Rules::builtin_only([
        mpx_redact::BuiltinKind::Email,
        mpx_redact::BuiltinKind::ApiKey,
    ]);
    let mut redactor = Redactor::new(&rules);
    let masked = redactor.mask(text).unwrap().into_owned();
    assert!(masked.contains("{{EMAIL_"), "{masked}");
    assert!(masked.contains("{{API_KEY_"), "{masked}");
    assert!(
        masked.contains("192.0.2.8"),
        "IP should stay visible: {masked}"
    );
    assert_eq!(redactor.finish().restore(&masked), text);
}

#[test]
fn allowlist_suppresses_matching_spans() {
    let rules = Rules::builtin()
        .allow(Matcher::literal("127.0.0.1"))
        .allow(Matcher::regex(r"[A-Za-z0-9._%+-]+@example\.com").unwrap());
    let text = "Loopback 127.0.0.1 vs 192.0.2.8, demo@example.com vs alice@corp.org";
    let mut redactor = Redactor::new(&rules);
    redactor.reserve_unmasked("demo@example.com").unwrap();
    assert!(matches!(
        redactor.reserve_unmasked("alice@corp.org"),
        Err(Error::Blocked)
    ));
    let masked = redactor.mask(text).unwrap().into_owned();
    assert!(masked.contains("127.0.0.1"), "{masked}");
    assert!(masked.contains("demo@example.com"), "{masked}");
    assert!(!masked.contains("192.0.2.8"), "{masked}");
    assert!(!masked.contains("alice@corp.org"), "{masked}");
    assert_eq!(redactor.finish().restore(&masked), text);
}

#[test]
fn json_restorer_streams_escaped_values_and_surrogates_without_touching_keys() {
    let secret = "a\"\\\n\t\0😀末";
    let rules = Rules::new([(
        Matcher::literal(secret),
        Replacement::marker("SECRET").unwrap(),
    )]);
    let mut redactor = Redactor::new(&rules);
    let marker = redactor.mask(secret).unwrap().into_owned();
    let map = redactor.finish();

    // Include an escaped marker (\u007b = '{') and a surrogate pair (\uD83D\uDE00 = 😀).
    let escaped_marker = marker.replacen('{', r"\u007b", 1);
    let input = format!(
        r#"{{"{marker}":"keep","val":"{escaped_marker}","nested":["{marker}",42],"emoji":"\uD83D\uDE00"}}"#
    );
    let expected = format!(
        r#"{{"{marker}":"keep","val":"a\"\\\n\t\u0000😀末","nested":["a\"\\\n\t\u0000😀末",42],"emoji":"😀"}}"#
    );

    // 1-char-at-a-time streaming across every escape & surrogate boundary.
    let mut restorer = map.json_restorer();
    let mut output = String::new();
    for ch in input.chars() {
        restorer.push_into(ch.encode_utf8(&mut [0; 4]), &mut output);
    }
    restorer.finish_into(&mut output);
    assert_eq!(output, expected);
}

#[test]
fn restorer_push_into_and_finish_into_reuse_buffer() {
    let rules = Rules::new([
        (Matcher::literal("alpha"), Replacement::marker("A").unwrap()),
        (
            Matcher::literal("beta"),
            Replacement::template("[[{}]]", [Slot::base16(8)]).unwrap(),
        ),
        (
            Matcher::literal("gamma"),
            Replacement::template("<{}>", [Slot::digits(6)]).unwrap(),
        ),
        (
            Matcher::literal("delta"),
            Replacement::template("|{}|", [Slot::base32(6)]).unwrap(),
        ),
    ]);
    let text = "alpha beta gamma delta";
    let mut redactor = Redactor::new(&rules);
    let masked = redactor.mask(text).unwrap().into_owned();
    let map = redactor.finish();

    let mut restorer = map.restorer();
    let mut buf = String::from("prefix: ");
    for ch in masked.chars() {
        restorer.push_into(ch.encode_utf8(&mut [0; 4]), &mut buf);
    }
    restorer.finish_into(&mut buf);
    assert_eq!(buf, "prefix: alpha beta gamma delta");
}

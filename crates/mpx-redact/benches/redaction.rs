//! Release-mode redaction benchmarks with synthetic inputs.

use std::{fmt::Write as _, hint::black_box};

use criterion::{BenchmarkId, Criterion, Throughput, criterion_group, criterion_main};
use mpx_redact::{Matcher, Redactor, Replacement, Rules, Slot};

#[path = "../tests/common/mod.rs"]
mod common;
use common::email_matcher;

fn marker_replacement() -> Replacement {
    Replacement::marker("SECRET").unwrap()
}

fn marker_cases(criterion: &mut Criterion) {
    let tags = Rules::new([(
        Matcher::regex(r"\bprivate-[0-9]{6}\b").unwrap(),
        marker_replacement(),
    )]);
    let mut group = criterion.benchmark_group("redaction/markers");
    let size = 65_536_usize;
    let clean = "Ordinary text. ".repeat(size.div_ceil(15));
    group.throughput(Throughput::Bytes(clean.len() as u64));
    group.bench_function(BenchmarkId::new("mask_clean", size), |bencher| {
        bencher.iter(|| Redactor::new(&tags).mask(black_box(&clean)).unwrap());
    });

    for count in [2048, 16_384] {
        let text = (0..count)
            .map(|index| format!("private-{index:06}"))
            .collect::<Vec<_>>()
            .join(" ");
        let mut redactor = Redactor::new(&tags);
        let masked = redactor.mask(&text).unwrap().into_owned();
        let map = redactor.finish();
        assert_eq!(map.restore(&masked), text);
        assert_eq!(map.len(), count);
        group.throughput(Throughput::Bytes(text.len() as u64));
        group.bench_function(BenchmarkId::new("mask_unique", count), |bencher| {
            bencher.iter(|| Redactor::new(&tags).mask(black_box(&text)).unwrap());
        });
        if count == 16_384 {
            let with_marker = format!("{{{{SECRET_aaaaaaaa}}}} {text}");
            let mut reserved = Redactor::new(&tags);
            let masked_with_marker = reserved.mask(&with_marker).unwrap().into_owned();
            assert_eq!(reserved.finish().restore(&masked_with_marker), with_marker);
            group.throughput(Throughput::Bytes(with_marker.len() as u64));
            group.bench_function(
                BenchmarkId::new("mask_with_existing_marker", count),
                |bencher| {
                    bencher.iter(|| Redactor::new(&tags).mask(black_box(&with_marker)).unwrap());
                },
            );
            group.throughput(Throughput::Bytes(masked.len() as u64));
            group.bench_function(BenchmarkId::new("restore_all", count), |bencher| {
                bencher.iter(|| map.restore(black_box(&masked)));
            });
        }
    }
    group.finish();
}

fn alias_cases(criterion: &mut Criterion) {
    let aliases = Rules::new([(
        email_matcher(),
        Replacement::template("example-{}@example.invalid", [Slot::base16(12)]).unwrap(),
    )]);
    let mut group = criterion.benchmark_group("redaction/aliases");
    let small = "contact person@example.org.";
    group.throughput(Throughput::Bytes(small.len() as u64));
    group.bench_function("mask_one_email", |bencher| {
        bencher.iter(|| Redactor::new(&aliases).mask(black_box(small)).unwrap());
    });
    let text = "contact person@example.org. ".repeat(2048);
    let mut redactor = Redactor::new(&aliases);
    let masked = redactor.mask(&text).unwrap().into_owned();
    assert_eq!(redactor.finish().restore(&masked), text);
    group.throughput(Throughput::Bytes(text.len() as u64));
    group.bench_function("mask_2048_repeated_emails", |bencher| {
        bencher.iter(|| Redactor::new(&aliases).mask(black_box(&text)).unwrap());
    });
    let unique = (0..48)
        .map(|index| format!("person{index}@example.org"))
        .collect::<Vec<_>>()
        .join(" ");
    let colliding_alias = Redactor::new(&aliases)
        .mask("person0@example.org")
        .unwrap()
        .into_owned();
    let mut history = format!("{colliding_alias}\n");
    for index in 0..65_536 {
        writeln!(history, "item-{index:06}-ready").unwrap();
    }
    let reserve = || {
        let mut redactor = Redactor::new(&aliases).with_fallback(marker_replacement());
        redactor.reserve(&history);
        redactor.reserve(&unique);
        redactor
    };
    let mut redactor = reserve();
    let masked = redactor.mask(&unique).unwrap().into_owned();
    assert!(masked.starts_with("{{SECRET_"));
    assert_eq!(redactor.finish().restore(&masked), unique);
    group.throughput(Throughput::Bytes((history.len() + unique.len()) as u64));
    group.bench_function("mask_48_emails_with_reserved_collision", |bencher| {
        bencher.iter_batched(
            reserve,
            |mut redactor| redactor.mask(black_box(&unique)).unwrap().into_owned(),
            criterion::BatchSize::LargeInput,
        );
    });
    group.finish();
}

fn restorer_cases(criterion: &mut Criterion) {
    let rules = Rules::new([
        (Matcher::literal("private-000001"), marker_replacement()),
        (
            Matcher::literal("private-000002"),
            Replacement::marker("TOKEN").unwrap(),
        ),
    ]);
    let mut group = criterion.benchmark_group("redaction/restore");
    let prose = "The response contains ordinary words and short sentences. ".repeat(16);
    for (name, text, rules, benchmark_complete) in [
        (
            "sparse_markers",
            format!("{prose} private-000001 private-000002. ").repeat(64),
            rules,
            false,
        ),
        (
            "sparse_aliases",
            format!("{prose} person@example.org. ").repeat(64),
            Rules::new([(
                email_matcher(),
                Replacement::template("example-{}@example.invalid", [Slot::base16(12)]).unwrap(),
            )]),
            true,
        ),
    ] {
        let mut redactor = Redactor::new(&rules);
        let masked = redactor.mask(&text).unwrap().into_owned();
        let map = redactor.finish();
        let chunks: Vec<_> = masked
            .as_bytes()
            .chunks(32)
            .map(|chunk| std::str::from_utf8(chunk).unwrap())
            .collect();
        let restore_stream = || {
            let mut restorer = map.restorer();
            let mut output = String::new();
            for &chunk in &chunks {
                output.push_str(&restorer.push(black_box(chunk)));
            }
            output.push_str(&restorer.finish());
            output
        };
        assert_eq!(map.restore(&masked), text);
        assert_eq!(restore_stream(), text);
        group.throughput(Throughput::Bytes(masked.len() as u64));
        if benchmark_complete {
            group.bench_function(BenchmarkId::new(name, "complete"), |bencher| {
                bencher.iter(|| map.restore(black_box(&masked)));
            });
        }
        group.bench_function(BenchmarkId::new(name, "32_byte_chunks"), |bencher| {
            bencher.iter(restore_stream);
        });
    }
    group.finish();
}

fn word_list_cases(criterion: &mut Criterion) {
    let mut group = criterion.benchmark_group("redaction/word_list");
    let words = Slot::wordlist((0..65_536).map(|index| format!("name{index}"))).unwrap();
    let rules = Rules::new([(
        email_matcher(),
        Replacement::template("{}-{}@example.invalid", [words.clone(), words]).unwrap(),
    )]);
    let text = (0..2048)
        .map(|index| format!("person{index}@example.org"))
        .collect::<Vec<_>>()
        .join(" ");
    let mut redactor = Redactor::new(&rules);
    let masked = redactor.mask(&text).unwrap().into_owned();
    assert_eq!(redactor.finish().restore(&masked), text);
    group.throughput(Throughput::Bytes(text.len() as u64));
    group.bench_function("mask_2048_emails", |bencher| {
        bencher.iter(|| Redactor::new(&rules).mask(black_box(&text)).unwrap());
    });
    group.finish();
}

fn session_field(index: usize) -> String {
    format!("Ask person{index}@example.org about private-{index:06} before noon.")
}

fn session_cases(criterion: &mut Criterion) {
    const FIELDS_PER_SESSION: u32 = 64;
    let rules = Rules::new([
        (
            Matcher::regex(r"\bprivate-[0-9]{6}\b").unwrap(),
            marker_replacement(),
        ),
        (
            email_matcher(),
            Replacement::template("example-{}@example.invalid", [Slot::base16(12)]).unwrap(),
        ),
    ]);
    request_cases(criterion, &rules);

    // Measure per-field masking after a redactor has already masked `size` fields.
    let mut group = criterion.benchmark_group("redaction/session_growth");
    group.sample_size(20);
    for size in [0, 500, 2_000] {
        let fields: Vec<_> = (0..FIELDS_PER_SESSION)
            .map(|offset| session_field(size + offset as usize))
            .collect();
        let build = || {
            let mut redactor = Redactor::new(&rules).with_fallback(marker_replacement());
            for index in 0..size {
                redactor.mask(&session_field(index)).unwrap();
            }
            redactor
        };
        group.bench_function(BenchmarkId::new("mask_field_reserved", size), |bencher| {
            bencher.iter_custom(|iters| {
                let mut elapsed = std::time::Duration::ZERO;
                for _ in 0..iters {
                    let mut redactor = build();
                    let start = std::time::Instant::now();
                    for text in &fields {
                        black_box(redactor.mask(black_box(text)).unwrap());
                    }
                    elapsed += start.elapsed();
                }
                elapsed / FIELDS_PER_SESSION
            });
        });
    }
    group.finish();
}

fn request_cases(criterion: &mut Criterion, rules: &Rules) {
    let fallback = marker_replacement();
    let mut group = criterion.benchmark_group("redaction/request");
    for size in [64, 500, 2_000] {
        let fields: Vec<_> = (0..size).map(session_field).collect();
        group.throughput(Throughput::Elements(size as u64));
        group.bench_function(BenchmarkId::new("reserve_and_mask", size), |bencher| {
            bencher.iter(|| {
                let mut redactor = Redactor::new(rules).with_fallback(fallback.clone());
                let fields = black_box(&fields);
                for text in fields {
                    redactor.reserve(text);
                }
                // The first matching field builds the filter for larger requests.
                for text in fields {
                    black_box(redactor.mask(text).unwrap());
                }
                redactor.finish()
            });
        });
    }
    group.finish();
}

criterion_group!(
    benches,
    marker_cases,
    alias_cases,
    restorer_cases,
    word_list_cases,
    session_cases
);
criterion_main!(benches);

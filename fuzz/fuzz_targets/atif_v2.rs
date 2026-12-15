//! Exercises ATIF v2 NDJSON recovery, consolidation, truncation, and archive round trips.
#![no_main]

use std::collections::BTreeMap;

use libfuzzer_sys::fuzz_target;
use mpx_atif::v2::{
    AtifEventsDocument, AtifTrajectoriesDocument, ConsolidateOptions, OffloadedBlob,
    TruncationConfig, TruncationStrategy, apply_truncation, consolidate_events,
    read_archive_tar_zst, read_events_jsonl, read_events_jsonl_strict, read_trajectories_jsonl,
    write_archive_tar_zst, write_events_jsonl, write_trajectories_jsonl,
};

fn trajectories_roundtrip(doc: &AtifTrajectoriesDocument) {
    let mut encoded = Vec::new();
    write_trajectories_jsonl(doc, &mut encoded).expect("parsed trajectories serialize");
    let decoded =
        read_trajectories_jsonl(encoded.as_slice()).expect("written trajectories must parse");
    assert_eq!(
        &decoded, doc,
        "trajectories JSONL round trip changed the document"
    );
}

fn archive_roundtrip(
    doc: &AtifTrajectoriesDocument,
    blobs: &[OffloadedBlob],
    events: Option<&AtifEventsDocument>,
) {
    let mut encoded = Vec::new();
    // Inputs may reference local blobs whose bytes are intentionally unavailable.
    if write_archive_tar_zst(doc, blobs, events, &mut encoded).is_err() {
        return;
    }
    let decoded = read_archive_tar_zst(encoded.as_slice()).expect("written archive must parse");
    assert_eq!(&decoded.trajectories, doc);
    assert_eq!(decoded.events.as_ref(), events);
    let expected: BTreeMap<_, _> = blobs
        .iter()
        .map(|blob| (blob.archive_path.clone(), blob.bytes.clone()))
        .collect();
    assert_eq!(decoded.blobs, expected);
}

fn events(body: &[u8]) {
    let Ok(doc) = read_events_jsonl(body) else {
        return;
    };
    let mut encoded = Vec::new();
    write_events_jsonl(&doc, &mut encoded).expect("parsed events serialize");
    let strict = read_events_jsonl_strict(encoded.as_slice()).expect("written events must parse");
    assert_eq!(strict, doc, "events JSONL round trip changed the document");

    for delta_mode in [false, true] {
        let options = ConsolidateOptions::builder().delta_mode(delta_mode).build();
        let Ok((trajectories, blobs)) = consolidate_events(&doc, &options) else {
            return;
        };
        assert!(
            blobs.is_empty(),
            "consolidation without truncation config must not offload blobs"
        );
        trajectories_roundtrip(&trajectories);
        archive_roundtrip(&trajectories, &blobs, Some(&doc));
    }
}

fn trajectories(body: &[u8]) {
    let Ok(doc) = read_trajectories_jsonl(body) else {
        return;
    };
    trajectories_roundtrip(&doc);
    archive_roundtrip(&doc, &[], None);
}

fn truncation(control: u8, body: &[u8]) {
    let Ok(doc) = read_trajectories_jsonl(body) else {
        return;
    };
    let limit = usize::from(control % 64) + 1;
    let strategy = match control % 3 {
        0 => TruncationStrategy::Head,
        1 => TruncationStrategy::Tail,
        _ => TruncationStrategy::HeadTail,
    };
    for offload_blobs in [false, true] {
        let mut truncated = doc.clone();
        let blobs = apply_truncation(
            &mut truncated,
            &TruncationConfig {
                max_inline_bytes: Some(limit),
                strategy,
                offload_blobs,
            },
        );
        if !offload_blobs {
            assert!(
                blobs.is_empty(),
                "truncation without offload returned blobs"
            );
        }
        trajectories_roundtrip(&truncated);
        archive_roundtrip(&truncated, &blobs, None);
    }
}

fuzz_target!(|data: &[u8]| {
    let Some((&mode, body)) = data.split_first() else {
        return;
    };
    match mode % 3 {
        0 => events(body),
        1 => trajectories(body),
        _ => {
            let Some((&control, body)) = body.split_first() else {
                return;
            };
            truncation(control, body);
        }
    }
});

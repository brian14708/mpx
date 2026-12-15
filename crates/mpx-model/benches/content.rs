//! Normalized content throughput without transport or provider dependencies.
use criterion::{Criterion, Throughput, criterion_group, criterion_main};

fn content_blocks(criterion: &mut Criterion) {
    use mpx_model::Block;
    let response: mpx_model::ModelResponse =
        serde_json::from_str(include_str!("../tests/model/fixtures/model-response.json")).unwrap();
    let mut group = criterion.benchmark_group("content_blocks");
    group.throughput(Throughput::Elements(response.content.len() as u64));
    let size = size_of::<Block>();
    let encoded = serde_json::to_vec(&response.content).unwrap();
    group.bench_function("encode", |b| {
        b.iter(|| serde_json::to_vec(std::hint::black_box(&response.content)).unwrap());
    });
    group.bench_function("decode", |b| {
        b.iter(|| serde_json::from_slice::<Vec<Block>>(std::hint::black_box(&encoded)).unwrap());
    });
    group.bench_function(format!("clone_{size}_byte_blocks"), |b| {
        b.iter(|| std::hint::black_box(&response.content).clone());
    });
    group.bench_function("borrowed_traversal", |b| {
        b.iter(|| {
            for block in &response.content {
                block.visit(mpx_model::Traversal::Active, &mut |b| {
                    std::hint::black_box(b.kind());
                });
            }
        });
    });
    group.finish();
}
criterion_group!(benches, content_blocks);
criterion_main!(benches);

//! Native training throughput benchmark (complements the Python harness).

use std::hint::black_box;

use criterion::{criterion_group, criterion_main, Criterion, Throughput};
use guillotine_core::BpeTrainer;

const SAMPLE: &str = "The quick brown fox jumps over the lazy dog. \
pub fn main() { let xs: Vec<u32> = (0..10).collect(); } don't can't 你好 12345 0xFF ";

fn bench_train(c: &mut Criterion) {
    let corpus = SAMPLE.repeat(400);

    let mut group = c.benchmark_group("train");
    group.throughput(Throughput::Bytes(corpus.len() as u64));
    group.sample_size(20);
    group.bench_function("train_vocab_2048", |b| {
        b.iter(|| black_box(BpeTrainer::new(2048).train(black_box(&corpus))))
    });
    group.finish();
}

criterion_group!(benches, bench_train);
criterion_main!(benches);

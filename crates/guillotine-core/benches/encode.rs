//! Native encode throughput benchmark (complements the Python harness).

use std::hint::black_box;

use criterion::{criterion_group, criterion_main, Criterion, Throughput};
use guillotine_core::BpeTrainer;

const SAMPLE: &str = "The quick brown fox jumps over the lazy dog. \
pub fn main() { let xs: Vec<u32> = (0..10).collect(); } don't can't 你好 12345 0xFF ";

fn bench_encode(c: &mut Criterion) {
    let corpus = SAMPLE.repeat(400);
    let bpe = BpeTrainer::new(4096).train(&corpus);
    let text = SAMPLE.repeat(100);
    // Big enough to cross the parallel threshold so `encode_parallel` really forks.
    let big = SAMPLE.repeat(8000);

    let mut group = c.benchmark_group("encode");
    group.throughput(Throughput::Bytes(text.len() as u64));
    group.bench_function("encode", |b| {
        b.iter(|| black_box(bpe.encode(black_box(&text))))
    });
    group.finish();

    let mut group = c.benchmark_group("encode_big");
    group.throughput(Throughput::Bytes(big.len() as u64));
    group.bench_function("single_thread", |b| {
        b.iter(|| black_box(bpe.encode(black_box(&big))))
    });
    group.bench_function("parallel", |b| {
        b.iter(|| black_box(bpe.encode_parallel(black_box(&big))))
    });
    group.finish();
}

criterion_group!(benches, bench_encode);
criterion_main!(benches);

//! Integration tests for the core: round-trip, determinism, serialization.

use guillotine_core::{serialization, BpeTrainer, Gpt2PreTokenizer};

const SAMPLE: &str = "\
pub fn main() {
    let xs: Vec<u32> = (0..10).collect();
    println!(\"{:?}\", xs);
}
// it's a comment with don't/can't and numbers 12345 + 0xFF_u8
const GREETING: &str = \"héllo, wörld, 你好\";
The quick brown fox jumps over the lazy dog, again and again and again.
";

const PROBES: &[&str] = &[
    "pub fn main() {}",
    "don't can't it's we're",
    "0xFF 123 4_096 3.14",
    "héllo wörld 你好 🦀",
    "a",
    "",
];

#[test]
fn train_encode_decode_roundtrip() {
    let bpe = BpeTrainer::new(512).train(SAMPLE);
    for &probe in PROBES {
        assert_eq!(
            bpe.decode(&bpe.encode(probe)),
            probe,
            "round-trip failed on {probe:?}"
        );
    }
}

#[test]
fn training_is_deterministic() {
    let a = BpeTrainer::new(512).train(SAMPLE);
    let b = BpeTrainer::new(512).train(SAMPLE);
    assert_eq!(a.merges(), b.merges());
}

#[test]
fn training_compresses() {
    let bpe = BpeTrainer::new(512).train(SAMPLE);
    assert!(bpe.vocab_size() > 256 && bpe.vocab_size() <= 512);
    assert!(bpe.encode(SAMPLE).len() < SAMPLE.len());
}

#[test]
fn save_load_reencode_identical() {
    let bpe = BpeTrainer::new(512).train(SAMPLE);
    let json = serialization::to_json_string(&bpe).unwrap();
    let loaded = serialization::from_json_str(&json).unwrap();
    for &probe in PROBES {
        assert_eq!(
            bpe.encode(probe),
            loaded.encode(probe),
            "reencode differs on {probe:?}"
        );
    }
    // Serialization is deterministic (BTreeMap), so a round-trip is a fixed point.
    assert_eq!(json, serialization::to_json_string(&loaded).unwrap());
}

#[test]
fn invalid_pattern_errors() {
    assert!(Gpt2PreTokenizer::with_pattern("(unbalanced").is_err());
}

#[test]
fn encode_parallel_matches_encode() {
    let bpe = BpeTrainer::new(2048).train(&SAMPLE.repeat(50));
    // Large enough to cross the parallel threshold, with varied whitespace/unicode.
    let big = format!("{}héllo 你好 🦀\n\t  spaced   out\n", SAMPLE).repeat(4000);
    assert!(
        big.len() > 256 * 1024,
        "test text must exceed the parallel threshold"
    );
    assert_eq!(bpe.encode_parallel(&big), bpe.encode(&big));
    // Small inputs must also agree (fast path delegates to encode).
    for &probe in PROBES {
        assert_eq!(bpe.encode_parallel(probe), bpe.encode(probe));
    }
}

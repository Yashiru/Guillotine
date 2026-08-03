//! Exactness of the GPT-2 pre-tokenization split, including the whitespace fixup
//! that reproduces `\s+(?!\S)` on top of the lookahead-free fast regex.
//!
//! Expected splits are derived by hand from the canonical pattern; the Python
//! parity gate (vs tiktoken) is the end-to-end proof.

use guillotine_core::Gpt2PreTokenizer;

fn check(text: &str, expected: &[&str]) {
    let pre = Gpt2PreTokenizer::new();
    let got: Vec<&str> = pre.chunks(text).collect();
    assert_eq!(got, expected, "split of {text:?}");
}

#[test]
fn single_space_before_word_is_absorbed() {
    check("hello world", &["hello", " world"]);
}

#[test]
fn multiple_spaces_keep_all_but_one() {
    check("hello  world", &["hello", " ", " world"]);
    check("hello   world", &["hello", "  ", " world"]);
}

#[test]
fn leading_and_trailing_spaces() {
    check("   leading", &["  ", " leading"]);
    check("trailing   ", &["trailing", "   "]);
}

#[test]
fn non_space_whitespace_stands_alone() {
    check("a\nb", &["a", "\n", "b"]);
    check("a\tb", &["a", "\t", "b"]);
}

#[test]
fn mixed_whitespace_runs() {
    check("a  \nb", &["a", "  ", "\n", "b"]);
    check("a \nb", &["a", " ", "\n", "b"]);
    check("a\n  b", &["a", "\n ", " b"]);
}

#[test]
fn contractions_numbers_punctuation() {
    check("don't", &["don", "'t"]);
    check("a 12345 b", &["a", " 12345", " b"]);
    check("x = 1", &["x", " =", " 1"]);
}

#[test]
fn empty_and_single_char() {
    check("", &[]);
    check("a", &["a"]);
    check(" ", &[" "]);
}

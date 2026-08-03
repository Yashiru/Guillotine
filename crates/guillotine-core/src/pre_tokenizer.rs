//! Pre-tokenization: how raw text is split into chunks before BPE runs.
//!
//! BPE merges never cross a chunk boundary, so the split rule is part of a
//! tokenizer's identity. The [`PreTokenizer`] trait is the extension seam; the
//! only implementation today is the GPT-2 style regex splitter.

use fancy_regex::Regex;

use crate::error::{Error, Result};

/// Splits text into pre-token chunks, in order.
///
/// Modelled as a visitor (`for_each_chunk`) rather than an iterator so it stays
/// object-safe and allocation-free (chunks borrow from `text`).
pub trait PreTokenizer: Send + Sync {
    /// Call `f` with each pre-token chunk of `text`, left to right.
    fn for_each_chunk(&self, text: &str, f: &mut dyn FnMut(&str));
}

/// GPT-2 / GPT-4 style splitter: contractions, letter runs, number runs,
/// punctuation runs, and whitespace, driven by a single regex.
///
/// The pattern is compiled **per instance** (not a global static), so a
/// tokenizer loaded with a custom pattern encodes with that pattern.
pub struct Gpt2PreTokenizer {
    re: Regex,
    pattern: String,
}

impl Gpt2PreTokenizer {
    /// The canonical GPT-2 pattern. Needs a lookahead (`\s+(?!\S)`), hence
    /// `fancy-regex`; tiktoken uses the same engine and pattern, which is what
    /// makes exact-parity encoding against it possible.
    pub const DEFAULT_PATTERN: &'static str =
        r"'(?:[sdmt]|ll|ve|re)| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+";

    /// A splitter using [`DEFAULT_PATTERN`](Self::DEFAULT_PATTERN).
    pub fn new() -> Self {
        Self::with_pattern(Self::DEFAULT_PATTERN).expect("default pattern is valid")
    }

    /// A splitter using a custom pattern, or [`Error::Pattern`] if it doesn't compile.
    pub fn with_pattern(pattern: &str) -> Result<Self> {
        let re = Regex::new(pattern).map_err(|e| Error::Pattern(e.to_string()))?;
        Ok(Self {
            re,
            pattern: pattern.to_string(),
        })
    }

    /// The pattern string this splitter was built from.
    pub fn pattern(&self) -> &str {
        &self.pattern
    }

    /// Iterate the pre-token chunks of `text`, borrowing from it.
    ///
    /// The [`PreTokenizer`] trait is a visitor (object-safe, so chunks can't
    /// outlive the call); training needs chunks tied to `text`'s lifetime to count
    /// frequencies, which this concrete method provides.
    pub fn chunks<'a>(&'a self, text: &'a str) -> impl Iterator<Item = &'a str> + 'a {
        self.re
            .find_iter(text)
            .filter_map(|m| m.ok())
            .map(|m| m.as_str())
    }
}

impl Default for Gpt2PreTokenizer {
    fn default() -> Self {
        Self::new()
    }
}

impl PreTokenizer for Gpt2PreTokenizer {
    fn for_each_chunk(&self, text: &str, f: &mut dyn FnMut(&str)) {
        for m in self.re.find_iter(text).flatten() {
            f(m.as_str());
        }
    }
}

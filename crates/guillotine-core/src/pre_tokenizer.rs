//! Pre-tokenization: how raw text is split into chunks before BPE runs.
//!
//! BPE merges never cross a chunk boundary, so the split rule is part of a
//! tokenizer's identity. The [`PreTokenizer`] trait is the extension seam; the
//! only implementation today is the GPT-2 style regex splitter.
//!
//! The GPT-2 pattern contains a lookahead (`\s+(?!\S)`). `fancy-regex` supports it
//! but falls back to a slow backtracking engine. For the default pattern we
//! instead compile a **lookahead-free** variant with the fast `regex` crate and
//! reproduce the lookahead with a small boundary fixup (see [`Gpt2Chunks`]),
//! which is exact and much faster. Custom patterns keep using `fancy-regex`.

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
/// punctuation runs, and whitespace.
///
/// The pattern is compiled **per instance** (not a global static), so a
/// tokenizer loaded with a custom pattern encodes with that pattern.
pub struct Gpt2PreTokenizer {
    engine: Engine,
    /// The canonical pattern string (with the `(?!\S)` lookahead), reported by
    /// [`pattern`](Self::pattern) and stored in serialized tokenizers.
    pattern: String,
}

enum Engine {
    /// Fast path for the default pattern: lookahead-free `regex` + boundary fixup.
    Fast(regex::Regex),
    /// Fallback for custom patterns: `fancy-regex` (supports lookahead), no fixup.
    Generic(fancy_regex::Regex),
}

impl Gpt2PreTokenizer {
    /// The canonical GPT-2 pattern. Needs a lookahead (`\s+(?!\S)`); tiktoken uses
    /// the same pattern, which is what makes exact-parity encoding possible.
    pub const DEFAULT_PATTERN: &'static str =
        r"'(?:[sdmt]|ll|ve|re)| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+";

    /// The default pattern with the lookahead branch collapsed to `\s+`; the
    /// [`Gpt2Chunks`] fixup restores the exact `\s+(?!\S)` behaviour.
    const FAST_PATTERN: &'static str =
        r"'(?:[sdmt]|ll|ve|re)| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+";

    /// A splitter using [`DEFAULT_PATTERN`](Self::DEFAULT_PATTERN).
    pub fn new() -> Self {
        Self::with_pattern(Self::DEFAULT_PATTERN).expect("default pattern is valid")
    }

    /// A splitter using a custom pattern, or [`Error::Pattern`] if it doesn't compile.
    pub fn with_pattern(pattern: &str) -> Result<Self> {
        let engine = if pattern == Self::DEFAULT_PATTERN {
            // The fast pattern is a constant we control, so it always compiles.
            Engine::Fast(regex::Regex::new(Self::FAST_PATTERN).expect("fast pattern is valid"))
        } else {
            Engine::Generic(
                fancy_regex::Regex::new(pattern).map_err(|e| Error::Pattern(e.to_string()))?,
            )
        };
        Ok(Self {
            engine,
            pattern: pattern.to_string(),
        })
    }

    /// The pattern string this splitter was built from (always canonical).
    pub fn pattern(&self) -> &str {
        &self.pattern
    }

    /// Iterate the pre-token chunks of `text`, borrowing from it.
    ///
    /// The [`PreTokenizer`] trait is a visitor (object-safe, so chunks can't
    /// outlive the call); training needs chunks tied to `text`'s lifetime to count
    /// frequencies, which this concrete method provides.
    pub fn chunks<'a>(&'a self, text: &'a str) -> Gpt2Chunks<'a> {
        match &self.engine {
            Engine::Fast(re) => Gpt2Chunks::Fast(FastSpans::new(text, re)),
            Engine::Generic(re) => Gpt2Chunks::Generic(Box::new(
                re.find_iter(text)
                    .filter_map(|m| m.ok())
                    .map(|m| m.as_str()),
            )),
        }
    }
}

impl Default for Gpt2PreTokenizer {
    fn default() -> Self {
        Self::new()
    }
}

impl PreTokenizer for Gpt2PreTokenizer {
    fn for_each_chunk(&self, text: &str, f: &mut dyn FnMut(&str)) {
        for chunk in self.chunks(text) {
            f(chunk);
        }
    }
}

/// Iterator over pre-token chunks (either engine).
pub enum Gpt2Chunks<'a> {
    /// Fast engine: lookahead-free regex spans with the whitespace fixup applied.
    Fast(FastSpans<'a>),
    /// Generic engine: `fancy-regex` matches as-is.
    Generic(Box<dyn Iterator<Item = &'a str> + 'a>),
}

impl<'a> Iterator for Gpt2Chunks<'a> {
    type Item = &'a str;

    fn next(&mut self) -> Option<&'a str> {
        match self {
            Gpt2Chunks::Fast(it) => it.next(),
            Gpt2Chunks::Generic(it) => it.next(),
        }
    }
}

/// Turns lookahead-free `\s+` matches back into the exact `\s+(?!\S)|\s+` split.
///
/// A match is a whitespace run iff its **last char** is whitespace (only the two
/// `\s+` branches can end in whitespace; every other alternative ends in a letter,
/// digit, or punctuation char). For a whitespace run `[s, e)` followed by a
/// non-whitespace char (`e < len`), the lookahead keeps all but the last whitespace
/// char together, and the last char either joins the following token (if it is a
/// literal space `0x20`, which ` ?` absorbs) or stands alone (any other whitespace).
pub struct FastSpans<'a> {
    text: &'a str,
    it: regex::Matches<'a, 'a>,
    /// If set, the next word-like chunk starts here (an absorbed leading space).
    pending: Option<usize>,
    /// A `(start, end)` span held back to emit before advancing the regex.
    buffered: Option<(usize, usize)>,
}

impl<'a> FastSpans<'a> {
    fn new(text: &'a str, re: &'a regex::Regex) -> Self {
        Self {
            text,
            it: re.find_iter(text),
            pending: None,
            buffered: None,
        }
    }
}

impl<'a> Iterator for FastSpans<'a> {
    type Item = &'a str;

    fn next(&mut self) -> Option<&'a str> {
        if let Some((s, e)) = self.buffered.take() {
            return Some(&self.text[s..e]);
        }
        loop {
            let m = self.it.next()?;
            let (s, e) = (m.start(), m.end());
            // e > s always (matches are non-empty); unwrap is safe.
            let last = self.text[s..e].chars().next_back().unwrap();

            if !last.is_whitespace() {
                // Word / number / punctuation / contraction: emit, absorbing any
                // pending leading space handed over by a preceding whitespace run.
                let start = self.pending.take().unwrap_or(s);
                return Some(&self.text[start..e]);
            }

            // Whitespace run.
            if e == self.text.len() {
                // Trailing whitespace at end of text: `(?!\S)` holds, keep it whole.
                return Some(&self.text[s..e]);
            }
            // Followed by a non-whitespace char (anything else would be in the run).
            let last_start = e - last.len_utf8();
            if last == ' ' {
                // The final space joins the next token (its ` ?`); emit the rest now.
                self.pending = Some(last_start);
                if last_start > s {
                    return Some(&self.text[s..last_start]);
                }
                // Single space: nothing to emit now; the next match absorbs it.
                continue;
            } else {
                // Non-space whitespace stands alone; emit the rest first if any.
                if last_start > s {
                    self.buffered = Some((last_start, e));
                    return Some(&self.text[s..last_start]);
                }
                return Some(&self.text[last_start..e]);
            }
        }
    }
}

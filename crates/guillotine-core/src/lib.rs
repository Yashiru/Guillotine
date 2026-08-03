//! # Guillotine core
//!
//! An ultra-fast byte-pair-encoding tokenizer engine in pure Rust: GPT-2 style
//! pre-tokenization, BPE training (with an incremental pair-count index and a lazy
//! max-heap), and encode/decode. It operates on raw bytes, so a trained vocabulary
//! maps 1:1 onto tiktoken's `mergeable_ranks`.
//!
//! This crate is the engine; [`guillotine`](https://github.com/Yashiru/Guillotine)
//! also ships thin PyO3 bindings on top of it.
//!
//! ```
//! use guillotine_core::BpeTrainer;
//!
//! let bpe = BpeTrainer::new(300).train("the quick brown fox the quick brown fox");
//! let ids = bpe.encode("the fox");
//! assert_eq!(bpe.decode(&ids), "the fox");
//! ```
#![warn(missing_docs)]

mod error;
mod model;
mod pre_tokenizer;
mod trainer;
mod vocab;

pub mod serialization;

/// An adjacent pair of token ids, `(left, right)`.
pub(crate) type Pair = (u32, u32);

pub use error::{Error, Result};
pub use model::Bpe;
pub use pre_tokenizer::{Gpt2PreTokenizer, PreTokenizer};
pub use trainer::BpeTrainer;
pub use vocab::Vocab;

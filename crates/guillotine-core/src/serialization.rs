//! Save/load a tokenizer as a single JSON file.
//!
//! The on-disk schema (`pattern`, `vocab_size`, `merges`, `vocab` as hex) is the
//! same one the Python reference uses, which is what keeps an existing
//! `tokenizer.json` valid across implementations. `vocab` is serialized from a
//! `BTreeMap`, so the output is byte-for-byte deterministic across runs; loading
//! stays order-independent.

use std::collections::BTreeMap;
use std::path::Path;

use rustc_hash::FxHashMap;
use serde::{Deserialize, Serialize};

use crate::error::{Error, Result};
use crate::model::Bpe;
use crate::pre_tokenizer::Gpt2PreTokenizer;
use crate::vocab::Vocab;

#[derive(Serialize, Deserialize)]
struct TokenizerFile {
    pattern: String,
    vocab_size: usize,
    merges: Vec<(u32, u32, u32)>,
    /// `str(id) -> hex(bytes)`; a `BTreeMap` gives a stable key order on save.
    vocab: BTreeMap<String, String>,
}

/// Serialize a trained model to the JSON string form.
pub fn to_json_string(bpe: &Bpe) -> Result<String> {
    let vocab = bpe
        .vocab()
        .id_to_bytes()
        .iter()
        .enumerate()
        .map(|(i, t)| (i.to_string(), hex::encode(t)))
        .collect();
    let file = TokenizerFile {
        pattern: bpe.pattern().to_string(),
        vocab_size: bpe.vocab_size(),
        merges: bpe.merges().iter().map(|&((a, b), i)| (a, b, i)).collect(),
        vocab,
    };
    Ok(serde_json::to_string_pretty(&file)?)
}

/// Reconstruct a model from the JSON string form.
pub fn from_json_str(json: &str) -> Result<Bpe> {
    let file: TokenizerFile = serde_json::from_str(json)?;
    let mut ranks = FxHashMap::default();
    let mut merges = Vec::with_capacity(file.merges.len());
    for (a, b, idx) in &file.merges {
        ranks.insert((*a, *b), *idx);
        merges.push(((*a, *b), *idx));
    }
    let mut id_to_bytes = vec![Vec::new(); file.vocab_size];
    for (k, v) in &file.vocab {
        let id: usize = k
            .parse()
            .map_err(|_| Error::Format(format!("non-integer vocab id {k:?}")))?;
        if id >= id_to_bytes.len() {
            return Err(Error::Format(format!(
                "vocab id {id} out of range 0..{}",
                file.vocab_size
            )));
        }
        id_to_bytes[id] =
            hex::decode(v).map_err(|e| Error::Format(format!("bad hex for id {id}: {e}")))?;
    }
    let pre = Gpt2PreTokenizer::with_pattern(&file.pattern)?;
    Ok(Bpe::from_parts(
        merges,
        ranks,
        Vocab::from_id_to_bytes(id_to_bytes),
        pre,
    ))
}

/// Save a trained model to `path` as JSON.
pub fn save(bpe: &Bpe, path: impl AsRef<Path>) -> Result<()> {
    std::fs::write(path, to_json_string(bpe)?)?;
    Ok(())
}

/// Load a model from a JSON file produced by [`save`].
pub fn load(path: impl AsRef<Path>) -> Result<Bpe> {
    from_json_str(&std::fs::read_to_string(path)?)
}

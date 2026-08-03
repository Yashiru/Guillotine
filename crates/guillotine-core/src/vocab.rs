//! The token vocabulary: `id <-> bytes`, plus the whole-chunk fast-path lookup.

use rustc_hash::FxHashMap;

/// A token vocabulary. Holds the `id -> bytes` table and its inverse
/// `bytes -> id` map (used by the encoder to shortcut a whole pre-token that is
/// already a token).
pub struct Vocab {
    id_to_bytes: Vec<Vec<u8>>,
    bytes_to_id: FxHashMap<Vec<u8>, u32>,
}

impl Vocab {
    /// Build a vocabulary from an `id -> bytes` table (the vector index is the id).
    pub fn from_id_to_bytes(id_to_bytes: Vec<Vec<u8>>) -> Self {
        let bytes_to_id = id_to_bytes
            .iter()
            .enumerate()
            .map(|(i, b)| (b.clone(), i as u32))
            .collect();
        Self {
            id_to_bytes,
            bytes_to_id,
        }
    }

    /// Number of tokens.
    pub fn len(&self) -> usize {
        self.id_to_bytes.len()
    }

    /// Whether the vocabulary has no tokens.
    pub fn is_empty(&self) -> bool {
        self.id_to_bytes.is_empty()
    }

    /// The bytes token `id` stands for, if `id` is in range.
    pub fn bytes(&self, id: u32) -> Option<&[u8]> {
        self.id_to_bytes.get(id as usize).map(Vec::as_slice)
    }

    /// The id whose bytes are exactly `bytes`, if such a token exists.
    pub fn id_of(&self, bytes: &[u8]) -> Option<u32> {
        self.bytes_to_id.get(bytes).copied()
    }

    /// The full `id -> bytes` table (for serialization).
    pub fn id_to_bytes(&self) -> &[Vec<u8>] {
        &self.id_to_bytes
    }
}

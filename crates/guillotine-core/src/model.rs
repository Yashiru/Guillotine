//! The trained BPE model: encode, batch-encode, decode.

use std::cell::RefCell;

use rayon::prelude::*;
use rustc_hash::FxHashMap;

use crate::pre_tokenizer::{Gpt2PreTokenizer, PreTokenizer};
use crate::vocab::Vocab;
use crate::Pair;

thread_local! {
    /// Per-thread encode scratch, retained across `encode` calls so a batch of
    /// small strings does not re-allocate the linked-list buffers each time.
    static SCRATCH: RefCell<Scratch> = RefCell::new(Scratch::default());
}

/// Above this input size, [`Bpe::encode_parallel`] splits the text and uses rayon.
const PARALLEL_THRESHOLD: usize = 256 * 1024;

/// A trained byte-pair-encoding tokenizer: a vocabulary, the merge ranks, and the
/// pre-tokenizer that decides chunk boundaries.
///
/// Build one with [`BpeTrainer`](crate::BpeTrainer) or load one with
/// [`serialization::load`](crate::serialization::load).
pub struct Bpe {
    /// Learned merges in order, `((left_id, right_id), new_id)` - kept for serialization.
    merges: Vec<(Pair, u32)>,
    /// `pair -> merged id`; here the merged id is also the pair's rank.
    ranks: FxHashMap<Pair, u32>,
    vocab: Vocab,
    pre: Gpt2PreTokenizer,
}

impl Bpe {
    /// Assemble a model from its parts (used by the trainer and the loader).
    pub(crate) fn from_parts(
        merges: Vec<(Pair, u32)>,
        ranks: FxHashMap<Pair, u32>,
        vocab: Vocab,
        pre: Gpt2PreTokenizer,
    ) -> Self {
        Self {
            merges,
            ranks,
            vocab,
            pre,
        }
    }

    /// Number of tokens in the vocabulary.
    pub fn vocab_size(&self) -> usize {
        self.vocab.len()
    }

    /// The pre-tokenization pattern this model encodes with.
    pub fn pattern(&self) -> &str {
        self.pre.pattern()
    }

    /// The learned merges, in order.
    pub fn merges(&self) -> &[(Pair, u32)] {
        &self.merges
    }

    /// The vocabulary.
    pub fn vocab(&self) -> &Vocab {
        &self.vocab
    }

    /// Encode `text` into a list of token ids (single-threaded).
    pub fn encode(&self, text: &str) -> Vec<u32> {
        SCRATCH.with(|cell| {
            let mut scratch = cell.borrow_mut();
            let mut out = Vec::new();
            self.pre.for_each_chunk(text, &mut |chunk| {
                self.encode_chunk_into(chunk.as_bytes(), &mut out, &mut scratch);
            });
            out
        })
    }

    /// Encode many strings in parallel (rayon). Equivalent to mapping [`encode`](Self::encode).
    pub fn encode_batch(&self, texts: &[String]) -> Vec<Vec<u32>> {
        texts.par_iter().map(|t| self.encode(t)).collect()
    }

    /// Encode a single (large) string using rayon by splitting it at safe boundaries.
    ///
    /// Produces exactly the same ids as [`encode`](Self::encode): blocks are cut at
    /// the start of a whitespace run (the previous char is non-whitespace), which is
    /// always a pre-token boundary, and the GPT-2 whitespace lookahead only ever
    /// looks forward, into the next block, which is left intact. Below
    /// `PARALLEL_THRESHOLD` it just calls `encode`.
    pub fn encode_parallel(&self, text: &str) -> Vec<u32> {
        if text.len() < PARALLEL_THRESHOLD {
            return self.encode(text);
        }
        let n_blocks = rayon::current_num_threads().max(1);
        let mut bounds = Vec::with_capacity(n_blocks + 1);
        bounds.push(0);
        bounds.extend(safe_split_points(text, n_blocks));
        bounds.push(text.len());

        let parts: Vec<Vec<u32>> = bounds
            .windows(2)
            .collect::<Vec<_>>()
            .par_iter()
            .map(|w| self.encode(&text[w[0]..w[1]]))
            .collect();
        parts.concat()
    }

    /// Decode token ids back into a string. Lossy on ids that land on incomplete
    /// UTF-8 (matches Python's `errors="replace"`).
    pub fn decode(&self, ids: &[u32]) -> String {
        let mut bytes = Vec::new();
        for &id in ids {
            if let Some(tok) = self.vocab.bytes(id) {
                bytes.extend_from_slice(tok);
            }
        }
        String::from_utf8_lossy(&bytes).into_owned()
    }

    /// BPE one chunk and append its token ids to `out`, using `s` as scratch.
    ///
    /// Tokens live in `s.ids`, threaded by a doubly linked list (`prev`/`next`); the
    /// rank of the pair starting at each live token is cached in `s.rank`, so the
    /// inner loop scans cached `u32`s. A merge is an O(1) unlink plus exactly two
    /// rank recomputations, so the rank map is touched O(len) times per chunk, not
    /// O(len^2). Each pass merges the leftmost minimum-rank pair, which yields the
    /// standard BPE result (byte-for-byte identical to tiktoken on the same merges).
    fn encode_chunk_into(&self, bytes: &[u8], out: &mut Vec<u32>, s: &mut Scratch) {
        let n = bytes.len();
        if n == 0 {
            return;
        }
        // Fast path: the whole chunk is already a token (the common case for words).
        if let Some(id) = self.vocab.id_of(bytes) {
            out.push(id);
            return;
        }
        if n == 1 {
            out.push(bytes[0] as u32);
            return;
        }
        let ranks = &self.ranks;
        let rank_of = |a: u32, b: u32| ranks.get(&(a, b)).copied().unwrap_or(u32::MAX);

        let (ids, next, prev, rank) = (&mut s.ids, &mut s.next, &mut s.prev, &mut s.rank);
        ids.clear();
        ids.extend(bytes.iter().map(|&b| b as u32));
        next.clear();
        next.extend(1..=n); // next[i] = next live index, or n past the end
        prev.clear();
        prev.extend((0..n).map(|i| i.wrapping_sub(1))); // prev[0] == usize::MAX
        rank.clear();
        rank.extend((0..n).map(|i| {
            if i + 1 < n {
                rank_of(ids[i], ids[i + 1])
            } else {
                u32::MAX
            }
        }));

        loop {
            // Leftmost live token whose cached pair rank is minimal (no map lookups here).
            let mut best = usize::MAX;
            let mut best_rank = u32::MAX;
            let mut i = 0;
            while next[i] < n {
                if rank[i] < best_rank {
                    best_rank = rank[i];
                    best = i;
                }
                i = next[i];
            }
            if best == usize::MAX {
                break; // no remaining pair has a learned merge
            }

            // Merge `best` with its right neighbour: new id is the rank (rank == merged id).
            let j = next[best];
            let jn = next[j];
            ids[best] = best_rank;
            next[best] = jn;
            if jn < n {
                prev[jn] = best;
            }
            // Only the merged token's own pair and its left neighbour's pair changed.
            rank[best] = if jn < n {
                rank_of(ids[best], ids[jn])
            } else {
                u32::MAX
            };
            let p = prev[best];
            if p != usize::MAX {
                rank[p] = rank_of(ids[p], ids[best]);
            }
        }

        // Emit the surviving tokens in order by walking the linked list.
        let mut i = 0;
        while i < n {
            out.push(ids[i]);
            i = next[i];
        }
    }
}

/// Reusable scratch for chunk encoding, so encoding a whole text allocates these
/// once and refills them per chunk (pre-tokens are tiny and there are millions).
#[derive(Default)]
struct Scratch {
    ids: Vec<u32>,
    next: Vec<usize>,
    prev: Vec<usize>,
    rank: Vec<u32>,
}

/// Up to `n_blocks - 1` interior byte offsets, each at the start of a whitespace
/// run at or after an evenly-spaced target. Splitting there is safe (see
/// [`Bpe::encode_parallel`]). Single pass, no per-word allocation.
fn safe_split_points(text: &str, n_blocks: usize) -> Vec<usize> {
    if n_blocks <= 1 {
        return Vec::new();
    }
    let len = text.len();
    let mut points = Vec::with_capacity(n_blocks - 1);
    let mut next_k = 1usize;
    let mut prev_ws = true; // leading whitespace is not a useful split point anyway
    for (i, c) in text.char_indices() {
        if next_k >= n_blocks {
            break;
        }
        let target = len * next_k / n_blocks;
        let ws = c.is_whitespace();
        if i >= target && ws && !prev_ws {
            points.push(i);
            next_k += 1;
        }
        prev_ws = ws;
    }
    points
}

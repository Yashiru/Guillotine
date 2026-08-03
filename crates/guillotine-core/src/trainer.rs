//! BPE training: learn merges from a corpus, up to a target vocabulary size.

use std::cmp::Ordering;
use std::collections::{BinaryHeap, HashMap, HashSet};

use rustc_hash::FxHashMap;

use crate::model::Bpe;
use crate::pre_tokenizer::Gpt2PreTokenizer;
use crate::vocab::Vocab;
use crate::Pair;

/// A max-heap entry: ordered by `count`, ties broken by the *smaller* `pair` so
/// `pop` reproduces a deterministic argmax (most frequent pair, then smaller pair).
/// Entries are never removed; a popped entry is ignored when its `count` no longer
/// matches `counts` (lazy deletion).
#[derive(Clone, Copy, PartialEq, Eq)]
struct HeapEntry {
    count: i64,
    pair: Pair,
}

impl Ord for HeapEntry {
    fn cmp(&self, other: &Self) -> Ordering {
        self.count
            .cmp(&other.count)
            .then_with(|| other.pair.cmp(&self.pair)) // reversed: smaller pair wins ties
    }
}

impl PartialOrd for HeapEntry {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

/// Replace every non-overlapping occurrence of `pair` with `new_id` (left to right).
fn merge_seq(ids: &[u32], pair: Pair, new_id: u32) -> Vec<u32> {
    let mut out = Vec::with_capacity(ids.len());
    let mut i = 0;
    while i < ids.len() {
        if i + 1 < ids.len() && ids[i] == pair.0 && ids[i + 1] == pair.1 {
            out.push(new_id);
            i += 2;
        } else {
            out.push(ids[i]);
            i += 1;
        }
    }
    out
}

/// Learns BPE merges from a corpus. Build with [`new`](Self::new), then
/// [`train`](Self::train) (or [`train_with_progress`](Self::train_with_progress)).
pub struct BpeTrainer {
    vocab_size: usize,
    pre: Gpt2PreTokenizer,
}

impl BpeTrainer {
    /// A trainer targeting `vocab_size` tokens, using the default GPT-2 pattern.
    pub fn new(vocab_size: usize) -> Self {
        Self {
            vocab_size,
            pre: Gpt2PreTokenizer::new(),
        }
    }

    /// A trainer that pre-tokenizes with `pre` instead of the default splitter.
    pub fn with_pre_tokenizer(vocab_size: usize, pre: Gpt2PreTokenizer) -> Self {
        Self { vocab_size, pre }
    }

    /// Learn merges on `text`, returning a trained [`Bpe`].
    pub fn train(&self, text: &str) -> Bpe {
        self.train_with_progress(text, |_| {})
    }

    /// Like [`train`](Self::train), but calls `on_step(n)` after the n-th merge
    /// (1-based) - for a live progress bar.
    pub fn train_with_progress(&self, text: &str, mut on_step: impl FnMut(usize)) -> Bpe {
        // Frequency of each pre-token chunk.
        let mut freqs: HashMap<&str, i64> = HashMap::new();
        for w in self.pre.chunks(text) {
            *freqs.entry(w).or_insert(0) += 1;
        }

        // Each unique chunk becomes a sequence of its UTF-8 byte ids, with a weight.
        let mut words: Vec<Vec<u32>> = Vec::with_capacity(freqs.len());
        let mut wfreq: Vec<i64> = Vec::with_capacity(freqs.len());
        for (w, f) in &freqs {
            words.push(w.bytes().map(|b| b as u32).collect());
            wfreq.push(*f);
        }

        let mut vocab: Vec<Vec<u8>> = (0..256u32).map(|b| vec![b as u8]).collect();
        let mut merges: Vec<(Pair, u32)> = Vec::new();
        let mut ranks: FxHashMap<Pair, u32> = FxHashMap::default();

        // Global adjacent-pair counts + an index of which words contain each pair,
        // so a merge only has to rescan the affected words.
        let mut counts: HashMap<Pair, i64> = HashMap::new();
        let mut where_: HashMap<Pair, HashSet<usize>> = HashMap::new();
        for (i, w) in words.iter().enumerate() {
            for p in w.windows(2) {
                let pair = (p[0], p[1]);
                *counts.entry(pair).or_insert(0) += wfreq[i];
                where_.entry(pair).or_default().insert(i);
            }
        }

        // Lazy max-heap over pair counts: pop the best pair in O(log n) rather than
        // scanning every distinct pair each merge. Updated counts are pushed;
        // outdated entries are discarded at pop time.
        let mut heap: BinaryHeap<HeapEntry> = counts
            .iter()
            .map(|(&pair, &count)| HeapEntry { count, pair })
            .collect();

        let num_merges = self.vocab_size.saturating_sub(256);
        for k in 0..num_merges {
            // Most frequent pair (ties -> smallest pair), skipping stale heap entries.
            let best_pair = loop {
                match heap.pop() {
                    None => break None,
                    Some(e) if counts.get(&e.pair) == Some(&e.count) => break Some(e.pair),
                    Some(_) => continue,
                }
            };
            let best_pair = match best_pair {
                Some(p) => p,
                None => break, // no positive-count pair left
            };

            let new_id = (256 + k) as u32;
            merges.push((best_pair, new_id));
            ranks.insert(best_pair, new_id);
            let mut nv = vocab[best_pair.0 as usize].clone();
            nv.extend_from_slice(&vocab[best_pair.1 as usize]);
            vocab.push(nv);

            // Snapshot the affected words, then re-merge each and patch the deltas.
            let affected: Vec<usize> = where_
                .get(&best_pair)
                .map(|s| s.iter().copied().collect())
                .unwrap_or_default();
            for i in affected {
                let f = wfreq[i];
                // Drop this word's old pair contributions...
                for p in words[i].windows(2) {
                    let pair = (p[0], p[1]);
                    if let Some(c) = counts.get_mut(&pair) {
                        *c -= f;
                        let nc = *c;
                        if nc <= 0 {
                            counts.remove(&pair);
                        } else {
                            heap.push(HeapEntry { count: nc, pair });
                        }
                    }
                    if let Some(s) = where_.get_mut(&pair) {
                        s.remove(&i);
                        if s.is_empty() {
                            where_.remove(&pair);
                        }
                    }
                }
                // ...apply the merge...
                words[i] = merge_seq(&words[i], best_pair, new_id);
                // ...and add the new ones.
                for p in words[i].windows(2) {
                    let pair = (p[0], p[1]);
                    let e = counts.entry(pair).or_insert(0);
                    *e += f;
                    heap.push(HeapEntry { count: *e, pair });
                    where_.entry(pair).or_default().insert(i);
                }
            }
            counts.remove(&best_pair);
            where_.remove(&best_pair);
            on_step(k + 1);
        }

        // Fresh pre-tokenizer for the model from the same (already-valid) pattern.
        let pre = Gpt2PreTokenizer::with_pattern(self.pre.pattern())
            .expect("trainer pattern already validated");
        Bpe::from_parts(merges, ranks, Vocab::from_id_to_bytes(vocab), pre)
    }
}

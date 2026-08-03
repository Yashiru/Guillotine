//! Guillotine - an ultra-fast Rust byte-pair-encoding tokenizer.
//!
//! GPT-2 style: the text is split with a regex, then BPE merges are learned
//! *inside* each chunk (merges never cross a chunk boundary). A trained tokenizer
//! serializes to a single JSON file (`merges` + `vocab`). Because it works on raw
//! bytes, a Guillotine-trained vocabulary maps 1:1 onto tiktoken's
//! `mergeable_ranks`, which is what makes the exact-parity encode benchmark
//! against tiktoken possible (see `benchmarks/parity.py`).
//!
//! Training uses an incremental pair-count index (only the words touched by a
//! merge are rescanned) and batch encoding is parallelized with rayon.

use std::cmp::Ordering;
use std::collections::{BinaryHeap, HashMap, HashSet};
use std::sync::LazyLock;

use fancy_regex::Regex;
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::PyBytes;
use rayon::prelude::*;
use rustc_hash::FxHashMap;
use serde::{Deserialize, Serialize};

/// GPT-2 / GPT-4 style pre-tokenization pattern (identical to the Python one).
const PATTERN: &str =
    r"'(?:[sdmt]|ll|ve|re)| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+";

static RE: LazyLock<Regex> = LazyLock::new(|| Regex::new(PATTERN).expect("valid pattern"));

type Pair = (u32, u32);

/// A max-heap entry for training: ordered by `count`, and on ties by the
/// *smallest* `pair` - so `pop` reproduces the old linear argmax exactly
/// (most frequent pair, ties broken by the smaller pair) and merges are
/// bit-for-bit identical. Entries are never removed; a popped entry is ignored
/// when its `count` no longer matches `counts` (lazy deletion).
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

/// Split text into chunks exactly as the regex `findall` would.
fn pretokenize(text: &str) -> Vec<&str> {
    RE.find_iter(text)
        .filter_map(|m| m.ok())
        .map(|m| m.as_str())
        .collect()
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

/// A trained tokenizer: ordered merges (for save), rank lookup (for encode),
/// id -> bytes (for decode), and a bytes -> id map for the whole-chunk fast path.
#[derive(Clone)]
struct Core {
    merges: Vec<(Pair, u32)>,
    ranks: FxHashMap<Pair, u32>,
    vocab: Vec<Vec<u8>>,
    /// Inverse of `vocab`: a whole pre-token that already equals a vocab entry
    /// encodes to that single id without running BPE at all (the common case for
    /// words after training on a large corpus).
    token_of: FxHashMap<Vec<u8>, u32>,
    pattern: String,
}

/// Build the `bytes -> id` map from a finished `vocab`.
fn build_token_of(vocab: &[Vec<u8>]) -> FxHashMap<Vec<u8>, u32> {
    vocab.iter().enumerate().map(|(i, b)| (b.clone(), i as u32)).collect()
}

/// Learn BPE merges on `text` up to `vocab_size` tokens.
///
/// `on_step(n)` is invoked after the n-th merge (1-based), for progress reporting.
fn train_core(text: &str, vocab_size: usize, mut on_step: impl FnMut(usize)) -> Core {
    // Frequency of each pre-token chunk.
    let mut freqs: HashMap<&str, i64> = HashMap::new();
    for w in pretokenize(text) {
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
    // scanning every distinct pair each merge. Whenever a count changes below we
    // push the new value; outdated entries are discarded at pop time.
    let mut heap: BinaryHeap<HeapEntry> = counts
        .iter()
        .map(|(&pair, &count)| HeapEntry { count, pair })
        .collect();

    let num_merges = vocab_size.saturating_sub(256);
    for k in 0..num_merges {
        // Most frequent pair (ties -> smallest pair), skipping stale heap entries
        // whose count no longer matches `counts`.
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
                        heap.push(HeapEntry { count: nc, pair }); // pair got rarer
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

    let token_of = build_token_of(&vocab);
    Core {
        merges,
        ranks,
        vocab,
        token_of,
        pattern: PATTERN.to_string(),
    }
}

/// Reusable scratch for `encode_chunk_into`. Encoding a whole text allocates
/// these once and refills them per chunk, instead of one allocation per chunk
/// (pre-tokens are tiny and there are millions of them, so that dominated).
#[derive(Default)]
struct Scratch {
    ids: Vec<u32>,
    next: Vec<usize>,
    prev: Vec<usize>,
    rank: Vec<u32>,
}

/// BPE one chunk and append its token ids to `out`, using `s` as scratch.
///
/// Tokens live in `s.ids`, threaded by a doubly linked list (`prev`/`next`). The
/// rank of the pair starting at each live token is **cached** in `s.rank`, so the
/// inner loop scans cached `u32`s instead of hitting the `ranks` map every step.
/// A merge is an O(1) unlink plus exactly two rank recomputations (the merged
/// token and its left neighbour), so the map is touched O(len) times total rather
/// than O(len^2) like a rescan-everything loop.
///
/// Each pass merges the leftmost minimum-rank pair; repeating that is equivalent
/// to merging every occurrence of the min pair at once, so the output is the same
/// standard BPE result (asserted against the Python reference and tiktoken).
fn encode_chunk_into(bytes: &[u8], core: &Core, out: &mut Vec<u32>, s: &mut Scratch) {
    let n = bytes.len();
    if n == 0 {
        return;
    }
    // Fast path: the whole chunk is already a token (the common case for words),
    // so emit its id and skip BPE entirely.
    if let Some(&id) = core.token_of.get(bytes) {
        out.push(id);
        return;
    }
    if n == 1 {
        out.push(bytes[0] as u32);
        return;
    }
    let ranks = &core.ranks;
    let rank_of = |a: u32, b: u32| ranks.get(&(a, b)).copied().unwrap_or(u32::MAX);

    let (ids, next, prev, rank) = (&mut s.ids, &mut s.next, &mut s.prev, &mut s.rank);
    ids.clear();
    ids.extend(bytes.iter().map(|&b| b as u32));
    next.clear();
    next.extend(1..=n); // next[i] = next live index, or n past the end
    prev.clear();
    prev.extend((0..n).map(|i| i.wrapping_sub(1))); // prev[0] == usize::MAX
    rank.clear();
    rank.extend((0..n).map(|i| if i + 1 < n { rank_of(ids[i], ids[i + 1]) } else { u32::MAX }));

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
        rank[best] = if jn < n { rank_of(ids[best], ids[jn]) } else { u32::MAX };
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

fn encode_text(text: &str, core: &Core) -> Vec<u32> {
    let mut out = Vec::new();
    let mut scratch = Scratch::default();
    for m in RE.find_iter(text) {
        if let Ok(m) = m {
            encode_chunk_into(m.as_str().as_bytes(), core, &mut out, &mut scratch);
        }
    }
    out
}

fn decode_ids(ids: &[u32], vocab: &[Vec<u8>]) -> String {
    let mut bytes = Vec::new();
    for &id in ids {
        if let Some(tok) = vocab.get(id as usize) {
            bytes.extend_from_slice(tok);
        }
    }
    // Lossy: generated ids can land on incomplete UTF-8 (matches Python's errors="replace").
    String::from_utf8_lossy(&bytes).into_owned()
}

// --------------------------------------------------------------------------- //
// JSON persistence (same schema as the Python `save`/`load`)
// --------------------------------------------------------------------------- //
#[derive(Serialize, Deserialize)]
struct TokJson {
    pattern: String,
    vocab_size: usize,
    merges: Vec<(u32, u32, u32)>,
    vocab: HashMap<String, String>, // str(id) -> hex(bytes)
}

fn save_core(core: &Core, path: &str) -> Result<(), Box<dyn std::error::Error>> {
    let vocab = core
        .vocab
        .iter()
        .enumerate()
        .map(|(i, t)| (i.to_string(), hex::encode(t)))
        .collect();
    let j = TokJson {
        pattern: core.pattern.clone(),
        vocab_size: core.vocab.len(),
        merges: core.merges.iter().map(|&((a, b), i)| (a, b, i)).collect(),
        vocab,
    };
    std::fs::write(path, serde_json::to_string_pretty(&j)?)?;
    Ok(())
}

fn load_core(path: &str) -> Result<Core, Box<dyn std::error::Error>> {
    let j: TokJson = serde_json::from_str(&std::fs::read_to_string(path)?)?;
    let mut ranks = FxHashMap::default();
    let mut merges = Vec::with_capacity(j.merges.len());
    for (a, b, idx) in &j.merges {
        ranks.insert((*a, *b), *idx);
        merges.push(((*a, *b), *idx));
    }
    let mut vocab = vec![Vec::new(); j.vocab_size];
    for (k, v) in &j.vocab {
        let id: usize = k.parse()?;
        if id < vocab.len() {
            vocab[id] = hex::decode(v)?;
        }
    }
    let token_of = build_token_of(&vocab);
    Ok(Core {
        merges,
        ranks,
        vocab,
        token_of,
        pattern: j.pattern,
    })
}

// --------------------------------------------------------------------------- //
// PyO3 bindings
// --------------------------------------------------------------------------- //
/// A trained byte-pair-encoding tokenizer.
#[pyclass]
struct Tokenizer {
    core: Core,
}

#[pymethods]
impl Tokenizer {
    /// Train a new tokenizer on `text` up to `vocab_size` tokens.
    ///
    /// `progress`, if given, is called as `progress(step, total)` a couple of
    /// hundred times over the run (throttled) for a live progress bar.
    #[staticmethod]
    #[pyo3(signature = (text, vocab_size, progress=None))]
    fn train(
        py: Python<'_>,
        text: String,
        vocab_size: usize,
        progress: Option<Py<PyAny>>,
    ) -> Self {
        let total = vocab_size.saturating_sub(256);
        let stride = (total / 200).max(1); // ~200 updates, keep callback overhead tiny
        let core = py.allow_threads(|| {
            train_core(&text, vocab_size, |step| {
                if let Some(cb) = progress.as_ref() {
                    if step % stride == 0 || step == total {
                        // briefly reacquire the GIL to call back into Python
                        Python::with_gil(|py| {
                            let _ = cb.bind(py).call1((step, total));
                        });
                    }
                }
            })
        });
        Tokenizer { core }
    }

    /// Encode a string into a list of token ids.
    fn encode(&self, text: &str) -> Vec<u32> {
        encode_text(text, &self.core)
    }

    /// Encode many strings in parallel (releases the GIL).
    fn encode_batch(&self, py: Python<'_>, texts: Vec<String>) -> Vec<Vec<u32>> {
        py.allow_threads(|| {
            texts
                .par_iter()
                .map(|t| encode_text(t, &self.core))
                .collect()
        })
    }

    /// Encode `text`, returning the ids packed as little-endian u16 bytes.
    ///
    /// Bulk path for large corpora: avoids handing Python a list of hundreds of
    /// millions of int objects (tens of GB of RAM). The caller wraps the result
    /// with `numpy.frombuffer(..., dtype="<u2")`. Requires vocab_size <= 65536.
    fn encode_u16_bytes<'py>(&self, py: Python<'py>, text: &str) -> PyResult<Bound<'py, PyBytes>> {
        if self.core.vocab.len() > 65536 {
            return Err(PyValueError::new_err(
                "encode_u16_bytes requires vocab_size <= 65536",
            ));
        }
        let ids = py.allow_threads(|| encode_text(text, &self.core));
        PyBytes::new_with(py, ids.len() * 2, |buf| {
            for (i, &id) in ids.iter().enumerate() {
                buf[2 * i..2 * i + 2].copy_from_slice(&(id as u16).to_le_bytes());
            }
            Ok(())
        })
    }

    /// Decode a list of token ids back into a string.
    fn decode(&self, ids: Vec<u32>) -> String {
        decode_ids(&ids, &self.core.vocab)
    }

    /// Serialize to a JSON file (same schema as the Python implementation).
    fn save(&self, path: &str) -> PyResult<()> {
        save_core(&self.core, path).map_err(|e| PyValueError::new_err(e.to_string()))
    }

    /// Load a tokenizer from a JSON file produced by `save` (or the Python one).
    #[staticmethod]
    fn load(path: &str) -> PyResult<Self> {
        let core = load_core(path).map_err(|e| PyValueError::new_err(e.to_string()))?;
        Ok(Tokenizer { core })
    }

    #[getter]
    fn vocab_size(&self) -> usize {
        self.core.vocab.len()
    }

    #[getter]
    fn pattern(&self) -> String {
        self.core.pattern.clone()
    }

    /// The learned merges as (p0, p1, id) triples, in order, used by the parity test.
    fn merges_list(&self) -> Vec<(u32, u32, u32)> {
        self.core.merges.iter().map(|&((a, b), i)| (a, b, i)).collect()
    }

    fn __repr__(&self) -> String {
        format!("Tokenizer(vocab_size={})", self.core.vocab.len())
    }
}

#[pymodule]
fn guillotine(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<Tokenizer>()?;
    Ok(())
}

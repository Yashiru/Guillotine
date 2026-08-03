//! Python bindings for the Guillotine BPE tokenizer.
//!
//! A thin `#[pyclass] Tokenizer` over [`guillotine_core::Bpe`]: it owns the GIL
//! and threading concerns (release the GIL for CPU-bound work, reacquire it to
//! call the progress callback), the bulk `u16` output path, and error translation.

use guillotine_core::{serialization, Bpe, BpeTrainer, Error};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::PyBytes;

/// Map a core error onto a Python exception.
fn to_pyerr(e: Error) -> PyErr {
    PyValueError::new_err(e.to_string())
}

/// A trained byte-pair-encoding tokenizer.
#[pyclass]
struct Tokenizer {
    inner: Bpe,
}

#[pymethods]
impl Tokenizer {
    /// Train a new tokenizer on `text` up to `vocab_size` tokens.
    ///
    /// `progress`, if given, is called as `progress(step, total)` a couple of
    /// hundred times over the run (throttled) for a live progress bar.
    #[staticmethod]
    #[pyo3(signature = (text, vocab_size, progress=None))]
    fn train(py: Python<'_>, text: String, vocab_size: usize, progress: Option<Py<PyAny>>) -> Self {
        let total = vocab_size.saturating_sub(256);
        let stride = (total / 200).max(1); // ~200 updates, keep callback overhead tiny
        let inner = py.allow_threads(|| {
            BpeTrainer::new(vocab_size).train_with_progress(&text, |step| {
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
        Tokenizer { inner }
    }

    /// Encode a string into a list of token ids (single-threaded).
    fn encode(&self, text: &str) -> Vec<u32> {
        self.inner.encode(text)
    }

    /// Encode one large string in parallel by splitting it at safe boundaries
    /// (releases the GIL). Produces the same ids as `encode`.
    fn encode_parallel(&self, py: Python<'_>, text: &str) -> Vec<u32> {
        py.allow_threads(|| self.inner.encode_parallel(text))
    }

    /// Encode many strings in parallel (releases the GIL).
    fn encode_batch(&self, py: Python<'_>, texts: Vec<String>) -> Vec<Vec<u32>> {
        py.allow_threads(|| self.inner.encode_batch(&texts))
    }

    /// Encode `text`, returning the ids packed as little-endian u16 bytes.
    ///
    /// Bulk path for large corpora: avoids handing Python hundreds of millions of
    /// int objects. The caller wraps the result with
    /// `numpy.frombuffer(..., dtype="<u2")`. Requires vocab_size <= 65536.
    fn encode_u16_bytes<'py>(&self, py: Python<'py>, text: &str) -> PyResult<Bound<'py, PyBytes>> {
        if self.inner.vocab_size() > 65536 {
            return Err(PyValueError::new_err(
                "encode_u16_bytes requires vocab_size <= 65536",
            ));
        }
        let ids = py.allow_threads(|| self.inner.encode(text));
        PyBytes::new_with(py, ids.len() * 2, |buf| {
            for (i, &id) in ids.iter().enumerate() {
                buf[2 * i..2 * i + 2].copy_from_slice(&(id as u16).to_le_bytes());
            }
            Ok(())
        })
    }

    /// Decode a list of token ids back into a string.
    fn decode(&self, ids: Vec<u32>) -> String {
        self.inner.decode(&ids)
    }

    /// Serialize to a JSON file (schema shared with the Python reference).
    fn save(&self, path: &str) -> PyResult<()> {
        serialization::save(&self.inner, path).map_err(to_pyerr)
    }

    /// Load a tokenizer from a JSON file produced by `save`.
    #[staticmethod]
    fn load(path: &str) -> PyResult<Self> {
        let inner = serialization::load(path).map_err(to_pyerr)?;
        Ok(Tokenizer { inner })
    }

    #[getter]
    fn vocab_size(&self) -> usize {
        self.inner.vocab_size()
    }

    #[getter]
    fn pattern(&self) -> String {
        self.inner.pattern().to_string()
    }

    /// The learned merges as `(p0, p1, id)` triples, in order (used by the parity test).
    fn merges_list(&self) -> Vec<(u32, u32, u32)> {
        self.inner
            .merges()
            .iter()
            .map(|&((a, b), i)| (a, b, i))
            .collect()
    }

    fn __repr__(&self) -> String {
        format!("Tokenizer(vocab_size={})", self.inner.vocab_size())
    }
}

#[pymodule]
fn _guillotine(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<Tokenizer>()?;
    Ok(())
}

# guillotine-core

The pure-Rust engine behind [Guillotine](https://github.com/Yashiru/Guillotine):
a byte-pair-encoding tokenizer with GPT-2 style pre-tokenization, fast training
(incremental pair-count index + lazy max-heap) and a fast whole-chunk encode path.

Because it works on raw bytes, a trained vocabulary maps 1:1 onto tiktoken's
`mergeable_ranks`.

```rust
use guillotine_core::{BpeTrainer, serialization};

let bpe = BpeTrainer::new(16_384).train(corpus);
let ids = bpe.encode("pub fn main() {}");
let text = bpe.decode(&ids);
serialization::save(&bpe, "tokenizer.json")?;
```

The Python bindings live in the `guillotine-py` crate of the same repository.

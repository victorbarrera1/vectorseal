# Attribution and third-party terms

VectorSeal's original application source is MIT licensed (`LICENSE`). The original 48-card corpus is separately dedicated under CC0-1.0 (`data/LICENSE`).

The optional local model benchmark refers to these upstream Hugging Face repositories and pinned revisions:

- [sentence-transformers/all-MiniLM-L6-v2](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2), revision `08b0509821a5f27c1977448d324e48f1d3c9bcef`, model card declares Apache-2.0.
- [sentence-transformers/paraphrase-MiniLM-L3-v2](https://huggingface.co/sentence-transformers/paraphrase-MiniLM-L3-v2), revision `4056ec5a34457110fd02a60216d646e012dbd988`, model card declares Apache-2.0.

Both repositories describe 384-dimensional sentence embeddings. The project ZIP does not contain upstream model weights. Model artifacts are fetched to the user's local Hugging Face cache only when real model mode is run; loading explicitly requires safetensors and disables remote code. Upstream model terms remain separate from the VectorSeal code and corpus licenses.

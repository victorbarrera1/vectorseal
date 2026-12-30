# VectorSeal

**Portable preflight for vector index compatibility.** VectorSeal fingerprints how an index was built and blocks query/index mismatches even when embedding dimensions are identical. It also measures retrieval quality for same-model and cross-model pairs.

## Quickstart (English)

Requires Python 3.10+. No runtime dependencies for fixture mode.

```bash
python -m venv .venv
. .venv/bin/activate                 # Windows: .venv\Scripts\activate
pip install -e .
vectorseal serve --host 0.0.0.0 --port 3000
```

Open `http://localhost:3000`. The UI defaults to an explicit deterministic fixture. Run the CLI with `vectorseal benchmark --mode fixture --out results.json`. For CPU inference on Linux, install the CPU PyTorch wheel first, then the optional model stack: `pip install --index-url https://download.pytorch.org/whl/cpu 'torch>=2.2,<2.4'`, `pip install -e '.[models]'`, then run `vectorseal benchmark --mode models`. GPU users should install a matching PyTorch build first. This downloads only model repositories' safetensors weights and tokenizer/config files using `trust_remote_code=False` and `use_safetensors=True`. Both encoders are mean-pooled with attention masks and L2-normalized. No API key or hosted inference service is used.

To check manifests, save each manifest JSON and run:

```bash
vectorseal check index-manifest.json query-manifest.json
```

The command exits 2 on mismatch. HTTP API: `POST /api/benchmark` with `{"mode":"fixture"|"models"}`; `POST /api/check` with `{"index":{...},"query":{...}}`.

## Quickstart (Español)

Requiere Python 3.10+. El modo fixture no necesita dependencias externas.

```bash
python -m venv .venv
. .venv/bin/activate                 # Windows: .venv\Scripts\activate
pip install -e .
vectorseal serve --host 0.0.0.0 --port 3000
```

Abre `http://localhost:3000`. La interfaz empieza en fixture determinista y lo identifica como tal. Ejecuta `vectorseal benchmark --mode fixture --out resultados.json`. Para inferencia local en CPU en Linux, instala primero PyTorch CPU con `pip install --index-url https://download.pytorch.org/whl/cpu 'torch>=2.2,<2.4'`, después `pip install -e '.[models]'` y ejecuta `vectorseal benchmark --mode models`. En GPU, instala primero la compilación de PyTorch apropiada. Se usa `safetensors`, `trust_remote_code=False` y `use_safetensors=True`; no requiere clave API ni inferencia alojada.

Para comparar manifiestos guardados: `vectorseal check manifiesto-indice.json manifiesto-consulta.json`. El CLI termina con código 2 si detecta incompatibilidad. API HTTP: `POST /api/benchmark` recibe `{"mode":"fixture"|"models"}`; `POST /api/check` recibe `{"index":{...},"query":{...}}`.

## Reproducible benchmark and limits

The bundled corpus contains 48 original knowledge cards and one query per card, with explicitly labeled relevant document IDs. It is offered as CC0-1.0 and is intentionally small. `recall@k` is binary “at least one labeled relevant result in top k”; `MRR` uses the rank of the first relevant result. A/A and B/B encode both sides with one model; A/B encodes the query with A and corpus with B. These are not broad model quality claims.

`fixture` uses deterministic hashed lexical features, not neural embeddings. Its measurements are functional checks of the retrieval pipeline only. `models` runs actual local transformer inference; it requires optional PyTorch/Transformers packages and downloads model artifacts from Hugging Face. Never cite fixture scores as model results.

## Models and licenses

- `sentence-transformers/all-MiniLM-L6-v2`, pinned revision `08b0509821a5f27c1977448d324e48f1d3c9bcef`, 384 dimensions, Apache-2.0.
- `sentence-transformers/paraphrase-MiniLM-L3-v2`, pinned revision `4056ec5a34457110fd02a60216d646e012dbd988`, 384 dimensions, Apache-2.0.

See [model cards](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2) and [model cards](https://huggingface.co/sentence-transformers/paraphrase-MiniLM-L3-v2) for upstream details and terms. The original application code is MIT (see `LICENSE`). The independent demo corpus is CC0-1.0 (see `data/LICENSE`). Upstream model licenses are separate and remain Apache-2.0.

## Manifest contract

Each manifest includes model identifier, pinned revision, pooling recipe, normalization, similarity metric, canonical corpus SHA-256 and dimension. Compatibility requires exact equality across every field, and incomplete manifests are rejected. The fingerprint does not prove that an index's stored bytes are correct; it detects metadata/content identity drift represented by the manifest. Both example encoders have 384 dimensions, so dimension equality alone cannot establish compatibility. The included A/B score is a measurement on this corpus and does not imply that cross-model retrieval always fails.

## Development

```bash
python -m unittest discover -s tests -v
```

MIT license applies to original code. Dataset and pretrained models have separate terms.

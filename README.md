# mlx-qwen-embedding-swift

Qwen3-Embedding-0.6B as an MLXEngine `ModelPackage` — the canonical **`embed`** surface
(contract **1.15.0**, engine ≥ **0.20.0**): text → L2-normalized dense vectors for semantic
retrieval. First consumer: MLXCompanion's semantic memory (sqlite-vec KNN ⊕ FTS5 via RRF).

- **Module** `MLXQwenEmbedding` · **package class** `QwenEmbeddingPackage`
- **Weights** (Apache-2.0): [`mlx-community/Qwen3-Embedding-0.6B-8bit`](https://huggingface.co/mlx-community/Qwen3-Embedding-0.6B-8bit) (default, 633 MB) ·
  [`mlx-community/Qwen3-Embedding-0.6B-4bit-DWQ`](https://huggingface.co/mlx-community/Qwen3-Embedding-0.6B-4bit-DWQ) (budget, 335 MB)
- **Path-A reuse**: `model_type = qwen3` loads through MLXLLM's stock `Qwen3Model`; the inner
  model's output IS the final-norm `last_hidden_state`. This package adds the embedding head:
  last-token (`<|endoftext|>`) pooling, query-side `"Instruct: {task}\nQuery: {text}"`
  formatting, optional Matryoshka truncation (pre-normalize), L2-normalization.
- 1024-d native · Matryoshka 1…1024 · 32k context · asymmetric query/document `inputType`.

```swift
let cfg = QwenEmbeddingConfiguration()          // int8 default; auto-materializes via the store
try await engine.register(QwenEmbeddingPackage.registration, configuration: cfg)
let resp = try await engine.run(EmbedRequest(
    texts: ["birthday plans we discussed for mom"], inputType: .query)) as! EmbedResponse
// resp.vectors[0] — 1024-d, L2-normalized; persist resp.modelID + resp.dimension beside it.
```

## Gates

- Offline: `swift test` (manifest/catalog/admissibility + the MAT-1..5 materialization gate).
- Live (CLI, the fleet convention — GPU never runs in the SPM test product):
  - `swift run -c release RunQwenEmbedding --smoke [modelDir]` — asymmetric retrieval sanity.
  - `swift run -c release RunQwenEmbedding --dump out.json [modelDir]` — parity fixtures →
    compare vs the sentence-transformers goldens (cosine ≥ 0.99 + token-id equality).
  - `swift run -c release RunQwenEmbedding --mem-bench [modelDir]` — split-footprint measurement.

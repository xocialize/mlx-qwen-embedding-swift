// swift-tools-version: 6.2
import PackageDescription

// mlx-qwen-embedding-swift — the canonical `embed` surface (contract 1.15.0) backed by
// Qwen3-Embedding-0.6B on the MLX-Swift LM runtime. Path-A reuse, not a port: the checkpoint's
// `model_type` is plain `qwen3`, so MLXLLM's stock `Qwen3Model` loads it (quantized Linears
// included) and `Qwen3ModelInner.callAsFunction` already returns the final-norm hidden state —
// this package adds only the embedding head semantics on top (last-token/EOS pooling, query-side
// instruction formatting, optional Matryoshka truncation, L2-normalization).
//
// First consumer: MLXCompanion's semantic memory (ENGINE-NEEDS N4) — sqlite-vec KNN over
// embedded session summaries, fused with FTS5 via RRF (app-side, N4-A1).
//
// **MLXLLM only, never MLXVLM** (the fleet rule): mlx-swift-lm's process-global factory probes
// the VLM factory first; keeping the VLM factory unlinked avoids any architecture-key shadowing
// in host processes (the LTX BRIDGE-LTX-003 defect class). `load()` verifies the resolved model
// type regardless.
let package = Package(
    name: "mlx-qwen-embedding-swift",
    platforms: [
        .macOS(.v26)
    ],
    products: [
        .library(name: "MLXQwenEmbedding", targets: ["MLXQwenEmbedding"]),
    ],
    dependencies: [
        // ≥0.27.0: run-lifecycle V4 — the CAN cancellation-conformance gate
        // (MLXServeConformance CAN-1..3); also carries the 1.15.0 embed contract.
        .package(url: "https://github.com/xocialize/mlx-engine-swift", from: "0.27.0"),
        // MLX-Swift LM runtime — 3.31.4 is the fleet-validated floor.
        .package(url: "https://github.com/ml-explore/mlx-swift-lm", .upToNextMajor(from: "3.31.4")),
        // mlx-swift, for the pooling math + MLX.Memory.clearCache() in unload().
        .package(url: "https://github.com/ml-explore/mlx-swift", from: "0.31.5"),
        // mlx-swift-lm 3.x decoupled the HF stack — download macro/tokenizer need these.
        .package(url: "https://github.com/huggingface/swift-huggingface", from: "0.9.0"),
        .package(url: "https://github.com/huggingface/swift-transformers", from: "1.2.1"),
    ],
    targets: [
        .target(
            name: "MLXQwenEmbedding",
            dependencies: [
                .product(name: "MLXToolKit", package: "mlx-engine-swift"),
                .product(name: "MLX", package: "mlx-swift"),
                .product(name: "MLXLMCommon", package: "mlx-swift-lm"),
                // Text factory ONLY — see the design constraint above. Do NOT add MLXVLM.
                .product(name: "MLXLLM", package: "mlx-swift-lm"),
                // HF download + tokenizer for the #huggingFaceLoadModelContainer macro.
                .product(name: "MLXHuggingFace", package: "mlx-swift-lm"),
                .product(name: "HuggingFace", package: "swift-huggingface"),
                .product(name: "Tokenizers", package: "swift-transformers"),
            ]
        ),
        .executableTarget(
            name: "RunQwenEmbedding",
            dependencies: [
                "MLXQwenEmbedding",
                .product(name: "MLXToolKit", package: "mlx-engine-swift"),
                // --engine-e2e drives the real register→prepare→run→evict engine path.
                .product(name: "MLXServeCore", package: "mlx-engine-swift"),
                .product(name: "MLX", package: "mlx-swift"),
            ]
        ),
        .testTarget(
            name: "MLXQwenEmbeddingTests",
            dependencies: [
                "MLXQwenEmbedding",
                // Test-only: run the catalog through the engine's admissibility check.
                .product(name: "MLXServeCore", package: "mlx-engine-swift"),
                // Test-only: the offline MAT-1..5 auto-materialization gate.
                .product(name: "MLXServeConformance", package: "mlx-engine-swift"),
            ]
        ),
    ]
)

import Foundation
import MLX
import MLXToolKit
import MLXLMCommon
import MLXLLM
import MLXHuggingFace
import HuggingFace
import Tokenizers

/// Qwen3-Embedding-0.6B exposing the canonical `embed` surface (contract 1.15.0) — text →
/// L2-normalized dense vectors for semantic retrieval.
///
/// **Path-A reuse.** The checkpoint's `model_type` is plain `qwen3`, so MLXLLM's stock
/// `Qwen3Model` loads it (quantized Linears included) and `Qwen3ModelInner.callAsFunction`
/// already returns the final-norm hidden state (`norm(h)` — the `last_hidden_state`). This
/// package adds only the embedding-head semantics on top, matching the upstream reference
/// (sentence-transformers / the model-card transformers path) exactly:
///
/// - **Last-token (EOS) pooling** — the tokenizer appends `<|endoftext|>` (151643) to every
///   input (the tokenizer.json post-processor); the embedding is the hidden state at that final
///   position, NOT a mean pool. `run()` defensively appends the EOS id when an encode path
///   didn't (a missing EOS silently degrades every vector — the port's #1 silent-failure risk).
/// - **Asymmetric retrieval** — `.query` texts are wrapped as
///   `"Instruct: {task}\nQuery: {text}"` (task = `instruction` or the model's default);
///   `.document` texts embed verbatim. Mixing sides silently degrades retrieval.
/// - **Matryoshka truncation** — `dimensions` slices the raw pooled vector BEFORE
///   normalization (truncate-then-normalize, the upstream order).
/// - **L2-normalization** — always applied; `EmbedResponse.normalized == true` (dot == cosine).
///
/// Texts run as sequential single-sequence forwards (order preserved): with no batch there is
/// no left-padding/mask bookkeeping to get wrong, last-token pooling is exact by construction,
/// and at the consumer's scale (a handful of summaries per call, 0.6B weights) the batched
/// GEMM win is noise. No KV cache is allocated (`cache: nil` — one forward, no decode loop).
///
/// One `ModelPackage`, one surface. The engine owns the lifecycle (inversion of control): it
/// constructs this from a `QwenEmbeddingConfiguration`, prewarms + pages weights in with
/// `load()`, drives `run(_:)`, and reclaims with `unload()`. Lifecycle methods are isolated to
/// `InferenceActor` (C13).
@InferenceActor
public final class QwenEmbeddingPackage: ModelPackage {
    public typealias Configuration = QwenEmbeddingConfiguration

    /// The model's default query-side task instruction (the upstream model-card default) —
    /// what `.query` texts get when `EmbedRequest.instruction` is nil.
    public nonisolated static let defaultQueryInstruction =
        "Given a web search query, retrieve relevant passages that answer the query"

    /// `<|endoftext|>` — the checkpoint's `eos_token_id` (151643), the position last-token
    /// pooling reads. The tokenizer's post-processor appends it; `encode` paths that don't are
    /// repaired defensively (see `tokenIds(for:)`).
    nonisolated static let endOfTextTokenId = 151_643

    /// Static, registrable blueprint — read at registration/eligibility time (nonisolated).
    /// Describes the default variant (int8); per-variant footprints ride the configuration's
    /// `FootprintConfigured` hints.
    public nonisolated static var manifest: PackageManifest {
        let target = QwenEmbeddingModel.default
        return PackageManifest(
            license: LicenseDeclaration(weightLicense: .apache2, portCodeLicense: .apache2),
            provenance: Provenance(
                sourceRepo: target.weightsRepo ?? "mlx-community/Qwen3-Embedding-0.6B-8bit",
                revision: "main",
                tier: 1
            ),
            requirements: target.requirements,
            specialties: [
                SpecialtyWeight(.general, strength: 0.6)
            ],
            surfaces: [
                EmbedContract.descriptor(
                    name: "qwen3-embed",
                    summary: "Qwen3-Embedding-0.6B text → dense vectors (last-token pooled, "
                        + "L2-normalized, 1024-d native with Matryoshka truncation; "
                        + "instruction-aware asymmetric query/document retrieval; 32k context)."
                )
            ]
        )
    }

    /// Thrown when the `qwen3` architecture key resolves to something other than MLXLLM's
    /// `Qwen3Model` — in practice a host process linked MLXVLM (directly or via another
    /// package), whose factory is probed first in mlx-swift-lm's process-global registry
    /// (the BRIDGE-LTX-003 defect class). The pooling head requires `Qwen3Model`'s public
    /// inner model, so fail loud with the remedy.
    public struct WrongModelTypeError: Error, CustomStringConvertible {
        public let actual: String
        public var description: String {
            "QwenEmbeddingPackage: expected Qwen3Model, got \(actual). A dependency in the "
                + "host app likely links MLXVLM, which shadows architecture keys in "
                + "mlx-swift-lm's process-global factory registry. Remove the MLXVLM-linking "
                + "dependency."
        }
    }

    private let configuration: Configuration
    /// The resident model + tokenizer, paged in by `load()`. `nil` until loaded.
    private var container: ModelContainer?

    /// Cheap construction — no compute, no weight paging (C13). Residency is `load()`'s job.
    public nonisolated init(configuration: Configuration) {
        self.configuration = configuration
    }

    /// Page the working set in. Idempotent when already resident.
    ///
    /// Dir-less configurations auto-materialize (engine ≥0.19.0): missing declared
    /// `weightSources` download into the store's `<root>/<org>/<name>` layout with per-file
    /// progress via `WeightDownloadProgress` (the engine binds the sink around this call and
    /// surfaces `.downloading`), then loading proceeds from the store-resolved directory.
    /// Explicit-directory configs never touch the network.
    public func load() async throws {
        guard container == nil else { return }
        let loaded: ModelContainer
        if let dir = configuration.modelDirectory {
            // Direct local directory (engine prewarm already paged it).
            let modelConfig = ModelConfiguration(directory: dir)
            loaded = try await #huggingFaceLoadModelContainer(configuration: modelConfig)
        } else {
            guard let repo = configuration.weightsRepo else {
                throw PackageError.configurationMismatch(
                    expected: "a published mlx-community quant or an explicit modelDirectory",
                    got: configuration.model.displayName)
            }
            if let root = configuration.modelsRootDirectory,
               let dir = ModelStore(root: root).directory(for: repo)
            {
                // Auto-materialize into the engine-chosen models folder (caller holds
                // security-scoped access), then load from the store layout.
                let missing = configuration.missingWeightSources(storeRoot: root)
                if !missing.isEmpty {
                    try await WeightMaterializer.materialize(missing, into: root)
                }
                loaded = try await #huggingFaceLoadModelContainer(
                    configuration: ModelConfiguration(directory: dir))
            } else {
                // No store stamped: fall back to the downloader's default Hub cache.
                let modelConfig = ModelConfiguration(
                    id: repo, revision: configuration.revision ?? "main")
                loaded = try await #huggingFaceLoadModelContainer(configuration: modelConfig)
            }
        }
        // Verify the text factory won the registry (see WrongModelTypeError) — the pooling
        // head downcasts to Qwen3Model, so a shadowed resolution must fail loud here.
        let typeName = await loaded.perform { String(describing: type(of: $0.model)) }
        guard typeName.hasSuffix("Qwen3Model") else {
            throw WrongModelTypeError(actual: typeName)
        }
        container = loaded
    }

    /// Release the working set; the instance survives for a later `load()`.
    public func unload() async {
        container = nil
        MLX.Memory.clearCache()  // release the retained MLX pool so eviction frees RSS
    }

    /// Run one `embed` call: format per `inputType`, forward each text, pool the EOS position,
    /// optionally Matryoshka-truncate, L2-normalize. Honors cancellation between texts so the
    /// MemoryGovernor can preempt + requeue.
    public func run(_ request: any CapabilityRequest) async throws -> any CapabilityResponse {
        // CAN-1: the entry checkpoint is the FIRST act of run() — before notLoaded validation
        // (engine ≥ 0.27.0). Mid-run cadence: the embed loop checks per text (a large batch is
        // seconds-to-minutes; each text is one forward, so per-text is the natural yield point).
        try Task.checkCancellation()
        guard let container else { throw PackageError.notLoaded }
        guard request.capability == .embed, let embed = request as? EmbedRequest else {
            throw PackageError.unsupportedCapability(request.capability)
        }

        if let dims = embed.dimensions {
            guard (1...QwenEmbeddingModel.nativeDimension).contains(dims) else {
                throw PackageError.configurationMismatch(
                    expected: "dimensions in 1...\(QwenEmbeddingModel.nativeDimension) (Matryoshka)",
                    got: "\(dims)")
            }
        }

        let formatted = Self.formattedTexts(
            embed.texts, inputType: embed.inputType, instruction: embed.instruction)
        let vectors = try await Self.embed(
            container: container, texts: formatted, dimensions: embed.dimensions)
        return EmbedResponse(
            vectors: vectors,
            dimension: embed.dimensions ?? QwenEmbeddingModel.nativeDimension,
            normalized: true,
            modelID: configuration.weightsRepo ?? configuration.model.displayName)
    }

    /// The instruction formatting `inputType` selects: `.query` wraps each text in the
    /// model's instruct template; `.document` embeds verbatim (never instruction-prefixed).
    public nonisolated static func formattedTexts(
        _ texts: [String], inputType: EmbedRequest.InputType, instruction: String?
    ) -> [String] {
        switch inputType {
        case .document:
            return texts
        case .query:
            let task = instruction ?? defaultQueryInstruction
            return texts.map { "Instruct: \(task)\nQuery: \($0)" }
        }
    }

    /// The exact token ids a text embeds with (post-format, EOS-terminated, truncation
    /// applied) — the tokenizer-parity gate surface for `RunQwenEmbedding`, and a legitimate
    /// consumer hook for chunk-size budgeting. Order matches `texts`.
    public func tokenIds(texts: [String],
                         inputType: EmbedRequest.InputType,
                         instruction: String? = nil) async throws -> [[Int]] {
        guard let container else { throw PackageError.notLoaded }
        let formatted = Self.formattedTexts(texts, inputType: inputType, instruction: instruction)
        return await container.perform { context in
            formatted.map { Self.poolReadyTokenIds(for: $0, tokenizer: context.tokenizer) }
        }
    }

    /// Encode one formatted text into the id sequence the forward pass consumes: truncate to
    /// the 32k cap and guarantee the trailing `<|endoftext|>` the pooling reads (the
    /// tokenizer's post-processor appends it; repair defensively if an encode path didn't).
    private nonisolated static func poolReadyTokenIds(
        for text: String, tokenizer: any MLXLMCommon.Tokenizer
    ) -> [Int] {
        // addSpecialTokens mirrors the Python reference default (the tokenizer's
        // post-processor appends the trailing <|endoftext|> the pooling reads).
        var ids = tokenizer.encode(text: text, addSpecialTokens: true)
        if ids.count >= QwenEmbeddingModel.maxSequenceTokens {
            ids = Array(ids.prefix(QwenEmbeddingModel.maxSequenceTokens - 1))
            ids.append(endOfTextTokenId)
        } else if ids.last != endOfTextTokenId {
            ids.append(endOfTextTokenId)
        }
        return ids
    }

    /// Sequential single-sequence forwards on the resident model (see the class doc for why
    /// not a left-padded batch). fp32 pooling math: the quantized forward runs in the model's
    /// activation dtype; the pooled vector upcasts before truncate/normalize so the stored
    /// float vector is as precise as the forward allows.
    private nonisolated static func embed(
        container: ModelContainer, texts: [String], dimensions: Int?
    ) async throws -> [[Float]] {
        try await container.perform { context in
            guard let qwen = context.model as? Qwen3Model else {
                throw WrongModelTypeError(actual: String(describing: type(of: context.model)))
            }
            var vectors: [[Float]] = []
            vectors.reserveCapacity(texts.count)
            for text in texts {
                try Task.checkCancellation()
                let ids = poolReadyTokenIds(for: text, tokenizer: context.tokenizer)
                let inputs = MLXArray(ids.map { Int32($0) }).expandedDimensions(axis: 0)
                // [1, L, hidden]; Qwen3ModelInner applies the final norm (= last_hidden_state).
                let hidden = qwen.model(inputs, cache: nil)
                // Last-token (EOS) pooling, upcast for the head math.
                var v = hidden[0, ids.count - 1].asType(.float32)
                if let dimensions {
                    v = v[0 ..< dimensions]  // Matryoshka: truncate BEFORE normalize
                }
                let norm = MLX.maximum(MLX.sqrt(MLX.sum(v * v)), MLXArray(Float(1e-12)))
                vectors.append((v / norm).asArray(Float.self))
            }
            return vectors
        }
    }
}

extension QwenEmbeddingPackage {
    /// The author one-liner the engine registers: manifest + license-gated factory.
    public nonisolated static var registration: PackageRegistration {
        .of(QwenEmbeddingPackage.self)
    }
}

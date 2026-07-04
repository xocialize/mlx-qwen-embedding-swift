import Foundation
import MLXToolKit

/// Init-time configuration for `QwenEmbeddingPackage` (C9). Carries the chosen checkpoint
/// (quant tier), an optional pinned revision, and WHERE the weights live; everything that
/// changes call-to-call (texts, inputType, instruction, dimensions) rides the `EmbedRequest`,
/// never here.
public struct QwenEmbeddingConfiguration: PackageConfiguration, ModelStorable, QuantConfigured,
    FootprintConfigured
{
    /// Which Qwen3-Embedding checkpoint to materialize and load.
    public var model: QwenEmbeddingModel
    /// Pinned weights revision (commit/tag). `nil` resolves to the repo default.
    public var revision: String?
    /// **Direct local weights directory** (config.json + safetensors), bypassing the Hub cache.
    /// Excluded from `Codable` (environment-specific).
    public var modelDirectory: URL?
    /// Engine-stamped models folder (`ModelStorable`). On machines that DON'T already carry the
    /// weights, `load()` auto-materializes the declared `weightSources` into this store's
    /// `<root>/<org>/<name>` layout (caller holds security-scoped access). Ignored when
    /// `modelDirectory` is set. Excluded from `Codable`.
    public var modelsRootDirectory: URL?

    public init(model: QwenEmbeddingModel = .default,
                revision: String? = nil,
                modelDirectory: URL? = nil,
                modelsRootDirectory: URL? = nil) {
        self.model = model
        self.revision = revision
        self.modelDirectory = modelDirectory
        self.modelsRootDirectory = modelsRootDirectory
    }

    /// The HF `mlx-community` repo id for the chosen checkpoint, if published.
    public var weightsRepo: String? { model.weightsRepo }

    // MARK: QuantConfigured — the registered variant's quant, so the governor charges the
    // selected checkpoint's QuantFootprint instead of the manifest default's.
    public var quant: Quant { model.quant }

    // MARK: FootprintConfigured — precise per-quant split, overriding the static manifest
    // figures (the Gemma/Qwen per-config-hint pattern).
    public var residentBytesHint: UInt64? { model.residentBytes }
    public var peakActivationBytesHint: UInt64? { model.peakActivationBytes }

    private enum CodingKeys: String, CodingKey {
        case model, revision
    }
}

// MARK: - Weight sources (engine ≥0.19.0 auto-materialization / MAT gate)

extension QwenEmbeddingConfiguration: WeightSourcing {
    /// One source per configuration: the checkpoint repo. The quant axis is tiered by REPO
    /// (`Qwen3-Embedding-0.6B-8bit` / `-4bit-DWQ` are dedicated repos), so `matching` stays
    /// nil (whole snapshot) — no sibling quant files to exclude. Unpublished quants
    /// (`weightsRepo == nil`) declare nothing; they are loadable only via an explicit
    /// `modelDirectory` (and `load()` diagnoses the dir-less case with `configurationMismatch`).
    public var weightSources: [WeightSource] {
        guard let repo = weightsRepo else { return [] }
        return [WeightSource(role: "checkpoint", repo: repo, revision: revision)]
    }

    /// Explicit `modelDirectory` first (probe `config.json`), then the ModelStore layout
    /// (`<root>/<org>/<name>`). Nil store + no explicit directory ⇒ everything missing (the
    /// honest fresh-machine answer, MAT-4).
    public func missingWeightSources(storeRoot: URL?) -> [WeightSource] {
        weightSources.filter { source in
            !Self.hasCheckpoint(at: modelDirectory)
                && !Self.hasCheckpoint(at: ModelStore(root: storeRoot).directory(for: source.repo))
        }
    }

    /// Where `load()` reads the checkpoint from: the explicit `modelDirectory` always wins;
    /// a nil directory resolves to the store layout (post-materialization home).
    public func resolvedModelDirectory(storeRoot: URL?) -> URL? {
        if let modelDirectory { return modelDirectory }
        guard let repo = weightsRepo else { return nil }
        return ModelStore(root: storeRoot).directory(for: repo)
    }

    /// A directory counts as carrying the checkpoint when `config.json` is present — the same
    /// cheap probe the fleet uses (safetensors land in the same snapshot).
    private static func hasCheckpoint(at directory: URL?) -> Bool {
        guard let directory else { return false }
        return FileManager.default.fileExists(
            atPath: directory.appending(path: "config.json").path)
    }
}

/// Cold-start weight prewarm (engine ≥0.7.0): page the weight files into the OS file cache
/// before `load()`'s first GPU evals. Resolves against the store layout (engine ≥0.19.0), so a
/// dir-less config prewarms its DOWNLOADED weights from the second cold launch on. First launch
/// is a no-op (nothing on disk yet; the prewarmer skips missing paths, best-effort).
extension QwenEmbeddingConfiguration: WeightPrewarming {
    public var prewarmPaths: [URL] {
        guard let dir = resolvedModelDirectory(storeRoot: modelsRootDirectory) else { return [] }
        return [dir]
    }
}
